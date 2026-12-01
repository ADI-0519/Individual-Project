"""Hand-counted invalid handling, explicit-ID joins and paired context metrics."""

import copy
import json

import numpy as np
import pytest

from latent_probes import transport_bank
from latent_probes import transport_prose_analysis as analysis
from latent_probes.storage import file_sha256


@pytest.fixture(scope="module")
def full_rows():
    bank = transport_bank.load_bank(
        transport_bank.ROOT / "data/belief_main/transport_v1/compiled_v1/bank.json"
    )
    return list(transport_bank.iter_rows(bank))


@pytest.fixture(scope="module")
def rows(full_rows):
    selected = []
    for row in full_rows:
        if row["renderer"] not in ("B", "C") or row["condition"] != "correction_hard":
            continue
        selected.append(
            {
                **copy.deepcopy(row),
                "parsed": {
                    "valid": True,
                    "factors": [row["state"][field] for field in analysis.FIELDS],
                    "verdict": row["gold"],
                    "reason": None,
                },
            }
        )
    assert len(selected) == 3072
    return selected


def invalidate(row):
    row["parsed"] = {
        "valid": False,
        "factors": None,
        "verdict": None,
        "reason": "synthetic capped output",
    }


def test_full_roster_and_perfect_counts_are_exact(rows):
    analysis.validate_rows(rows)
    for renderer in ("B", "C"):
        result = analysis.metric([row for row in rows if row["renderer"] == renderer])
        assert (
            result["rows"]
            == result["valid"]
            == result["correct"]
            == result["all_four_correct"]
            == 1536
        )
        assert result["invalid"] == 0
        assert result["factor_correct"] == {factor: 1536 for factor in analysis.FACTORS}
        assert result["class_counts"] == {"0": 768, "1": 768}
        assert result["class_recalls"] == {"0": 1, "1": 1}
        assert result["complete_quartets"] == result["quartets"] == 384
        assert result["quartet_correct_cells_histogram"] == {
            "0": 0,
            "1": 0,
            "2": 0,
            "3": 0,
            "4": 384,
        }
        for pairs in result["nuisance_pairs"].values():
            assert pairs["pairs"] == pairs["both_valid_pairs"] == pairs["both_correct"] == 768
            assert pairs["valid_pair_verdict_flips"] == pairs["pairs_with_invalid"] == 0


def test_two_invalid_world_counterparts_are_never_correct_negatives(rows):
    selected = copy.deepcopy([row for row in rows if row["renderer"] == "B"])
    first = next(row for row in selected if row["gold"] == 0)
    other = next(
        row
        for row in selected
        if row["group_id"] == first["group_id"]
        and all(
            row["state"][field] == first["state"][field] for field in (*analysis.FIELDS, "name_map")
        )
        and row["state"]["world"] != first["state"]["world"]
    )
    invalidate(first)
    invalidate(other)
    result = analysis.metric(selected)
    assert result["invalid"] == 2 and result["correct"] == 1534
    assert result["class_recalls"] == {"0": 766 / 768, "1": 1}
    assert result["factor_correct"] == {factor: 1534 for factor in analysis.FACTORS}
    assert result["complete_quartets"] == 382
    assert result["quartet_correct_cells_histogram"] == {"0": 0, "1": 0, "2": 0, "3": 2, "4": 382}
    assert result["nuisance_pairs"]["world"]["pairs_with_invalid"] == 1
    assert result["nuisance_pairs"]["world"]["both_valid_pairs"] == 767
    assert result["nuisance_pairs"]["world"]["both_correct"] == 767
    assert result["nuisance_pairs"]["name_map"]["pairs_with_invalid"] == 2
    assert result["nuisance_pairs"]["name_map"]["both_correct"] == 766
    assert all(p["valid_pair_verdict_flips"] == 0 for p in result["nuisance_pairs"].values())


def test_all_invalid_has_zero_correct_and_no_invented_nuisance_flips(rows):
    selected = copy.deepcopy([row for row in rows if row["renderer"] == "C"])
    for row in selected:
        invalidate(row)
    result = analysis.metric(selected)
    assert result["correct"] == result["all_four_correct"] == result["complete_quartets"] == 0
    assert result["class_recalls"] == {"0": 0, "1": 0}
    assert result["quartet_correct_cells_histogram"]["0"] == 384
    for pairs in result["nuisance_pairs"].values():
        assert pairs["pairs_with_invalid"] == 768
        assert (
            pairs["both_valid_pairs"]
            == pairs["valid_pair_verdict_flips"]
            == pairs["both_correct"]
            == 0
        )
        assert pairs["valid_pair_verdict_flip_rate"] is None


def test_irrelevant_factor_error_differs_from_final_verdict_failure(rows):
    selected = copy.deepcopy([row for row in rows if row["renderer"] == "B"])
    changed = next(row for row in selected if row["state"]["receipt"] == 1)
    changed["parsed"]["factors"][2] ^= 1
    result = analysis.metric(selected)
    assert result["all_four_correct"] == result["factor_correct"]["B1"] == 1535
    assert result["correct"] == 1536 and result["complete_quartets"] == 384


def test_one_wrong_valid_world_judgment_counts_a_flip_and_failure(rows):
    selected = copy.deepcopy([row for row in rows if row["renderer"] == "B"])
    changed = next(
        row
        for row in selected
        if row["state"]["receipt"] == 0 and row["state"]["first_receipt"] == 0
    )
    changed["parsed"]["factors"][0] ^= 1
    changed["parsed"]["verdict"] ^= 1
    result = analysis.metric(selected)
    assert result["correct"] == 1535 and result["complete_quartets"] == 383
    for pairs in result["nuisance_pairs"].values():
        assert pairs["both_valid_pairs"] == 768 and pairs["both_correct"] == 767
        assert pairs["valid_pair_verdict_flips"] == 1


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "scope",
        "group",
        "gold",
        "bits_bool",
        "fold",
        "invalid_nonnull",
        "flat",
        "capped_valid",
    ],
)
def test_invalid_scientific_decision_metadata_is_rejected(rows, mutation):
    modified = copy.deepcopy(rows)
    row = modified[0]
    if mutation == "duplicate":
        modified[-1] = modified[0]
    elif mutation == "scope":
        row["renderer"] = "A"
    elif mutation == "group":
        row["group_id"] = "old_exposed_context"
    elif mutation == "gold":
        row["gold"] ^= 1
    elif mutation == "bits_bool":
        row["parsed"]["factors"][0] = True
    elif mutation == "fold":
        row["parsed"]["verdict"] ^= 1
    elif mutation == "invalid_nonnull":
        row["parsed"]["valid"] = False
    elif mutation == "flat":
        row["factor_predictions"] = [9] * 4
    else:
        row["record"] = {"finish_reason": "length"}
    with pytest.raises(ValueError):
        analysis.validate_rows(modified)


def latent_fixture(full_rows, *, shuffle=False):
    ids = [row["row_id"] for row in full_rows]
    truth = {row["row_id"]: row["gold"] for row in full_rows}
    if shuffle:
        ids = [ids[int(i)] for i in np.random.default_rng(19).permutation(len(ids))]
    indices = np.random.default_rng(20).permutation(len(ids)) if shuffle else np.arange(len(ids))
    return {
        "rows": full_rows,
        "row_ids": ids,
        "indices": indices,
        "predictions": np.array([truth[ids[int(index)]] for index in indices], dtype=np.int64),
    }


def test_join_uses_explicit_ids_and_indices_even_when_both_orders_are_shuffled(rows, full_rows):
    data = latent_fixture(full_rows, shuffle=True)
    predicted = analysis.join_latent(
        rows, data["rows"], data["row_ids"], data["indices"], data["predictions"]
    )
    np.testing.assert_array_equal(predicted, [row["gold"] for row in rows])


def test_join_rejects_metadata_drift_and_missing_index(rows, full_rows):
    data = latent_fixture(copy.deepcopy(full_rows))
    matched = next(row for row in data["rows"] if row["row_id"] == rows[0]["row_id"])
    matched["state"]["world"] ^= 1
    with pytest.raises(ValueError, match="metadata differ"):
        analysis.join_latent(
            rows, data["rows"], data["row_ids"], data["indices"], data["predictions"]
        )
    with pytest.raises(ValueError, match="score/index"):
        analysis.join_latent(
            rows, full_rows, data["row_ids"], data["indices"][:-1], data["predictions"][:-1]
        )


def test_comparison_is_48_contexts_and_shared_baseline_once(rows, full_rows):
    invalid = copy.deepcopy(rows)
    for row in invalid:
        invalidate(row)
    data = latent_fixture(full_rows, shuffle=True)
    result = analysis.analyse_arrays(invalid, {"llama": data, "qwen": data})
    assert result["shared_prose_baselines"] == 1
    assert set(result["baseline"]) == {"B", "C"}
    assert set(result["comparisons"]) == {"llama/B", "llama/C", "qwen/B", "qwen/C"}
    for value in result["comparisons"].values():
        assert value["contexts"] == 48 and value["hard_quartets_per_condition"] == 384
        assert value["difference"] == 1 and value["conditional_percentile_interval_95"] == [1, 1]
        assert value["bootstrap_draws"] == 10000 and value["bootstrap_seed"] == 20261129
        assert "descriptive" in value["role"] and "capacity" in value["role"]
    assert "no AUROC or Brier" in result["probability_metrics"]


def test_paired_interval_replays_the_declared_whole_context_draws():
    left = np.array([0.75 if i % 2 else 0.25 for i in range(48)])
    right = np.full(48, 0.5)
    result = analysis.paired_comparison(analysis.GROUPS, left, right)
    draw = np.random.default_rng(20261129).integers(0, 48, (10000, 48))
    expected = np.quantile((left - right)[draw].mean(axis=1), [0.025, 0.975])
    np.testing.assert_array_equal(result["conditional_percentile_interval_95"], expected)
    assert result["difference"] == 0


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


@pytest.fixture
def audit_receipt(tmp_path):
    campaign, output = tmp_path / "campaign", tmp_path / "audit"
    output.mkdir()
    models = {}
    for key in ("llama", "qwen"):
        bindings = {}
        for name in ("manifest.json", "predictions.npz", "results.json"):
            path = campaign / (key + "_analysis") / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((key + name).encode())
            bindings[str(path)] = file_sha256(path)
        models[key] = {"analysis_artifact_sha256": bindings}
    source = tmp_path / "audit_source.py"
    source.write_bytes(b"independent audit fixture")
    reconstructed = output / "reconstructed.json"
    reconstructed.write_bytes(b"frozen reconstruction")
    seal = {
        "schema": "transport-independent-reconstruction-seal-v1",
        "saved_analysis_artifacts_opened": 0,
        "both_models_reconstructed": ["llama", "qwen"],
        "output_sha256": {reconstructed.name: file_sha256(reconstructed)},
    }
    write(output / "reconstruction_seal.json", seal)
    receipt = {
        "schema": "transport-independent-audit-v1",
        "status": "pass",
        "test_fixture": False,
        "production_functions_imported": False,
        "model_calls": 0,
        "classifier_fits": 0,
        "campaign": str(campaign),
        "models": models,
        "input_sha256": {str(source): file_sha256(source)},
        "source_sha256": {str(source): file_sha256(source)},
        "reconstruction_seal_sha256": file_sha256(output / "reconstruction_seal.json"),
    }
    write(output / "audit_receipt.json", receipt)
    return campaign, output, receipt


def test_independent_both_model_gate_checks_exact_analysis_bytes(audit_receipt):
    campaign, output, _ = audit_receipt
    result = analysis.verify_latent_audit(campaign, output)
    assert set(result) == {
        str(output / "audit_receipt.json"),
        str(output / "reconstruction_seal.json"),
    }
    (campaign / "qwen_analysis/predictions.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed analysis input"):
        analysis.verify_latent_audit(campaign, output)


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "running"),
        ("test_fixture", True),
        ("production_functions_imported", True),
        ("model_calls", 1),
        ("classifier_fits", 1),
        ("models", {}),
    ],
)
def test_failed_or_partial_latent_audit_blocks_comparison(audit_receipt, field, value):
    campaign, output, receipt = audit_receipt
    receipt[field] = value
    write(output / "audit_receipt.json", receipt)
    with pytest.raises(ValueError, match="passing independent audit"):
        analysis.verify_latent_audit(campaign, output)


def test_top_level_does_not_open_prose_results_before_independent_gate(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(analysis, "load_prose", lambda p: calls.append(p))
    with pytest.raises(FileNotFoundError):
        analysis.analyse(
            tmp_path / "prose",
            tmp_path / "latent",
            tmp_path / "output",
            latent_audit=tmp_path / "missing.json",
        )
    assert calls == [] and not (tmp_path / "output").exists()


def test_cli_requires_explicit_independent_latent_audit():
    from scripts import analyse_transport_prose

    with pytest.raises(SystemExit):
        analyse_transport_prose.main(["--prose-run", "p", "--latent-root", "l", "--output", "o"])
