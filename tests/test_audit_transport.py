"""Synthetic-only prospective tests for the independent transport auditor."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from latent_probes import transport_analysis as production
from latent_probes.format_adaptation_fit import fit_policy

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "independent_transport_auditor", ROOT / "scripts/audit_transport.py"
)
auditor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(auditor)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def make_rows():
    rows = []
    for context in range(48):
        group = f"transport_{context:02d}"
        for fmt in ("A", "B", "C"):
            for i, u, first, second, world, names in product((0, 1), repeat=6):
                rows.append(
                    {
                        "group_id": group,
                        "partition": "test",
                        "split": "test",
                        "renderer": fmt,
                        "condition": "correction_easy" if i == u else "correction_hard",
                        "state": {
                            "group_id": group,
                            "mechanism": "correction",
                            "initial": i,
                            "update": u,
                            "first_receipt": first,
                            "receipt": second,
                            "world": world,
                            "name_map": names,
                        },
                        "gold": 1 - u if second else u if first else i,
                    }
                )
            for i, u, second, world, names in product((0, 1), repeat=5):
                rows.append(
                    {
                        "group_id": group,
                        "partition": "test",
                        "split": "test",
                        "renderer": fmt,
                        "condition": "one_step",
                        "state": {
                            "group_id": group,
                            "mechanism": "message",
                            "initial": i,
                            "update": u,
                            "first_receipt": None,
                            "receipt": second,
                            "world": world,
                            "name_map": names,
                        },
                        "gold": u if second else i,
                    }
                )
            for asserted, world, names in product((0, 1), repeat=3):
                rows.append(
                    {
                        "group_id": group,
                        "partition": "test",
                        "split": "test",
                        "renderer": fmt,
                        "condition": "asserted",
                        "state": {
                            "group_id": group,
                            "mechanism": "asserted",
                            "asserted": asserted,
                            "world": world,
                            "name_map": names,
                        },
                        "gold": asserted,
                    }
                )
    # Deliberately avoid adjacency, renderer blocks and formal-state order.
    order = np.random.default_rng(991).permutation(len(rows))
    rows = [rows[i] for i in order]
    for i, row in enumerate(rows):
        row["row_id"] = f"synthetic_transport_{i:05d}"
    return rows


@pytest.fixture(scope="module")
def synthetic():
    rows = make_rows()
    rng = np.random.default_rng(817)
    features = rng.normal(size=(len(rows), 7)).astype(np.float32)
    features[0] = 0  # Explicit zero-norm transformed feature.
    parameters = {"mean": np.zeros(7), "scale": np.arange(1, 8, dtype=np.float64)}
    for arm in (*auditor.MAIN_ARMS, "Offset"):
        parameters[arm + "__coef"] = rng.normal(size=(4, 7))
        parameters[arm + "__intercept"] = rng.normal(size=4)
    parameters["Offset__coef"] = parameters["Ahalf256__coef"].copy()
    parameters["Offset__intercept"] = parameters["Ahalf256__intercept"].copy()
    parameters["Offset__B_offset"] = np.array([-1.1, 0.25, 1.75, -0.125])
    output = rng.normal(size=len(rows)).astype(np.float64)
    output[0] = 0
    strict = rng.integers(0, 2, size=len(rows)).astype(bool)
    for i, row in enumerate(rows):
        candidate = 4 if row["gold"] else 3
        incorrect = 8 if i % 2 else 3 if row["gold"] else 4
        denominator = float(np.logaddexp(np.logaddexp(0, output[i]), 1.0))
        row["output_logits"] = {
            "yes_minus_no": float(output[i]),
            "argmax_token_id": candidate if strict[i] else incorrect,
            "argmax_tie_count": 2 if i % 17 == 0 else 1,
            "yes_logprob": float(output[i] - denominator),
            "no_logprob": -denominator,
        }
    scores = production.fixed_scores(rows, features, parameters)
    arrays = {"row_ids": np.array([r["row_id"] for r in rows])}
    for arm, entries in scores.items():
        arrays.update({arm + "__" + key: value for key, value in entries.items()})
    metrics = production.analyse_arrays(
        rows, scores, output, strict, model_key="llama", answer_token_ids={"YES": 4, "NO": 3}
    )
    return rows, features, parameters, output, strict, arrays, metrics


def test_auditor_imports_only_standard_library_and_numpy():
    tree = ast.parse((ROOT / "scripts/audit_transport.py").read_text(encoding="utf-8"))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module.split(".")[0])
    assert set(imports) <= {
        "__future__",
        "argparse",
        "hashlib",
        "json",
        "collections",
        "datetime",
        "itertools",
        "pathlib",
        "numpy",
    }


def test_full_inventory_and_formal_types(synthetic):
    rows = synthetic[0]
    assert auditor.validate_rows(rows) == [f"transport_{i:02d}" for i in range(48)]
    corrupted = copy.deepcopy(rows)
    corrupted[0]["state"]["world"] = bool(corrupted[0]["state"]["world"])
    with pytest.raises(ValueError, match="Formal bits"):
        auditor.validate_rows(corrupted)
    corrupted = copy.deepcopy(rows)
    corrupted[0]["state"]["unexpected"] = 0
    with pytest.raises(ValueError, match="state fields|asserted fields"):
        auditor.validate_rows(corrupted)
    with pytest.raises(ValueError, match="overlaps fitting"):
        auditor.validate_rows(rows, ["transport_00"])
    corrupted = copy.deepcopy(rows)
    corrupted[0]["gold"] = 1 - corrupted[0]["gold"]
    with pytest.raises(ValueError, match="Formal truth"):
        auditor.validate_rows(corrupted)


def test_independent_frozen_arrays_and_offset_roster(synthetic):
    rows, features, parameters, _, _, expected, _ = synthetic
    actual = auditor.reconstruct_predictions(rows, features, parameters)
    assert set(actual) == set(expected)
    for key in expected:
        if key.endswith("factor_margins"):
            np.testing.assert_allclose(actual[key], expected[key], atol=1e-10, rtol=0)
        else:
            np.testing.assert_array_equal(actual[key], expected[key])
    indices = actual["Offset_AB_only__indices"]
    assert len(indices) == 9984
    assert all(rows[i]["renderer"] in ("A", "B") for i in indices)
    assert np.any(np.diff(indices) > 1)
    np.testing.assert_array_equal(actual["A512__factor_margins"][0], parameters["A512__intercept"])


def test_rowwise_fold_exhaustive_and_strict_zero():
    bit_rows = np.array(list(product((0, 1), repeat=4)), dtype=np.int64)
    rows = [{"row_id": str(i), "renderer": fmt} for i, fmt in enumerate(["A", "B", "C"] * 6)][:16]
    features = (bit_rows * 2 - 1).astype(np.float32)
    parameters = {"mean": np.zeros(4), "scale": np.ones(4), "Offset__B_offset": np.zeros(4)}
    for arm in (*auditor.MAIN_ARMS, "Offset"):
        parameters[arm + "__coef"] = np.eye(4)
        parameters[arm + "__intercept"] = np.zeros(4)
    arrays = auditor.reconstruct_predictions(rows, features, parameters)
    expected = [1 - u if second else u if first else i for i, u, first, second in bit_rows]
    np.testing.assert_array_equal(arrays["A512__factor_predictions"], bit_rows)
    np.testing.assert_array_equal(arrays["A512__verdicts"], expected)
    zero = auditor.reconstruct_predictions(rows, np.zeros((16, 4), dtype=np.float32), parameters)
    assert not zero["A512__factor_predictions"].any()
    assert not zero["A512__verdicts"].any()


def test_metrics_all_scopes_match_separate_production_implementation(synthetic):
    rows, _, _, output, strict, arrays, expected = synthetic
    actual = auditor.reconstruct_metrics(rows, arrays, output, strict, "llama", {"YES": 4, "NO": 3})
    checks = auditor.compare_tree(actual, expected)
    assert checks["numeric"] > 25000
    assert checks["exact"] > 50000
    assert checks["maximum_absolute_difference"] < 1e-12
    assert [len(actual["arms"][arm]) for arm in auditor.ARMS] == [12, 12, 12, 8]
    assert [len(actual["factor_diagnostics"][arm]) for arm in auditor.ARMS] == [9, 9, 9, 6]
    assert len(actual["output_baseline"]) == 12
    assert len(actual["output_first_token_detail"]) == 12
    assert len(actual["comparisons"]) == 6
    assert actual["arms"]["A512"]["A/asserted"]["aggregate"]["quartet_accuracy"] is None
    assert all(
        len(scope["groups"]) == 48
        for scopes in actual["arms"].values()
        for scope in scopes.values()
    )


def test_tied_raw_auc_and_stable_output_probability():
    assert auditor.rank_auc([0, 0, 1, 1], [0.0, 1.0, 1.0, 2.0]) == 0.875
    assert auditor.rank_auc([0, 1], [0.0, 0.0]) == 0.5
    rows = []
    for truth, world, names in product((0, 1), repeat=3):
        rows.append(
            {
                "group_id": "transport_00",
                "renderer": "A",
                "condition": "asserted",
                "gold": truth,
                "state": {
                    "group_id": "transport_00",
                    "mechanism": "asserted",
                    "asserted": truth,
                    "world": world,
                    "name_map": names,
                },
            }
        )
    values = np.array([1000 if r["gold"] else -1000 for r in rows], dtype=np.float64)
    metric = auditor.verdict_metrics(rows, (values > 0).astype(int), values)
    assert metric["conditional_yes_no_score"]["brier"] == 0
    assert metric["conditional_yes_no_score"]["mean_log_loss"] == 0
    assert metric["nuisance_pairs"]["world"] == {"pairs": 4, "verdict_flips": 0, "both_correct": 4}


def test_first_token_details_keep_all_ties_outside_tokens_and_mass():
    rows = [
        {
            "output_logits": {
                "argmax_token_id": token,
                "argmax_tie_count": ties,
                "yes_logprob": float(np.log(yes)),
                "no_logprob": float(np.log(no)),
            }
        }
        for token, ties, yes, no in (
            (4, 1, 0.6, 0.2),
            (3, 2, 0.1, 0.3),
            (8, 3, 0.15, 0.05),
            (9, 1, 0.1, 0.1),
        )
    ]
    details = auditor.output_details(rows, {"YES": 4, "NO": 3})
    assert set(details) == {
        "candidate_first_token_rate",
        "outside_candidate_first_tokens",
        "full_vocab_argmax_ties",
        "mean_candidate_token_mass",
    }
    assert details["candidate_first_token_rate"] == 0.5
    assert details["outside_candidate_first_tokens"] == 2
    assert details["full_vocab_argmax_ties"] == 2
    assert details["mean_candidate_token_mass"] == pytest.approx(0.4)
    rows[0]["output_logits"]["argmax_tie_count"] = True
    with pytest.raises(ValueError, match="tie count"):
        auditor.output_details(rows, {"YES": 4, "NO": 3})


@pytest.mark.parametrize("mutation", ["extra_key", "missing_key", "wrong_bit_type", "wrong_value"])
def test_exact_metric_inventory_and_values(mutation):
    expected = {"scope": {"rows": 4, "accuracy": 0.5, "flag": False, "missing": None}}
    actual = copy.deepcopy(expected)
    if mutation == "extra_key":
        actual["scope"]["new"] = 1
    elif mutation == "missing_key":
        actual["scope"].pop("missing")
    elif mutation == "wrong_bit_type":
        actual["scope"]["flag"] = 0
    else:
        actual["scope"]["accuracy"] += 2e-10
    with pytest.raises(ValueError):
        auditor.compare_tree(expected, actual)


def test_context_bootstrap_uses_48_whole_contexts():
    contexts = {
        f"transport_{i:02d}": {"left": (i % 9) / 8, "right": ((i * 3) % 9) / 8} for i in range(48)
    }
    actual = auditor.contrast(contexts, "left", "right")
    expected = production.context_contrast(contexts, "left", "right")
    auditor.compare_tree(actual, expected)
    with pytest.raises(ValueError, match="48 paired"):
        auditor.contrast(dict(list(contexts.items())[:-1]), "left", "right")


@pytest.fixture(scope="module")
def complete_campaign(tmp_path_factory, synthetic):
    base = tmp_path_factory.mktemp("independent_transport_fixture")
    campaign, frozen = base / "campaign", base / "historical_frozen"
    campaign.mkdir()
    frozen.mkdir()
    rows, features, parameters, output, strict, arrays, metrics = synthetic
    sources = {p: auditor.digest(ROOT / p) for p in auditor.REQUIRED_SOURCES}
    historical = base / "old_input.json"
    put(historical, {"synthetic": True})
    old_bindings = {str(historical): auditor.digest(historical)}
    bank = base / "bank.json"
    put(bank, {"synthetic_bank": True})
    protocols = {}
    for model in auditor.MODELS:
        fit = frozen / (model + "_fit")
        fit.mkdir()
        np.savez_compressed(fit / "coefficients.npz", **parameters)
        settings = {
            "schema": "format-adaptation-fit-v1",
            "status": "frozen",
            "model_key": model,
            "site": auditor.SITES[model],
            "test_fixture": True,
            "hidden_size": 7,
            "fit_context": {
                "partition": "fit",
                "test_rows_loaded": 0,
                "fresh_development_rows_loaded": 0,
                "scaler_fitted": False,
            },
            "input_artifact_sha256": old_bindings,
            "source_sha256": old_bindings,
            "coefficients_sha256": auditor.digest(fit / "coefficients.npz"),
            "policy": fit_policy(),
            "policy_sha256": auditor.canonical(fit_policy()),
            "training_group_ids": [f"fit_{i:02d}" for i in range(16)],
        }
        put(fit / "settings.json", settings)
        put(
            fit / "fit_manifest.json",
            {
                "schema": "format-adaptation-fit-manifest-v1",
                "status": "frozen",
                "input_artifact_sha256": old_bindings,
                "output_sha256": {
                    n: auditor.digest(fit / n) for n in ("settings.json", "coefficients.npz")
                },
            },
        )
        fit_hashes = {
            str(fit / n): auditor.digest(fit / n)
            for n in ("settings.json", "coefficients.npz", "fit_manifest.json")
        }
        inputs = {**fit_hashes, str(bank): auditor.digest(bank)}
        prepared = base / "prepared" / model / "protocol.json"
        protocol = {
            "schema": "transport-capture-protocol-v1",
            "model_key": model,
            "site": auditor.SITES[model],
            "test_fixture": True,
            "source_sha256": sources,
            "frozen_fit_sha256": fit_hashes,
            "input_artifact_sha256": inputs,
            "bank_sha256": auditor.digest(bank),
            "planned_rows": [
                {k: v for k, v in row.items() if k != "output_logits"} for row in rows
            ],
            "tokenizer": {"answer_token_ids": {"YES": 4, "NO": 3}},
        }
        put(prepared, protocol)
        protocols[model] = (prepared, fit_hashes, inputs)
    authorization = base / "authorization.json"
    put(
        authorization,
        {
            "schema": "transport-execution-authorization-v1",
            "source_sha256": sources,
            "bank_sha256": auditor.digest(bank),
            "models": {
                m: {"prepared_protocol_sha256": auditor.digest(protocols[m][0])}
                for m in auditor.MODELS
            },
        },
    )
    for model in auditor.MODELS:
        captured_rows = copy.deepcopy(rows)
        capture = campaign / model
        capture.mkdir()
        put(
            capture / "rows.json",
            {
                "schema": "transport-capture-rows-v1",
                "model_key": model,
                "site": auditor.SITES[model],
                "test_fixture": True,
                "partition": "test",
                "answer_token_ids": {"YES": 4, "NO": 3},
                "rows": captured_rows,
            },
        )
        np.savez_compressed(
            capture / "features.npz",
            row_ids=arrays["row_ids"],
            features=features,
            output_margins=output,
            strict_first_token_correct=strict,
        )
        protocol, fit_hashes, inputs = protocols[model]
        put(
            capture / "manifest.json",
            {
                "schema": "transport-capture-manifest-v1",
                "status": "complete",
                "model_key": model,
                "site": auditor.SITES[model],
                "test_fixture": True,
                "partition": "test",
                "completed_rows": auditor.ROWS,
                "planned_rows": auditor.ROWS,
                "research_status": auditor.STATUS,
                "human_review_complete": False,
                "rows_sha256": auditor.digest(capture / "rows.json"),
                "features_sha256": auditor.digest(capture / "features.npz"),
                "source_sha256": sources,
                "frozen_fit_sha256": fit_hashes,
                "input_artifact_sha256": inputs,
                "protocol_path": str(protocol),
                "protocol_sha256": auditor.digest(protocol),
                "authorization_path": str(authorization),
                "authorization_sha256": auditor.digest(authorization),
                "bank_sha256": auditor.digest(bank),
            },
        )
        analysis = campaign / (model + "_analysis")
        analysis.mkdir()
        np.savez_compressed(analysis / "predictions.npz", **arrays)
        result = copy.deepcopy(metrics)
        result["comparisons"]["C_Mixed_minus_A512"]["role"] = (
            "primary" if model == "llama" else "named_secondary_checkpoint"
        )
        result.update(
            schema="belief-renderer-transport-analysis-v1",
            created_at="synthetic",
            model_key=model,
            human_review_complete=False,
            research_status=auditor.STATUS,
            test_fixture=False,
        )
        put(analysis / "results.json", result)
        put(
            analysis / "manifest.json",
            {
                "schema": "transport-analysis-manifest-v1",
                "status": "complete",
                "classifier_fits": 0,
                "source_sha256": auditor.digest(ROOT / "src/latent_probes/transport_analysis.py"),
                "input_sha256": {
                    str(capture / n): auditor.digest(capture / n)
                    for n in ("rows.json", "features.npz", "manifest.json")
                },
                "frozen_fit_sha256": fit_hashes,
                "output_sha256": {
                    n: auditor.digest(analysis / n) for n in ("predictions.npz", "results.json")
                },
                "row_metadata_sha256": auditor.canonical(captured_rows),
            },
        )
    return base, campaign, frozen


def test_full_both_model_audit_freezes_before_saved_results_or_arrays(
    complete_campaign, monkeypatch
):
    base, campaign, frozen = complete_campaign
    output = base / "passing_audit"
    original_read, original_load, original_digest = auditor.read, np.load, auditor.digest
    accesses = set()

    def check_sealed(path):
        if Path(path).parent.name.endswith("_analysis") and Path(path).name in (
            "predictions.npz",
            "results.json",
        ):
            seal = original_read(output / "reconstruction_seal.json")
            assert seal["both_models_reconstructed"] == ["llama", "qwen"]
            assert seal["saved_analysis_artifacts_opened"] == 0
            assert len(seal["output_sha256"]) == 4
            accesses.add(str(path))

    def tracked_read(path):
        check_sealed(path)
        return original_read(path)

    def tracked_load(path, **kwargs):
        check_sealed(path)
        return original_load(path, **kwargs)

    def tracked_digest(path):
        check_sealed(path)
        return original_digest(path)

    monkeypatch.setattr(auditor, "read", tracked_read)
    monkeypatch.setattr(np, "load", tracked_load)
    monkeypatch.setattr(auditor, "digest", tracked_digest)
    receipt = auditor.audit(campaign, frozen, output, allow_fixture=True)
    assert receipt["status"] == "pass"
    assert receipt["production_functions_imported"] is False
    assert receipt["model_calls"] == receipt["classifier_fits"] == 0
    assert len(accesses) == 4
    assert set(receipt["models"]) == {"llama", "qwen"}
    assert original_read(output / "audit_receipt.json")["status"] == "pass"
    with pytest.raises(ValueError, match="fresh audit"):
        auditor.audit(campaign, frozen, output, allow_fixture=True)


def test_incomplete_second_analysis_fails_before_any_reconstruction(complete_campaign, monkeypatch):
    base, campaign, frozen = complete_campaign
    output = base / "incomplete_audit"
    original = auditor.read

    def incomplete(path):
        value = original(path)
        if Path(path) == campaign / "qwen_analysis" / "manifest.json":
            value["status"] = "failed_preserved"
        return value

    monkeypatch.setattr(auditor, "read", incomplete)
    monkeypatch.setattr(
        auditor,
        "load_inputs",
        lambda *args, **kwargs: pytest.fail("Opened arrays before preconditions"),
    )
    with pytest.raises(ValueError, match="Both complete analyses"):
        auditor.audit(campaign, frozen, output, allow_fixture=True)
    assert original(output / "audit_receipt.json")["status"] == "failed_preserved"
    assert not (output / "reconstruction_seal.json").exists()


def test_native_audit_rejects_synthetic_capture(complete_campaign):
    base, campaign, frozen = complete_campaign
    output = base / "native_rejects_fixture"
    with pytest.raises(ValueError, match="Reject fixture capture"):
        auditor.audit(campaign, frozen, output)
    assert auditor.read(output / "audit_receipt.json")["status"] == "failed_preserved"


def test_saved_prediction_or_result_tampering_detected_after_reconstruction(
    synthetic, complete_campaign, monkeypatch
):
    base, campaign, frozen = complete_campaign
    arrays, metrics = synthetic[-2:]
    manifest = auditor.read(campaign / "llama_analysis/manifest.json")
    original_load = np.load

    class AlteredArchive:
        def __enter__(self):
            self.archive = original_load(
                campaign / "llama_analysis/predictions.npz", allow_pickle=False
            )
            self.files = self.archive.files
            return self

        def __getitem__(self, key):
            value = self.archive[key].copy()
            if key == "Offset_AB_only__indices":
                value[0] = value[1]
            return value

        def __exit__(self, *args):
            self.archive.close()

    monkeypatch.setattr(np, "load", lambda *args, **kwargs: AlteredArchive())
    with pytest.raises(ValueError, match="indices differ"):
        auditor.compare_saved(campaign, frozen, "llama", arrays, metrics, manifest)
    monkeypatch.setattr(np, "load", original_load)
    original_read = auditor.read

    def changed(path):
        value = original_read(path)
        if Path(path) == campaign / "llama_analysis/results.json":
            value["arms"]["A512"]["C/correction_hard"]["groups"][7]["complete_quartets"] += 1
        return value

    monkeypatch.setattr(auditor, "read", changed)
    with pytest.raises(ValueError, match="complete_quartets"):
        auditor.compare_saved(campaign, frozen, "llama", arrays, metrics, manifest)
