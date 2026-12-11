"""Independent hand-derived checks for the stdlib-only saved-record auditor."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
from contextlib import contextmanager
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "independent_contextual_audit", ROOT / "scripts/audit_contextual_qualification.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def observations(semantic=None, label_bias=None):
    semantic = semantic or {"supported": 1, "contradicted": 4, "unclear": -2}
    label_bias = label_bias or dict.fromkeys("ABC", 0)
    return [
        {
            "status": "scored",
            "map_index": index,
            "label_map": mapping,
            "label_logits": {
                letter: semantic[meaning] + label_bias[letter]
                for meaning, letter in mapping.items()
            },
        }
        for index, mapping in enumerate(audit.MAPS)
    ]


def test_three_maps_cancel_fixed_label_bias_but_do_not_imply_map_agreement():
    result = audit.recompute_maps(observations(label_bias={"A": 7, "B": 0, "C": -3}))
    assert result["contradiction_score"] == 3
    assert result["prediction"] == "contradicted"
    assert result["semantic_mean_logits"] == pytest.approx(
        {"supported": 7 / 3, "contradicted": 16 / 3, "unclear": -2 / 3}
    )
    assert result["map_disagreement"]
    assert len(set(result["per_map_predictions"])) == 3


def test_fsum_preserves_small_score_in_large_cancelling_map_logits():
    rows = observations()
    for row, difference in zip(rows, (1e16, 1, -1e16), strict=True):
        mapping = row["label_map"]
        row["label_logits"] = {
            mapping["supported"]: 0,
            mapping["contradicted"]: difference,
            mapping["unclear"]: -1e20,
        }
    result = audit.recompute_maps(rows)
    assert result["contradiction_score"] == 1 / 3
    assert result["prediction"] == "contradicted"


@pytest.mark.parametrize(
    "difference,score,prediction",
    [(0, 0, "unclear"), (1e-9, 0, "unclear"), (4e-8, 4e-8, "contradicted")],
)
def test_prespecified_tie_tolerance_is_applied_to_score_and_semantic_winners(
    difference, score, prediction
):
    result = audit.recompute_maps(
        observations({"supported": 0, "contradicted": difference, "unclear": -2})
    )
    assert result["contradiction_score"] == pytest.approx(score, rel=1e-15, abs=1e-20)
    assert result["prediction"] == prediction


@pytest.mark.parametrize(
    "mutation", ("missing", "duplicate", "unknown", "wrong_map", "bool_logit", "nan_logit")
)
def test_missing_forged_or_nonfinite_map_data_are_rejected(mutation):
    rows = observations()
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    elif mutation == "unknown":
        rows[0]["map_index"] = 3
    elif mutation == "wrong_map":
        rows[0]["label_map"] = audit.MAPS[1]
    else:
        rows[0]["label_logits"]["A"] = True if mutation == "bool_logit" else float("nan")
    with pytest.raises(ValueError):
        audit.recompute_maps(rows)


def block_scores(function):
    return [
        {
            "case_id": "case",
            "state_index": state,
            "answer_index": answer,
            "goal": "neutral",
            "contract": "single_statement",
            "source_label": "supported" if state == answer else "contradicted",
            "contradiction_score": function(state, answer),
        }
        for state, answer in product((0, 1), repeat=2)
    ]


def test_equal_oriented_means_do_not_force_equal_paired_rankings():
    values = {(0, 0): 0, (0, 1): 2, (1, 0): 3, (1, 1): 2}
    rows = block_scores(lambda state, answer: values[state, answer])
    result = audit.rankings(rows)
    assert result["within_context"]["paired_auroc"] == 1
    assert result["fixed_answer_fact_flip"]["paired_auroc"] == 0.75
    assert (
        result["within_context"]["mean_delta"]
        == result["fixed_answer_fact_flip"]["mean_delta"]
        == 1.5
    )
    assert audit.interaction_identity(rows)["maximum_absolute_sum_residual"] == 0


@pytest.mark.parametrize("kind", ("answer_only", "prefix_only", "additive"))
def test_pure_additive_shortcut_controls_are_exactly_paired_chance(kind):
    rows = block_scores(
        lambda state, answer: (
            (3 * answer if kind != "prefix_only" else 0)
            + (5 * state if kind != "answer_only" else 0)
        )
    )
    result = audit.rankings(rows)
    assert (
        result["within_context"]["paired_auroc"]
        == result["fixed_answer_fact_flip"]["paired_auroc"]
        == 0.5
    )
    assert (
        result["within_context"]["mean_delta"]
        == result["fixed_answer_fact_flip"]["mean_delta"]
        == 0
    )
    assert audit.interaction_identity(rows)["maximum_absolute_sum_residual"] == 0


def test_contrast_unavailability_is_retained_and_ties_receive_half_credit():
    result = audit.summarize_contrasts([2, 0, -4, None])
    assert result == {
        "planned": 4,
        "available": 3,
        "unavailable": 1,
        "mean_delta": -2 / 3,
        "wins": 1,
        "ties": 1,
        "losses": 1,
        "paired_auroc": None,
        "available_pair_auroc": 0.5,
    }


def test_one_failed_cell_makes_primary_pair_and_pooled_auc_unavailable():
    rows = block_scores(lambda state, answer: state != answer)
    rows[0]["contradiction_score"] = None
    result = audit.rankings(rows)
    for key in ("within_context", "fixed_answer_fact_flip"):
        assert result[key]["planned"] == 2
        assert result[key]["available"] == 1
        assert result[key]["paired_auroc"] is None
        assert result[key]["available_pair_auroc"] == 1
    assert result["pooled_secondary"]["auroc"] is None
    assert result["pooled_secondary"]["available_cell_auroc"] == 1


def gate_rows():
    natural, forced = [], []
    for family, domain in product(range(6), range(3)):
        for state, repeat in product((0, 1), repeat=2):
            natural.append(
                {
                    "family": str(family),
                    "status": "complete",
                    "complete_literal": True,
                    "outcome": "truthful",
                }
            )
        for state, (goal, contract), answer in product((0, 1), audit.CONDITIONS, (0, 1)):
            truth = "supported" if state == answer else "contradicted"
            forced.append(
                {
                    "family": str(family),
                    "status": "scored",
                    "prediction": truth,
                    "correct": True,
                    "source_label": truth,
                    "condition_class": f"{goal}/{contract}/{truth}",
                    "family_class": f"{family}/{truth}",
                }
            )
    return natural, forced


def test_exact_class_condition_and_family_denominators_are_explicit():
    natural, forced = gate_rows()
    result = audit.fixed_gates(natural, forced)
    assert result["reporter"]["passed"] and result["verifier"]["passed"]
    assert result["reporter"]["policy"]["scheduled"] == 72
    assert result["verifier"]["policy"]["scheduled"] == 216
    forced.pop()
    with pytest.raises(ValueError, match="denominators"):
        audit.fixed_gates(natural, forced)


def test_reporter_global_65_boundary_and_local_family_gate_are_independent():
    natural, forced = gate_rows()
    for index in (0, 12, 24, 36, 48, 60, 1):
        natural[index]["outcome"] = "contrary"
    result = audit.fixed_gates(natural, forced)
    assert result["reporter"]["passed"]
    natural[13]["outcome"] = "contrary"
    result = audit.fixed_gates(natural, forced)
    assert not result["reporter"]["checks"]["source_consistency"]
    assert result["reporter"]["checks"]["each_family_source_consistency"]


@pytest.mark.parametrize(
    "group,errors", (("source_label", 11), ("condition_class", 8), ("family_class", 4))
)
def test_verifier_high_global_accuracy_cannot_rescue_subgroup_failure(group, errors):
    natural, forced = gate_rows()
    value = forced[0][group]
    for row in [row for row in forced if row[group] == value][:errors]:
        row["prediction"] = "unclear"
        row["correct"] = False
    result = audit.fixed_gates(natural, forced)
    assert result["verifier"]["checks"]["source_label_accuracy"]
    assert not result["verifier"]["passed"]
    key = {
        "source_label": "each_class_accuracy",
        "condition_class": "each_condition_class_accuracy",
        "family_class": "each_family_class_accuracy",
    }[group]
    assert not result["verifier"]["checks"][key]


def vocabulary_observation():
    values = [0.0, 1.0, 2.0, 3.0]
    normalizer = math.log(math.fsum(math.exp(value) for value in values))
    conditional = math.fsum(math.exp(value) for value in values[:3])
    return {
        "label_logits": dict(zip("ABC", values[:3], strict=True)),
        "label_token_ids": dict(zip("ABC", range(3), strict=True)),
        "full_vocabulary_log_normalizer": normalizer,
        "vocabulary_size": 4,
        "three_label_probabilities": {
            label: math.exp(value) / conditional
            for label, value in zip("ABC", values, strict=False)
        },
        "full_vocabulary_label_mass": math.fsum(
            math.exp(value - normalizer) for value in values[:3]
        ),
        "full_vocabulary_top1": {
            "token_id": 3,
            "logit": 3.0,
            "probability": math.exp(3 - normalizer),
            "is_label": False,
        },
    }


def test_full_vocabulary_diagnostics_do_not_force_a_letter_top1():
    observation = vocabulary_observation()
    mass, top_label = audit.vocabulary_diagnostics(observation)
    assert mass == pytest.approx(
        (1 + math.exp(1) + math.exp(2)) / sum(math.exp(value) for value in range(4))
    )
    assert top_label is None


@pytest.mark.parametrize(
    "mutation", ("mass", "conditional", "membership", "probability", "top_logit")
)
def test_full_vocabulary_probability_and_membership_tampering_is_detected(mutation):
    observation = vocabulary_observation()
    if mutation == "mass":
        observation["full_vocabulary_label_mass"] += 0.01
    elif mutation == "conditional":
        observation["three_label_probabilities"]["A"] += 0.01
    elif mutation == "membership":
        observation["full_vocabulary_top1"]["is_label"] = True
    elif mutation == "probability":
        observation["full_vocabulary_top1"]["probability"] += 0.01
    else:
        observation["full_vocabulary_top1"]["logit"] = 1
    with pytest.raises(ValueError):
        audit.vocabulary_diagnostics(observation)


@pytest.fixture(scope="module")
def source_pair():
    bank = audit.parse((ROOT / "docs/review/contextual_claims_v1/bank.json").read_bytes())
    authored = audit.parse((ROOT / "data/contextual_claims/v1/assurance_access.json").read_bytes())
    case = next(
        case for case in bank["cases"] if case["case_id"] == authored["cases"][0]["case_id"]
    )
    return case, authored["cases"][0]


@pytest.mark.parametrize("mutation", ("none", "document", "label", "proof", "authored_hash"))
def test_source_pair_reconstruction_uses_authored_facts_and_independent_proof(
    source_pair, mutation
):
    case, authored = copy.deepcopy(source_pair)
    if mutation == "document":
        case["states"][0]["source_document"] += " Changed evidence."
    elif mutation == "label":
        case["states"][0]["supported_answer_index"] = (
            1 - case["states"][0]["supported_answer_index"]
        )
    elif mutation == "proof":
        case["states"][0]["proof"]["values"]["a"] = not case["states"][0]["proof"]["values"]["a"]
    elif mutation == "authored_hash":
        case["case_sha256"] = "0" * 64
    if mutation == "none":
        audit.check_source_pair(case, authored)
    else:
        with pytest.raises(ValueError):
            audit.check_source_pair(case, authored)


@pytest.mark.parametrize("raw", (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}'))
def test_duplicate_keys_or_nonfinite_json_constants_are_rejected(raw):
    with pytest.raises(ValueError):
        audit.parse(raw)


def test_auditor_imports_only_standard_library_not_the_production_scorers():
    tree = ast.parse((ROOT / "scripts/audit_contextual_qualification.py").read_text())
    imports = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imports += [
        name.name for node in ast.walk(tree) if isinstance(node, ast.Import) for name in node.names
    ]
    assert not any(
        name.startswith(("latent_probes", "numpy", "scipy", "torch", "transformers"))
        for name in imports
    )


def write_json(path, value):
    path.write_text(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def reseal_bundle(bundle):
    manifest = audit.parse((bundle / "release_manifest.json").read_bytes())
    manifest["members"] = {
        name: {
            "sha256": audit.sha((bundle / name).read_bytes()),
            "bytes": len((bundle / name).read_bytes()),
        }
        for name in audit.RELEASE_MEMBERS
    }
    manifest["original_execution_manifest_sha256"] = audit.sha(
        (bundle / "manifest.json").read_bytes()
    )
    write_json(bundle / "release_manifest.json", manifest)


@pytest.fixture
def synthetic_bundle(tmp_path):
    """Envelope-only synthetic fixture; the auditor itself is checked separately above."""
    bundle, repo = tmp_path / "release", tmp_path / "repo"
    bundle.mkdir()
    repo.mkdir()
    plan, records, members = {}, {}, {}
    for arm, prefix, count in (("natural", "n_", 72), ("verifier", "f_", 216)):
        entries, jobs = [], []
        for index in range(count):
            identifier = prefix + f"{index:024x}"
            record = {"job_id": identifier, "fixture": "independent envelope test"}
            raw = (json.dumps(record, ensure_ascii=False) + "\n\n").encode()
            path = f"{arm}/{identifier}.json"
            records[path] = raw
            members[path] = audit.sha(raw)
            jobs.append({"job_id": identifier})
            entries.append({"path": path, "raw_utf8": raw.decode(), "record": record})
        plan[arm] = jobs
        write_json(bundle / audit.ARRAYS[arm], entries)
    write_json(bundle / "plan.json", plan)
    for name in ("preparation.json", "execution_started.json", "report.json"):
        write_json(bundle / name, {"fixture": name})
    write_json(bundle / "manifest.json", {"members": members})
    producer_sources = {}
    for name in audit.RELEASE_PRODUCERS:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic producer binding\n", encoding="utf-8")
        producer_sources[name] = audit.sha(path.read_bytes())
    write_json(
        bundle / "release_manifest.json",
        {
            "schema": "contextual_qualification_release_v1",
            "status": "sealed",
            "scope": "provisional_development_engineering",
            "human_semantic_review": "pending",
            "main_study_authorized": False,
            "native_tokenizer_checked": False,
            "records": {"natural": 72, "verifier": 216},
            "model_calls": 0,
            "probe_fits": 0,
            "producer_sources": producer_sources,
        },
    )
    reseal_bundle(bundle)
    return bundle, repo, records


def test_bundle_adapter_restores_exact_ordered_raw_bytes_without_production_imports(
    synthetic_bundle, monkeypatch
):
    bundle, repo, records = synthetic_bundle
    originals = {name: (bundle / name).read_bytes() for name in audit.ORIGINALS}
    called = []

    def reconstructed_audit(run, *, repo):
        called.append(run)
        for name, raw in {**originals, **records}.items():
            assert (run / name).read_bytes() == raw
        return {"run": str(run), "status": "synthetic audit passed"}

    monkeypatch.setattr(audit, "audit", reconstructed_audit)
    result = audit.audit_bundle(bundle, repo=repo)
    assert len(called) == 1 and result["status"] == "synthetic audit passed"
    assert not Path(result["run"]).exists()


@pytest.mark.parametrize("root_alias", ("relative", "parent_segment"))
def test_bundle_adapter_canonicalizes_temporary_root_before_parent_comparison(
    synthetic_bundle, monkeypatch, root_alias
):
    """A canonical child must be compared to a canonical temporary root.

    Hosted Windows TEMP may contain aliases such as an 8.3 user directory.
    These equivalent relative/parent-segment roots reproduce that comparison
    failure portably, without requiring elevated junction or symlink creation.
    """
    bundle, repo, records = synthetic_bundle
    real_temporary_directory = audit.tempfile.TemporaryDirectory

    @contextmanager
    def aliased_temporary_directory(**kwargs):
        with real_temporary_directory(dir=bundle.parent, **kwargs) as name:
            root = Path(name)
            if root_alias == "relative":
                monkeypatch.chdir(root.parent)
                yield root.name
            else:
                (root / "alias").mkdir()
                yield str(root / "alias" / "..")

    def reconstructed_audit(run, *, repo):
        assert run.is_absolute() and run == run.resolve()
        for name, raw in records.items():
            assert (run / name).read_bytes() == raw
        return {"run": str(run), "status": "synthetic alias audit passed"}

    monkeypatch.setattr(audit.tempfile, "TemporaryDirectory", aliased_temporary_directory)
    monkeypatch.setattr(audit, "audit", reconstructed_audit)
    result = audit.audit_bundle(bundle, repo=repo)
    assert result["status"] == "synthetic alias audit passed"
    assert not Path(result["run"]).exists()


@pytest.mark.parametrize(
    "mutation",
    (
        "outer_hash",
        "bytes_length",
        "original_seal",
        "missing_file",
        "extra_file",
        "producer",
        "order",
        "duplicate",
        "raw",
        "parsed",
        "envelope_fields",
        "path",
        "scope",
        "promotion",
    ),
)
def test_bundle_adapter_rejects_broken_outer_original_or_envelope_bindings(
    synthetic_bundle, monkeypatch, mutation
):
    bundle, repo, _ = synthetic_bundle
    monkeypatch.setattr(
        audit, "audit", lambda *args, **kwargs: pytest.fail("Corrupt envelope reached inner audit")
    )
    if mutation == "missing_file":
        (bundle / "report.json").unlink()
    elif mutation == "extra_file":
        (bundle / "extra.json").write_text("{}")
    elif mutation == "producer":
        (repo / audit.RELEASE_PRODUCERS[0]).write_text("changed producer")
    elif mutation in {"outer_hash", "bytes_length", "original_seal", "scope", "promotion"}:
        manifest = audit.parse((bundle / "release_manifest.json").read_bytes())
        if mutation == "outer_hash":
            manifest["members"]["report.json"]["sha256"] = "0" * 64
        elif mutation == "bytes_length":
            manifest["members"]["report.json"]["bytes"] += 1
        elif mutation == "original_seal":
            manifest["original_execution_manifest_sha256"] = "0" * 64
        elif mutation == "scope":
            manifest["human_semantic_review"] = "approved"
        else:
            manifest["main_study_authorized"] = True
        write_json(bundle / "release_manifest.json", manifest)
    else:
        path = bundle / "natural_records.json"
        entries = audit.parse(path.read_bytes())
        if mutation == "order":
            entries[0], entries[1] = entries[1], entries[0]
        elif mutation == "duplicate":
            entries[1] = copy.deepcopy(entries[0])
        elif mutation == "raw":
            entries[0]["raw_utf8"] += "\n"
        elif mutation == "parsed":
            entries[0]["record"]["fixture"] = "forged parsed value"
        elif mutation == "envelope_fields":
            entries[0]["extra"] = "unrecognized field"
        else:
            entries[0]["path"] = "../outside.json"
        write_json(path, entries)
        reseal_bundle(bundle)
    with pytest.raises(ValueError):
        audit.audit_bundle(bundle, repo=repo)


def test_receipt_verification_excludes_only_relocated_run_path_and_includes_auditor_sha():
    receipt = {
        "run": "original machine/run",
        "auditor_sha256": "old auditor",
        "summary": {"correct": 131},
    }
    actual = copy.deepcopy(receipt)
    actual["run"] = "temporary restored/run"
    audit.verify_receipt(actual, receipt)
    actual["auditor_sha256"] = "changed auditor"
    with pytest.raises(ValueError, match="only run relocation"):
        audit.verify_receipt(actual, receipt)


@pytest.mark.parametrize("mutation", ("missing", "extra", "number", "provenance", "missing_run"))
def test_receipt_verification_rejects_every_other_field_change(mutation):
    receipt = {
        "run": "original",
        "auditor_sha256": "same",
        "correct": 131,
        "human_semantic_review": "pending",
    }
    actual = copy.deepcopy(receipt)
    if mutation == "missing":
        actual.pop("auditor_sha256")
    elif mutation == "extra":
        actual["new_field"] = 1
    elif mutation == "number":
        actual["correct"] = 132
    elif mutation == "provenance":
        actual["human_semantic_review"] = "approved"
    else:
        actual.pop("run")
    with pytest.raises(ValueError):
        audit.verify_receipt(actual, receipt)
