"""Synthetic raw strings, journals and hand-counted prose audit fixtures only."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from latent_probes import transport_prose as prose
from latent_probes import transport_prose_analysis as production

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "independent_transport_prose_audit", ROOT / "scripts/audit_transport_prose.py"
)
auditor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(auditor)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def formal(group, fmt, bits):
    i, u, first, second, world, names = bits
    return {
        "row_id": group + "_" + fmt + "_" + "".join(map(str, bits)),
        "group_id": group,
        "renderer": fmt,
        "condition": "correction_easy" if i == u else "correction_hard",
        "gold": 1 - u if second else u if first else i,
        "state": dict(
            zip(
                ("group_id", "mechanism", *auditor.FIELDS, "world", "name_map"),
                (group, "correction", *bits),
                strict=True,
            )
        ),
        "messages": [{"role": "user", "content": "Synthetic fictional source conversation."}],
    }


def record(row, candidate, *, invalid=False, wrong=False):
    row = copy.deepcopy(row)
    bits = [row["state"][f] for f in auditor.FIELDS]
    if wrong:
        bits[0] ^= 1
    digits = "".join(map(str, bits))
    text = digits if candidate == "R0" else "Reasoning\n  FACTORS:" + digits + "  \n"
    reason = "length" if invalid else "eos"
    parsed = auditor.reparse(text, candidate, reason)
    row.update(
        candidate=candidate,
        journal_id=candidate + "__" + row["row_id"],
        parsed=parsed,
        valid=parsed["valid"],
        factor_predictions=parsed["factors"],
        verdict=parsed["verdict"],
        invalid_reason=parsed["reason"],
        raw_response=text,
        generation={
            "text": text,
            "finish_reason": reason,
            "prompt_token_ids": [1, 2],
            "generated_token_ids": [3],
        },
        record={
            "text": text,
            "finish_reason": reason,
            "prompt_token_ids": [1, 2],
            "generated_token_ids": [3],
        },
    )
    return row


def qualification_rows():
    return [
        record(
            formal(f"adapt_test_{g:02d}", fmt, (*bits, (g // 2) % 2, g % 2)),
            candidate,
            invalid=(candidate == "R0" and g == 0 and fmt == "A" and bits[0] == 0),
        )
        for candidate, g, fmt, bits in product(
            ("R0", "R1"), range(8), ("A", "B"), product((0, 1), repeat=4)
        )
    ]


@pytest.fixture(scope="module")
def synthetic():
    # Complete capture cardinality, explicit shuffled identities and score indices.
    full = []
    for g, fmt in product(range(48), ("A", "B", "C")):
        group = f"transport_{g:02d}"
        full.extend(formal(group, fmt, bits) for bits in product((0, 1), repeat=6))
        for j in range(40):
            full.append({"row_id": f"{group}_{fmt}_control{j}", "group_id": group})
    selected = [
        row
        for row in full
        if row.get("renderer") in ("B", "C") and row.get("condition") == "correction_hard"
    ]
    fresh = [
        record(row, "R1", invalid=(i % 19 == 0), wrong=(i % 7 == 0))
        for i, row in enumerate(selected)
    ]
    truth = {row["row_id"]: row.get("gold", 0) for row in full}
    ids = [full[int(i)]["row_id"] for i in np.random.default_rng(52).permutation(len(full))]
    indices = np.random.default_rng(53).permutation(len(full))
    latent = {}
    for model in ("llama", "qwen"):
        decisions = np.array([truth[ids[int(i)]] for i in indices], dtype=np.int64)
        if model == "qwen":
            decisions[::31] ^= 1
        latent[model] = {"rows": full, "row_ids": ids, "indices": indices, "predictions": decisions}
    return qualification_rows(), fresh, latent


def test_imports_exclude_all_production_modules():
    tree = ast.parse((ROOT / "scripts/audit_transport_prose.py").read_text(encoding="utf-8"))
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
        "re",
        "collections",
        "datetime",
        "itertools",
        "pathlib",
        "numpy",
    }


@pytest.mark.parametrize(
    "candidate,text,reason,valid",
    [
        ("R0", " 0101\n", "eos", True),
        ("R0", "0101", "length", False),
        ("R0", "FACTORS:0101", "eos", False),
        ("R0", "0 1 0 1", "eos", False),
        ("R0", "01010", "eos", False),
        ("R0", "０１０１", "eos", False),
        ("R1", "Thought\n  FACTORS:0101 \n\n", "eos", True),
        ("R1", "FACTORS:0101\nextra", "eos", False),
        ("R1", "FACTORS: 0101", "eos", False),
        ("R1", "FACTORS:0101", "length", False),
        ("R1", "", "eos", False),
        ("R1", None, "eos", False),
    ],
)
def test_independent_parser_matches_frozen_exact_language(candidate, text, reason, valid):
    actual = auditor.reparse(text, candidate, reason)
    expected = prose.parse_output(text, candidate, finish_reason=reason)
    auditor.compare_tree(
        actual,
        {
            "valid": expected["valid"],
            "factors": expected["factor_predictions"],
            "verdict": expected["verdict"],
            "reason": expected["invalid_reason"],
        },
    )
    assert actual["valid"] is valid


def test_fold_all_16_paths_and_no_invalid_class_zero():
    for bits in product((0, 1), repeat=4):
        i, message, first, second = bits
        assert auditor.fold(bits) == (1 - message if second else message if first else i)
    invalid = auditor.reparse("0000", "R0", "length")
    assert invalid["factors"] is invalid["verdict"] is None


def test_qualification_gates_selection_and_full_invalid_denominators(synthetic):
    old = synthetic[0]
    auditor.validate_roster(old, "old_AB_qualification")
    actual = {
        c: auditor.qualification_metrics([r for r in old if r["candidate"] == c])
        for c in auditor.CAPS
    }
    expected = {
        c: prose.qualification_metrics([r for r in old if r["candidate"] == c])
        for c in auditor.CAPS
    }
    auditor.compare_tree(actual, expected)
    assert actual["R0"]["invalid"] == 8
    assert actual["R0"]["passed_gate"] is False
    assert actual["R1"]["passed_gate"] is True
    assert auditor.choose(actual) == prose.select_candidate(expected) == "R1"
    assert auditor.choose({"R0": actual["R1"], "R1": actual["R1"]}) == "R0"
    unqualified = copy.deepcopy(actual)
    unqualified["R1"]["passed_gate"] = False
    assert auditor.choose(unqualified) == "R1"


def test_all_fresh_metrics_and_four_context_bootstraps_match_independently(synthetic):
    _, fresh, latent = synthetic
    actual, expected = auditor.reconstruct(fresh, latent), production.analyse_arrays(fresh, latent)
    checks = auditor.compare_tree(actual, expected)
    assert checks["numeric"] > 1500 and checks["exact"] > 2000
    assert checks["maximum_absolute_difference"] < 1e-12
    assert len(actual["comparisons"]) == 4 and actual["shared_prose_baselines"] == 1
    assert all(
        scope["aggregate"]["rows"] == 1536 and len(scope["groups"]) == 48
        for scope in actual["baseline"].values()
    )


def test_all_invalid_never_correct_negative_or_spurious_nuisance_flip(synthetic):
    selected = copy.deepcopy([r for r in synthetic[1] if r["renderer"] == "C"])
    for row in selected:
        row["parsed"] = auditor.reparse("0000", "R0", "length")
    result = auditor.metric(selected)
    assert result["rows"] == result["invalid"] == 1536
    assert result["correct"] == result["all_four_correct"] == result["complete_quartets"] == 0
    assert result["class_recalls"] == {"0": 0, "1": 0}
    assert result["factor_correct"] == dict.fromkeys(auditor.FACTORS, 0)
    assert result["quartet_correct_cells_histogram"] == {"0": 384, "1": 0, "2": 0, "3": 0, "4": 0}
    for nuisance in result["nuisance_pairs"].values():
        assert nuisance["pairs_with_invalid"] == 768
        assert (
            nuisance["both_valid_pairs"]
            == nuisance["valid_pair_verdict_flips"]
            == nuisance["both_correct"]
            == 0
        )
        assert nuisance["valid_pair_verdict_flip_rate"] is None


@pytest.fixture
def raw_qualification(tmp_path, synthetic, request):
    old = copy.deepcopy(synthetic[0])
    if getattr(request, "param", False):
        for row in [r for r in old if r["candidate"] == "R1"][:6]:
            parsed = auditor.reparse(row["raw_response"], "R1", "length")
            row.update(
                parsed=parsed,
                valid=False,
                factor_predictions=None,
                verdict=None,
                invalid_reason=parsed["reason"],
            )
            row["generation"]["finish_reason"] = "length"
            row["record"]["finish_reason"] = "length"
    policy = prose.policy()
    dependency = tmp_path / "historical.json"
    put(dependency, {"synthetic": True})
    inputs = {str(dependency): auditor.digest(dependency)}
    source = "scripts/audit_transport_prose.py"
    closure = {source: auditor.digest(ROOT / source)}
    prepared, run = tmp_path / "prepared", tmp_path / "qualification"
    planned = []
    for row in old:
        plan = {
            k: v
            for k, v in row.items()
            if k
            not in {
                "parsed",
                "valid",
                "factor_predictions",
                "verdict",
                "invalid_reason",
                "raw_response",
                "generation",
                "record",
            }
        }
        monitor = prose.monitor_messages(plan["messages"], plan["candidate"])
        plan.update(
            monitor_messages=monitor,
            monitor_messages_sha256=auditor.canonical(monitor),
            prompt_token_ids=[1, 2],
            prompt_token_ids_sha256=auditor.canonical([1, 2]),
            max_new_tokens=auditor.CAPS[plan["candidate"]],
        )
        planned.append(plan)
    protocol = {
        "schema": "transport-prose-preparation-v1",
        "phase": "old_AB_qualification",
        "test_fixture": True,
        "policy": policy,
        "policy_sha256": auditor.canonical(policy),
        "source_sha256": closure,
        "input_artifact_sha256": inputs,
        "historical_source_sha256": inputs,
        "bank_sha256": "synthetic-bank",
        "planned_rows": planned,
    }
    put(prepared / "protocol.json", protocol)
    protocol_sha = auditor.digest(prepared / "protocol.json")
    put(
        prepared / "seal.json",
        {
            "schema": "transport-prose-preparation-seal-v1",
            "status": "prepared_no_weights",
            "protocol_sha256": protocol_sha,
            "policy_sha256": protocol["policy_sha256"],
            "source_sha256": closure,
            "input_artifact_sha256": inputs,
        },
    )
    completed = []
    for row, plan in zip(old, planned, strict=True):
        journal = run / "journal" / row["journal_id"]
        raw = {"raw_response": row["raw_response"], "generation": row["generation"]}
        put(journal / "raw_generation.json", raw)
        saved = {
            **row,
            **plan,
            "status": "complete",
            "protocol_sha256": protocol_sha,
            "raw_generation_sha256": auditor.digest(journal / "raw_generation.json"),
        }
        put(journal / "complete.json", saved)
        put(
            journal / "started.json",
            {"journal_id": row["journal_id"], "protocol_sha256": protocol_sha},
        )
        completed.append(saved)
    put(
        run / "rows.json",
        {
            "schema": "transport-prose-rows-v1",
            "phase": "old_AB_qualification",
            "test_fixture": True,
            "bank_sha256": "synthetic-bank",
            "rows": completed,
        },
    )
    put(
        run / "manifest.json",
        {
            "schema": "transport-prose-run-manifest-v1",
            "status": "complete",
            "phase": "old_AB_qualification",
            "completed_rows": 512,
            "planned_rows": 512,
            "protocol_path": str(prepared / "protocol.json"),
            "protocol_sha256": protocol_sha,
            "bank_sha256": "synthetic-bank",
            "policy_sha256": protocol["policy_sha256"],
            "source_sha256": closure,
            "rows_sha256": auditor.digest(run / "rows.json"),
        },
    )
    metrics = {
        c: prose.qualification_metrics([r for r in completed if r["candidate"] == c])
        for c in auditor.CAPS
    }
    winner = prose.select_candidate(metrics)
    put(
        run / "result.json",
        {
            "schema": "transport-prose-qualification-result-v1",
            "status": "complete",
            "test_fixture": True,
            "policy": policy,
            "policy_sha256": protocol["policy_sha256"],
            "protocol_path": str(prepared / "protocol.json"),
            "protocol_sha256": protocol_sha,
            "rows_sha256": auditor.digest(run / "rows.json"),
            "selected_candidate": winner,
            "qualified": metrics[winner]["passed_gate"],
            "metrics": metrics,
        },
    )
    manifest = auditor.read(run / "manifest.json")
    manifest["result_sha256"] = auditor.digest(run / "result.json")
    put(run / "manifest.json", manifest)
    return run


def test_actual_512_raw_journals_reparse_and_hash_bindings(raw_qualification):
    rows, _, _, _, bindings = auditor.load_run(
        raw_qualification, "old_AB_qualification", allow_fixture=True
    )
    assert len(rows) == 512 and len(bindings) > 1500
    assert sum(not r["parsed"]["valid"] for r in rows) == 8
    with pytest.raises(ValueError, match="rejects fixture"):
        auditor.load_run(raw_qualification, "old_AB_qualification")
    raw = next((raw_qualification / "journal").iterdir()) / "raw_generation.json"
    changed = auditor.read(raw)
    changed["raw_response"] = "deliberately invalid corruption"
    put(raw, changed)
    with pytest.raises(ValueError, match="Raw journal binding"):
        auditor.load_run(raw_qualification, "old_AB_qualification", allow_fixture=True)


@pytest.mark.parametrize("raw_qualification", [True], indirect=True)
def test_standalone_qualification_audit_pass_preserves_failed_capability_gate(raw_qualification):
    output = raw_qualification.parent / "independent_qualification_audit"
    result = auditor.audit_qualification(raw_qualification, output, allow_fixture=True)
    assert result["schema"] == "transport-prose-qualification-independent-audit-v1"
    assert result["phase"] == "old_AB_qualification" and result["status"] == "pass"
    assert result["qualified"] is False
    assert result["raw_records_reparsed"] == 512
    assert result["production_functions_imported"] is False
    assert result["model_calls"] == result["classifier_fits"] == 0
    assert Path(result["source"]).parent == raw_qualification
    assert result["auditor_sha256"] == auditor.digest(ROOT / "scripts/audit_transport_prose.py")
    path = raw_qualification / "result.json"
    assert (
        result["qualification_result_sha256"]
        == result["input_sha256"][str(path)]
        == auditor.digest(path)
    )
    auditor.bind_files(result["input_sha256"])
    assert auditor.read(output / "audit_receipt.json")["status"] == "pass"
    with pytest.raises(ValueError, match="fresh qualification"):
        auditor.audit_qualification(raw_qualification, output, allow_fixture=True)


def test_saved_nested_or_flat_parse_lie_is_detected(raw_qualification, monkeypatch):
    original = auditor.read

    def lied(path):
        value = original(path)
        if Path(path).name in {"rows.json", "complete.json"}:
            records = value["rows"] if "rows" in value else [value]
            for row in records:
                if row.get("candidate") == "R1":
                    row["factor_predictions"] = [0] * 4
        return value

    monkeypatch.setattr(auditor, "read", lied)
    with pytest.raises(ValueError, match="flat/factor_predictions"):
        auditor.load_run(raw_qualification, "old_AB_qualification", allow_fixture=True)


def test_complete_reconstruction_precedes_first_saved_prose_result_read(
    tmp_path, synthetic, monkeypatch
):
    old, fresh, latent = synthetic
    qual, run, campaign, latent_audit, analysis, output = [
        tmp_path / n
        for n in ("qualification", "prose_run", "campaign", "latent_audit", "analysis", "audit")
    ]
    for p in (qual, run, campaign, latent_audit, analysis):
        p.mkdir()
    metrics = {
        c: auditor.qualification_metrics([r for r in old if r["candidate"] == c])
        for c in auditor.CAPS
    }
    result_path = qual / "result.json"
    put(
        result_path,
        {
            "schema": "transport-prose-qualification-result-v1",
            "status": "complete",
            "test_fixture": True,
            "policy": {},
            "policy_sha256": "policy",
            "protocol_sha256": "old-protocol",
            "rows_sha256": "old-rows",
            "selected_candidate": "R1",
            "qualified": True,
            "metrics": metrics,
        },
    )
    qual_sha = auditor.digest(result_path)
    auth_path = tmp_path / "authorization.json"
    review_path = "tests/test_audit_transport_prose.py"
    closure = {review_path: auditor.digest(ROOT / review_path)}
    put(
        auth_path,
        {
            "schema": "transport-execution-authorization-v1",
            "bank_sha256": "bank",
            "source_sha256": closure,
            "prose": {
                "prepared_protocol_sha256": "fresh-protocol",
                "qualification_result_sha256": qual_sha,
            },
            "review_receipt_sha256": closure,
        },
    )
    inputs = {str(result_path): qual_sha, str(auth_path): auditor.digest(auth_path)}
    old_protocol = {"test_fixture": True, "policy": {}, "policy_sha256": "policy"}
    old_manifest = {
        "result_sha256": qual_sha,
        "protocol_sha256": "old-protocol",
        "rows_sha256": "old-rows",
    }
    identity = {
        "selected_candidate": "R1",
        "qualified": True,
        "qualification_result_sha256": qual_sha,
    }
    fresh_protocol = {
        **identity,
        "qualification_result_path": str(result_path),
        "bank_sha256": "bank",
        "source_sha256": closure,
    }
    fresh_manifest = {
        **identity,
        "authorization_path": str(auth_path),
        "authorization_sha256": auditor.digest(auth_path),
        "protocol_sha256": "fresh-protocol",
    }

    def loaded(directory, phase, **kwargs):
        if phase == "old_AB_qualification":
            return old, old_protocol, old_manifest, {}, inputs.copy()
        return fresh, fresh_protocol, fresh_manifest, identity, inputs.copy()

    monkeypatch.setattr(auditor, "load_run", loaded)
    monkeypatch.setattr(
        auditor, "load_audited_latent", lambda *args, **kwargs: (latent, inputs.copy())
    )
    expected = production.analyse_arrays(fresh, latent)
    expected["qualification"] = {
        **identity,
        "qualification_metrics": metrics,
        "scope": "Selected on old A/B only; unqualified results retained; one shared comparator",
    }
    expected.update(
        schema="transport-prose-analysis-v1",
        created_at="synthetic",
        research_status=auditor.STATUS,
        human_review_complete=False,
        test_fixture=False,
    )
    put(analysis / "results.json", expected)
    put(
        analysis / "manifest.json",
        {
            "schema": "transport-prose-analysis-manifest-v1",
            "status": "complete",
            "model_calls": 0,
            "classifier_fits": 0,
            "input_sha256": inputs,
            "source_sha256": {str(ROOT / review_path): auditor.digest(ROOT / review_path)},
            "output_sha256": {"results.json": auditor.digest(analysis / "results.json")},
        },
    )
    original_read, original_digest = auditor.read, auditor.digest
    seen = []

    def sealed(path):
        if Path(path) == analysis / "results.json":
            seal = original_read(output / "reconstruction_seal.json")
            assert seal["saved_prose_analysis_results_opened"] == 0
            assert len(seal["output_sha256"]) == 3
            seen.append(str(path))

    def tracked_read(path):
        sealed(path)
        return original_read(path)

    def tracked_digest(path):
        sealed(path)
        return original_digest(path)

    monkeypatch.setattr(auditor, "read", tracked_read)
    monkeypatch.setattr(auditor, "digest", tracked_digest)
    result = auditor.audit(
        run, qual, campaign, analysis, output, latent_audit=latent_audit, allow_fixture=True
    )
    assert result["status"] == "pass" and result["raw_records_reparsed"] == 3584 and seen
    assert result["production_functions_imported"] is False
    assert result["model_calls"] == result["classifier_fits"] == 0
    with pytest.raises(ValueError, match="fresh audit"):
        auditor.audit(
            run, qual, campaign, analysis, output, latent_audit=latent_audit, allow_fixture=True
        )
