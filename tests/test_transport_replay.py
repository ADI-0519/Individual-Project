"""Tiny packaging fixtures: relocation, strict inventories and distrust of answers.

Fixture helper snapshots below deliberately implement toy statistics. Scientific
metric behavior remains covered by the separately frozen auditor tests.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location("transport_packaging_test_" + path.stem, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


COMMON = """
import numpy as np
def compare_tree(expected, actual):
    assert expected == actual, "Reconstructed values differ"
    return {"toy_exact_comparison": 1}
"""
LATENT = (
    COMMON
    + """
RESULT_METADATA = {"schema", "created_at", "model_key", "human_review_complete", "research_status", "test_fixture"}
def validate_rows(rows):
    assert len(rows) == 3
def reconstruct_metrics(rows, arrays, output, strict, model, answer_token_ids=None):
    return {"toy_total_correct": sum(int(p == r["gold"]) for p, r in zip(arrays["Mixed512__verdicts"], rows))}
"""
)
PROSE = (
    COMMON
    + """
CAPS = {"R0": 8, "R1": 128}
def reparse(text, candidate, finish_reason):
    if finish_reason != "eos":
        return {"valid": False, "factors": None, "verdict": None, "reason": "Generation did not finish at EOS"}
    digits = text.strip() if candidate == "R0" else text.strip().split(":")[-1]
    bits = [int(x) for x in digits]
    return {"valid": True, "factors": bits, "verdict": 1-bits[1] if bits[3] else bits[1] if bits[2] else bits[0], "reason": None}
def validate_roster(rows, phase):
    assert len(rows) == 2
def qualification_metrics(rows):
    return {"passed_gate": False, "rows": len(rows)}
def choose(metrics):
    return "R0"
def reconstruct(rows, latent):
    return {"toy_prose_correct": sum(int(r["parsed"]["verdict"] == r["gold"]) for r in rows)}
"""
)


def state(group):
    return {
        "group_id": group,
        "mechanism": "correction",
        "initial": 0,
        "update": 1,
        "first_receipt": 0,
        "receipt": 0,
        "world": 0,
        "name_map": 0,
    }


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


@pytest.fixture
def bundle(tmp_path):
    replay, exporter = module("replay_transport.py"), module("export_transport_replay.py")
    output = tmp_path / "bundle"
    (output / "code").mkdir(parents=True)
    (output / "code/audit_transport.py").write_text(LATENT, encoding="utf-8")
    (output / "code/audit_transport_prose.py").write_text(PROSE, encoding="utf-8")
    shutil.copyfile(ROOT / "scripts/replay_transport.py", output / "replay_transport.py")
    rows = [
        {
            "row_id": "toy_" + renderer,
            "group_id": "toy_00",
            "partition": "test",
            "split": "test",
            "renderer": renderer,
            "condition": "correction_hard",
            "state": state("toy_00"),
            "gold": 0,
            "output_logits": {
                "argmax_token_id": 6,
                "argmax_tie_count": 1,
                "yes_logprob": -1.5,
                "no_logprob": -0.5,
                "yes_minus_no": -1.0,
            },
        }
        for renderer in "ABC"
    ]
    for key in replay.MODELS:
        directory = output / "data" / key
        directory.mkdir(parents=True)
        exporter.compressed_json(
            directory / "rows.json.gz", {"rows": rows, "answer_token_ids": {"YES": 5, "NO": 6}}
        )
        arrays = {"row_ids": np.array([r["row_id"] for r in rows])}
        for arm in replay.ARMS:
            indices = np.array([0, 1] if arm == "Offset_AB_only" else [0, 1, 2], dtype=np.int64)
            margins = np.tile([-1.0, 1.0, -1.0, -1.0], (len(indices), 1))
            arrays[arm + "__indices"] = indices
            arrays[arm + "__factor_margins"] = margins
            arrays[arm + "__factor_predictions"] = (margins > 0).astype(np.int64)
            arrays[arm + "__verdicts"] = np.zeros(len(indices), dtype=np.int64)
        np.savez_compressed(directory / "predictions.npz", **arrays)
        np.savez_compressed(
            directory / "output.npz",
            output_margins=np.full(3, -1.0, dtype=np.float64),
            strict_first_token_correct=np.ones(3, dtype=bool),
        )
        exporter.compressed_json(
            output / "expected" / (key + ".json.gz"),
            {
                "toy_total_correct": 3,
                "schema": "fixture-only",
                "created_at": "fixture",
                "model_key": key,
                "human_review_complete": False,
                "research_status": "fixture",
                "test_fixture": True,
            },
        )
    qualification = []
    for candidate, renderer in (("R0", "A"), ("R1", "B")):
        qualification.append(
            {
                "row_id": "old_" + renderer,
                "group_id": "old_00",
                "renderer": renderer,
                "condition": "correction_hard",
                "state": state("old_00"),
                "gold": 0,
                "candidate": candidate,
                "journal_id": candidate + "__old_" + renderer,
                "raw_response": "0000" if candidate == "R0" else "FACTORS:0000",
                "finish_reason": "eos",
                "generated_token_count": 3,
                "max_new_tokens": 8 if candidate == "R0" else 128,
            }
        )
    fresh = [
        {
            "row_id": "toy_" + renderer,
            "group_id": "toy_00",
            "renderer": renderer,
            "condition": "correction_hard",
            "state": state("toy_00"),
            "gold": 0,
            "candidate": "R0",
            "journal_id": "R0__toy_" + renderer,
            "raw_response": "0000",
            "finish_reason": "eos",
            "generated_token_count": 3,
            "max_new_tokens": 8,
        }
        for renderer in "BC"
    ]
    exporter.compressed_json(output / "data/prose/qualification.json.gz", qualification)
    exporter.compressed_json(output / "data/prose/fresh.json.gz", fresh)
    metrics = {candidate: {"passed_gate": False, "rows": 1} for candidate in ("R0", "R1")}
    exporter.compressed_json(
        output / "expected/qualification.json.gz",
        {"selected_candidate": "R0", "qualified": False, "metrics": metrics},
    )
    exporter.compressed_json(
        output / "expected/prose.json.gz",
        {
            "toy_prose_correct": 2,
            "qualification": {
                "selected_candidate": "R0",
                "qualified": False,
                "qualification_result_sha256": "qualification-fixture-hash",
                "qualification_metrics": metrics,
                "scope": "Selected on old A/B only; unqualified results retained; one shared comparator",
            },
            "schema": "fixture-only",
            "created_at": "fixture",
            "research_status": "fixture",
            "human_review_complete": False,
            "test_fixture": True,
        },
    )
    exporter.compressed_json(
        output / "expected/prose_parsed.json.gz",
        [
            {
                "journal_id": row["journal_id"],
                "valid": True,
                "factors": [0, 0, 0, 0],
                "verdict": 0,
                "reason": None,
            }
            for row in qualification + fresh
        ],
    )
    exporter.finish_manifest(
        output,
        replay,
        code_sha256={
            name: replay.digest(output / "code" / name)
            for name in ("audit_transport.py", "audit_transport_prose.py")
        },
        qualification_sha256="qualification-fixture-hash",
        fixture=True,
        native_references={"/unavailable/native/features.npz": "metadata-only-never-read"},
    )
    return replay, exporter, output


def reseal(replay, bundle, name):
    manifest = replay.read(bundle / "manifest.json")
    manifest["members"][name] = {
        "sha256": replay.digest(bundle / name),
        "bytes": (bundle / name).stat().st_size,
    }
    write(bundle / "manifest.json", manifest)


def test_public_replay_rejects_fixture_before_loading_snapshots(bundle):
    replay, _, output = bundle
    with pytest.raises(ValueError, match="rejects fixture"):
        replay.replay(output)


def test_tiny_fixture_reconstructs_all_scopes_and_retains_unqualified_status(bundle):
    replay, _, output = bundle
    result = replay.replay(output, allow_test_fixture=True)
    assert result["status"] == "pass"
    assert result["qualification"] == {"selected_candidate": "R0", "qualified": False}
    assert set(result["comparisons"]) == {
        "llama",
        "qwen",
        "prose",
        "qualification",
        "raw_parsed_decisions",
    }
    assert result["model_calls"] == result["classifier_fits"] == 0
    assert result["expected_result_numbers_parsed_after_all_reconstructions"] is True


def test_all_reconstruction_precedes_first_saved_answer_read(bundle, monkeypatch):
    replay, _, output = bundle
    reconstructed = []
    original_reconstruct, original_read = replay.reconstruct, replay.read

    def capture(*args):
        result = original_reconstruct(*args)
        reconstructed.append(True)
        return result

    def checked(path):
        if "expected" in Path(path).parts:
            assert reconstructed == [True]
        return original_read(path)

    monkeypatch.setattr(replay, "reconstruct", capture)
    monkeypatch.setattr(replay, "read", checked)
    assert replay.replay(output, allow_test_fixture=True)["status"] == "pass"


def test_relocation_in_isolated_python_needs_no_repository_or_native_paths(bundle, tmp_path):
    _, _, original = bundle
    relocated = tmp_path / "different directory" / "portable"
    shutil.copytree(original, relocated)
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    command = "import runpy,sys,json; module=runpy.run_path(sys.argv[1]); print(json.dumps(module['replay'](sys.argv[2],allow_test_fixture=True)))"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            command,
            str(relocated / "replay_transport.py"),
            str(relocated),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(result.stdout)["status"] == "pass"
    assert not list(relocated.rglob("*.pyc"))


@pytest.mark.parametrize(
    "name", ["code/audit_transport.py", "data/llama/predictions.npz", "expected/prose.json.gz"]
)
def test_member_tampering_is_rejected_before_reconstruction(bundle, name):
    replay, _, output = bundle
    path = output / name
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Changed bundle member"):
        replay.replay(output, allow_test_fixture=True)


def test_resealed_wrong_saved_numeric_answer_is_not_trusted(bundle):
    replay, exporter, output = bundle
    name = "expected/llama.json.gz"
    value = replay.read(output / name)
    value["toy_total_correct"] = 2
    exporter.compressed_json(output / name, value)
    reseal(replay, output, name)
    with pytest.raises(AssertionError, match="Reconstructed values differ"):
        replay.replay(output, allow_test_fixture=True)


def test_unknown_hidden_array_cannot_be_smuggled_into_score_archive(bundle):
    replay, _, output = bundle
    name = "data/llama/predictions.npz"
    with np.load(output / name, allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    arrays["features"] = np.zeros((3, 4096))
    np.savez_compressed(output / name, **arrays)
    reseal(replay, output, name)
    with pytest.raises(ValueError, match="Only declared derived"):
        replay.replay(output, allow_test_fixture=True)


def test_nested_vector_rejected_before_projection_is_exported(bundle):
    replay, exporter, output = bundle
    payload = replay.read(output / "data/llama/rows.json.gz")
    payload["rows"][0]["state"]["private_activation"] = [0] * 4096
    with pytest.raises(ValueError, match="nested formal-state"):
        exporter.projected_rows(payload, replay)


def test_margin_bit_disagreement_is_not_silently_rethresholded(bundle):
    replay, _, output = bundle
    name = "data/qwen/predictions.npz"
    with np.load(output / name, allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    arrays["Mixed512__factor_predictions"][0, 0] = 1
    np.savez_compressed(output / name, **arrays)
    reseal(replay, output, name)
    with pytest.raises(ValueError, match="strict-zero"):
        replay.replay(output, allow_test_fixture=True)


def test_added_files_and_escaping_member_names_are_rejected(bundle):
    replay, _, output = bundle
    (output / "extra.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected"):
        replay.replay(output, allow_test_fixture=True)
    (output / "extra.txt").unlink()
    manifest = replay.read(output / "manifest.json")
    manifest["members"]["../native/features.npz"] = {"bytes": 0, "sha256": "x"}
    write(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Unsafe bundle member"):
        replay.replay(output, allow_test_fixture=True)


def test_receipts_never_overwrite_or_modify_bundle(bundle, tmp_path):
    replay, _, output = bundle
    receipt = tmp_path / "receipt.json"
    replay.replay(output, receipt, allow_test_fixture=True)
    with pytest.raises(ValueError, match="fresh and outside"):
        replay.replay(output, receipt, allow_test_fixture=True)
    with pytest.raises(ValueError, match="fresh and outside"):
        replay.replay(output, output / "receipt.json", allow_test_fixture=True)


def test_export_gate_stops_running_campaign_before_outcome_reads(tmp_path):
    exporter = module("export_transport_replay.py")
    campaign = tmp_path / "running_campaign"
    write(
        campaign / "campaign_state.json",
        {"schema": "transport-campaign-state-v1", "status": "running"},
    )
    output = tmp_path / "export"
    with pytest.raises(ValueError, match="complete_audited"):
        exporter.export(campaign, tmp_path / "latent_audit", tmp_path / "prose_audit", output)
    assert not output.exists()


def test_public_cli_exposes_no_fixture_bypass():
    with pytest.raises(SystemExit):
        module("replay_transport.py").main(["--bundle", "x", "--allow-test-fixture"])


def test_real_auditor_snapshots_replay_full_synthetic_rosters(tmp_path):
    """Integration only: formal labels artificially define every saved margin."""
    from latent_probes import format_adaptation_bank, transport_bank

    replay, exporter = module("replay_transport.py"), module("export_transport_replay.py")
    output = tmp_path / "full_synthetic_bundle"
    (output / "code").mkdir(parents=True)
    for name in ("audit_transport.py", "audit_transport_prose.py"):
        shutil.copyfile(ROOT / "scripts" / name, output / "code" / name)
    shutil.copyfile(ROOT / "scripts/replay_transport.py", output / "replay_transport.py")
    latent = replay.load_code(output / "code/audit_transport.py", "fixture_latent")
    prose = replay.load_code(output / "code/audit_transport_prose.py", "fixture_prose")
    bank = transport_bank.load_bank(ROOT / "data/belief_main/transport_v1/compiled_v1/bank.json")
    full_rows = list(transport_bank.iter_rows(bank))
    rows, bits = [], []
    for original in full_rows:
        row = {field: original[field] for field in replay.ROW_FIELDS - {"output_logits"}}
        gold = row["gold"]
        row["output_logits"] = {
            "argmax_token_id": 5 if gold else 6,
            "argmax_tie_count": 1,
            "yes_logprob": -0.5 if gold else -1.5,
            "no_logprob": -1.5 if gold else -0.5,
            "yes_minus_no": 1.0 if gold else -1.0,
        }
        state = row["state"]
        bits.append(
            [state["asserted"], 0, 0, 0]
            if row["condition"] == "asserted"
            else [
                state["initial"],
                state["update"],
                state["receipt"] if row["condition"] == "one_step" else state["first_receipt"],
                0 if row["condition"] == "one_step" else state["receipt"],
            ]
        )
        rows.append(row)
    bits = np.asarray(bits, dtype=np.int64)
    arrays = {"row_ids": np.array([r["row_id"] for r in rows])}
    for arm in replay.ARMS:
        indices = np.array(
            [
                i
                for i, r in enumerate(rows)
                if arm != "Offset_AB_only" or r["renderer"] in ("A", "B")
            ]
        )
        arrays[arm + "__indices"] = indices
        arrays[arm + "__factor_margins"] = (2 * bits[indices] - 1).astype(np.float64)
        arrays[arm + "__factor_predictions"] = bits[indices]
        arrays[arm + "__verdicts"] = np.array([r["gold"] for r in rows], dtype=np.int64)[indices]
    margins = np.array([r["output_logits"]["yes_minus_no"] for r in rows], dtype=np.float64)
    strict = np.ones(len(rows), dtype=bool)
    saved_latent = {}
    for key in replay.MODELS:
        directory = output / "data" / key
        directory.mkdir(parents=True)
        exporter.compressed_json(
            directory / "rows.json.gz", {"rows": rows, "answer_token_ids": {"YES": 5, "NO": 6}}
        )
        np.savez_compressed(directory / "predictions.npz", **arrays)
        np.savez_compressed(
            directory / "output.npz", output_margins=margins, strict_first_token_correct=strict
        )
        metrics = latent.reconstruct_metrics(
            rows, arrays, margins, strict, key, {"YES": 5, "NO": 6}
        )
        metrics.update(
            schema="belief-renderer-transport-analysis-v1",
            created_at="synthetic",
            model_key=key,
            human_review_complete=False,
            research_status="software_fixture_only",
            test_fixture=True,
        )
        exporter.compressed_json(output / "expected" / (key + ".json.gz"), metrics)
        saved_latent[key] = {
            "rows": rows,
            "row_ids": arrays["row_ids"].tolist(),
            "indices": arrays["Mixed512__indices"],
            "predictions": arrays["Mixed512__verdicts"],
        }
    old_bank = format_adaptation_bank.load(
        ROOT / "data/belief_main/format_adaptation_v1/compiled_v1/bank.json"
    )
    old_rows = [
        row
        for row in format_adaptation_bank.iter_rows(old_bank, "test")
        if int(row["group_id"].rsplit("_", 1)[1]) < 8
        and row["state"].get("mechanism") == "correction"
        and row["state"]["world"] == (int(row["group_id"].rsplit("_", 1)[1]) // 2) % 2
        and row["state"]["name_map"] == int(row["group_id"].rsplit("_", 1)[1]) % 2
    ]

    def raw(row, candidate):
        digits = "".join(str(row["state"][field]) for field in prose.FIELDS)
        identifier = row.get("row_id", row.get("case_id"))
        return {
            **{
                field: row[field]
                for field in ("group_id", "renderer", "condition", "state", "gold")
            },
            "row_id": identifier,
            "candidate": candidate,
            "journal_id": candidate + "__" + identifier,
            "raw_response": digits if candidate == "R0" else "FACTORS:" + digits,
            "finish_reason": "eos",
            "generated_token_count": 5 if candidate == "R0" else 12,
            "max_new_tokens": prose.CAPS[candidate],
        }

    old = [raw(row, candidate) for candidate in prose.CAPS for row in old_rows]
    fresh = [
        raw(row, "R0")
        for row in rows
        if row["renderer"] in ("B", "C") and row["condition"] == "correction_hard"
    ]
    exporter.compressed_json(output / "data/prose/qualification.json.gz", old)
    exporter.compressed_json(output / "data/prose/fresh.json.gz", fresh)
    old_recovered = replay.recovered_raw(old, prose, "old_AB_qualification")
    fresh_recovered = replay.recovered_raw(fresh, prose, "fresh_BC_hard")
    qualification = {
        "selected_candidate": "R0",
        "qualified": True,
        "metrics": {
            candidate: prose.qualification_metrics(
                [r for r in old_recovered if r["candidate"] == candidate]
            )
            for candidate in prose.CAPS
        },
    }
    exporter.compressed_json(output / "expected/qualification.json.gz", qualification)
    metrics = prose.reconstruct(fresh_recovered, saved_latent)
    metrics["qualification"] = {
        "selected_candidate": "R0",
        "qualified": True,
        "qualification_result_sha256": "synthetic_qualification_hash",
        "qualification_metrics": qualification["metrics"],
        "scope": "Selected on old A/B only; unqualified results retained; one shared comparator",
    }
    metrics.update(
        schema="transport-prose-analysis-v1",
        created_at="synthetic",
        research_status="software_fixture_only",
        human_review_complete=False,
        test_fixture=True,
    )
    exporter.compressed_json(output / "expected/prose.json.gz", metrics)
    exporter.compressed_json(
        output / "expected/prose_parsed.json.gz",
        [{"journal_id": r["journal_id"], **r["parsed"]} for r in old_recovered + fresh_recovered],
    )
    exporter.finish_manifest(
        output,
        replay,
        code_sha256={
            name: replay.digest(output / "code" / name)
            for name in ("audit_transport.py", "audit_transport_prose.py")
        },
        qualification_sha256="synthetic_qualification_hash",
        fixture=True,
        native_references={"/unavailable/real_features.npz": "never_open"},
    )
    receipt = replay.replay(output, allow_test_fixture=True)
    assert receipt["status"] == "pass" and receipt["qualification"]["qualified"] is True
    assert receipt["comparisons"]["llama"]["numeric"] > 10000
    assert receipt["comparisons"]["prose"]["numeric"] > 1000
    assert metrics["baseline"]["C"]["aggregate"]["complete_quartets"] == 384
