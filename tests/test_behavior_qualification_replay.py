"""Portable behavior replay fixtures; no native run outcomes or model calls."""

from __future__ import annotations

import builtins
import copy
import gzip
import json
import shutil
from itertools import product
from pathlib import Path

import pytest

from latent_probes import behavior_qualification as policy
from scripts import export_behavior_qualification_replay as exporter
from scripts import replay_behavior_qualification as replay

ROOT = Path(__file__).resolve().parents[1]


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def raw_rows(model):
    rows = []
    for candidate, group_index, fmt, bits in product(
        ("T0", "T1"), range(8), ("A", "B"), product((0, 1), repeat=4)
    ):
        initial, first, read_first, read_second = bits
        group = f"adapt_test_{group_index:02d}"
        gold = 1 - first if read_second else first if read_first else initial
        row_id = f"{group}_{fmt}_" + "".join(map(str, bits))
        text = "Evidence considered.\nANSWER:" + ("YES" if gold else "NO")
        capped = candidate == "T0" and len(rows) % 23 == 0
        reason = "length" if capped else "eos"
        generated = [5] * 512 if capped else [5, 9]
        latent = {
            "factor_margins": [float(2 * v - 1) for v in bits],
            "factor_predictions": list(bits),
            "verdict": gold,
        }
        rows.append(
            {
                "model_key": model,
                "candidate": candidate,
                "renderer": fmt,
                "row_id": row_id,
                "attempt_id": candidate + "__" + row_id,
                "group_id": group,
                "condition": "correction_easy" if initial == first else "correction_hard",
                "state": {
                    "group_id": group,
                    "mechanism": "correction",
                    "initial": initial,
                    "update": first,
                    "first_receipt": read_first,
                    "receipt": read_second,
                    "world": (group_index // 2) % 2,
                    "name_map": group_index % 2,
                },
                "gold": gold,
                "raw_response": text,
                "generation": {
                    "text": text,
                    "finish_reason": reason,
                    "generated_token_ids": generated,
                    "prompt_token_ids": [1, 2, 3],
                    "elapsed_seconds": 0.2 + len(rows) % 7 * 0.03,
                },
                "capture_elapsed_seconds": 0.005 + len(rows) % 3 * 0.001,
                "eos_token_ids": [9],
                "prompt_token_ids": [1, 2, 3],
                "prompt_token_ids_sha256": replay.canonical([1, 2, 3]),
                "parsed": policy.parse_answer(text, reason),
                "latent": {arm: copy.deepcopy(latent) for arm in replay.ARMS},
            }
        )
    return rows


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    base = tmp_path_factory.mktemp("synthetic_behavior_portable_native")
    campaign, report, prepared = base / "campaign", base / "report", base / "prepared"
    campaign.mkdir()
    report.mkdir()
    source_hashes = {
        relative: replay.digest(ROOT / relative) for relative in replay.CODE_PATHS.values()
    }
    rows = {model: raw_rows(model) for model in replay.MODELS}
    protocols = {}
    for model in replay.MODELS:
        path = prepared / model / "protocol.json"
        put(
            path,
            {
                "model_key": model,
                "development_only": True,
                "test_fixture": True,
                "source_sha256": source_hashes,
            },
        )
        protocols[model] = path
        for relative, sha in source_hashes.items():
            snapshot = path.parent / "source_snapshots" / (sha + "_" + Path(relative).name + ".txt")
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes((ROOT / relative).read_bytes())
    seal = base / "execution_seal.json"
    put(
        seal,
        {
            "schema": "behavior-qualification-execution-seal-v2",
            "development_only": True,
            "human_review_complete": False,
            "source_sha256": source_hashes,
            "models": {
                model: {"protocol_path": str(path), "protocol_sha256": replay.digest(path)}
                for model, path in protocols.items()
            },
        },
    )
    audits = []
    for model in replay.MODELS:
        path = campaign / model / "manifest.json"
        # These provenance-only paths are deliberately nonexistent. A portable
        # replay must never attempt to resolve them after relocation.
        run = {
            "schema": "behavior-qualification-run-manifest-v2",
            "status": "complete",
            "model_key": model,
            "development_only": True,
            "test_fixture": True,
            "completed_rows": 512,
            "planned_rows": 512,
            "cohort_prefills": 512,
            "cohort_generations": 512,
            "classifier_fits": 0,
            "excluded_engineering_prefills": 1,
            "protocol_path": str(protocols[model]),
            "protocol_sha256": replay.digest(protocols[model]),
            "seal_path": str(seal),
            "seal_sha256": replay.digest(seal),
            "source_sha256": source_hashes,
            "rows_sha256": "a" * 64,
            "features_sha256": "b" * 64,
            "native_journal_path": "/missing/native/never/follow/journal",
        }
        put(path, run)
        audits.append(
            {
                "model_key": model,
                "raw_generations_checked": 512,
                "margin_values_checked": 8192,
                "maximum_margin_difference": 0.0,
                "rows_sha256": run["rows_sha256"],
                "manifest_sha256": replay.digest(path),
            }
        )
        data = {"development_only": True, "model_key": model, "rows": rows[model]}
        (report / (model + "_raw_rows.json.gz")).write_bytes(
            gzip.compress(json.dumps(data).encode(), mtime=0)
        )
    put(report / "summary.json", policy.summarize(rows["llama"] + rows["qwen"]))
    put(
        report / "audit_receipt.json",
        {
            "schema": "behavior-qualification-independent-core-audit-v2",
            "status": "pass",
            "development_only": True,
            "human_review_complete": False,
            "models": audits,
            "core_metric_fields_compared": 496,
            "outputs_sha256": {
                name: replay.digest(report / name)
                for name in ("summary.json", "llama_raw_rows.json.gz", "qwen_raw_rows.json.gz")
            },
        },
    )
    (campaign / "source_commit.txt").write_text("1" * 40 + "\n", encoding="utf-8")
    return {
        "base": base,
        "campaign": campaign,
        "report": report,
        "seal": seal,
        "prepared": prepared,
    }


@pytest.fixture(scope="module")
def bundle(native):
    path = native["base"] / "exported_bundle"
    manifest = exporter.export(
        native["report"], native["campaign"], native["seal"], path, allow_test_fixture=True
    )
    assert set(manifest["members"]) == replay.MEMBERS
    return path


@pytest.fixture
def relocated(bundle, tmp_path):
    destination = tmp_path / "relocated" / "arbitrary_name"
    shutil.copytree(bundle, destination)
    return destination


def update_manifest(bundle, paths):
    manifest_path = bundle / "manifest.json"
    manifest = replay.read_json(manifest_path)
    for relative in paths:
        path = bundle / relative
        manifest["members"][relative] = {
            "bytes": path.stat().st_size,
            "sha256": replay.digest(path),
        }
    put(manifest_path, manifest)


def rewrite_expected(bundle, mutate):
    path = bundle / "expected/summary.json"
    value = replay.read_json(path)
    mutate(value)
    put(path, value)
    audit_path = bundle / "evidence/native_audit_receipt.json"
    audit = replay.read_json(audit_path)
    audit["outputs_sha256"]["summary.json"] = replay.digest(path)
    put(audit_path, audit)
    update_manifest(bundle, ["expected/summary.json", "evidence/native_audit_receipt.json"])


def rewrite_rows(bundle, mutate):
    path = bundle / "data/llama_raw_rows.json.gz"
    payload = replay.read_json(path)
    mutate(payload["rows"][0])
    path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
    audit_path = bundle / "evidence/native_audit_receipt.json"
    audit = replay.read_json(audit_path)
    audit["outputs_sha256"]["llama_raw_rows.json.gz"] = replay.digest(path)
    put(audit_path, audit)
    update_manifest(bundle, ["data/llama_raw_rows.json.gz", "evidence/native_audit_receipt.json"])


def test_full_relocated_replay_is_stdlib_only_and_reads_expected_summary_last(
    relocated, tmp_path, monkeypatch
):
    loaded, independent_checked = [], []
    original_load = replay.load_rows
    original_helpers = replay.load_independent_helpers
    original_read = replay.read_json
    original_import = builtins.__import__

    def tracked_rows(bundle, model, helpers):
        result = original_load(bundle, model, helpers)
        loaded.append(model)
        return result

    def tracked_helpers(path):
        result = original_helpers(path)
        check = result["verify_metrics"]

        def checked(rows, summary):
            count = check(rows, summary)
            independent_checked.append(count)
            return count

        result["verify_metrics"] = checked
        return result

    def tracked_read(path):
        assert Path(path).resolve().is_relative_to(relocated.resolve())
        if Path(path).name == "summary.json":
            assert loaded == ["llama", "qwen"] and independent_checked == [496]
        return original_read(path)

    def no_native_import(name, *args, **kwargs):
        assert not name.startswith("latent_probes") and name not in {
            "numpy",
            "threadpoolctl",
            "torch",
            "transformers",
        }
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(replay, "load_rows", tracked_rows)
    monkeypatch.setattr(replay, "load_independent_helpers", tracked_helpers)
    monkeypatch.setattr(replay, "read_json", tracked_read)
    monkeypatch.setattr(builtins, "__import__", no_native_import)
    other_cwd = tmp_path / "unrelated_working_directory"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    output = tmp_path / "portable_receipt.json"
    receipt = replay.replay(relocated, output, allow_test_fixture=True)
    assert receipt["status"] == "pass" and receipt["rows_reparsed"] == 1024
    assert receipt["independent_core_metric_fields_compared"] == 496
    assert receipt["saved_factor_margin_sign_decisions_checked"] == 16384
    assert receipt["saved_factor_verdicts_checked"] == 4096
    assert receipt["expected_summary_parsed_after_all_reconstructions"] is True
    assert receipt["summary_comparisons"]["numeric"] > 500
    assert receipt["summary_comparisons"]["maximum_absolute_difference"] == 0
    assert receipt["selected_candidate"] == "T1"
    assert receipt["fresh_main_permitted"] is receipt["fresh_main_results_available"] is False
    assert (
        not receipt["native_feature_map_reconstructed"]
        and not receipt["native_journals_reverified"]
    )
    assert receipt["new_model_calls"] == receipt["classifier_fits"] == 0
    assert not list(relocated.rglob("__pycache__"))
    assert json.loads(output.read_text())["status"] == "pass"


def test_export_preserves_exact_report_and_helper_bytes(native, bundle):
    assert (bundle / "expected/summary.json").read_bytes() == (
        native["report"] / "summary.json"
    ).read_bytes()
    for model in replay.MODELS:
        assert (bundle / "data" / (model + "_raw_rows.json.gz")).read_bytes() == (
            native["report"] / (model + "_raw_rows.json.gz")
        ).read_bytes()
    for filename, relative in replay.CODE_PATHS.items():
        assert (bundle / "code" / filename).read_bytes() == (ROOT / relative).read_bytes()
    assert len(list(bundle.rglob("*npz"))) == 0


@pytest.mark.parametrize(
    "mutation", ["metric", "global_gate", "winner", "fresh_permission", "timing", "extra_field"]
)
def test_forged_expected_summary_is_detected_even_after_all_container_hashes_are_updated(
    relocated, tmp_path, mutation
):
    def change(summary):
        if mutation == "metric":
            summary["models"]["llama"]["T1"]["formats"]["A"]["conditions"]["correction_hard"][
                "correct"
            ] -= 1
        elif mutation == "global_gate":
            summary["candidates"]["T0"]["development_qualified"] = True
        elif mutation == "winner":
            summary["selected_candidate"] = "T0"
        elif mutation == "fresh_permission":
            summary["fresh_main_permitted"] = True
        elif mutation == "timing":
            summary["models"]["llama"]["T1"]["costs"]["generation_elapsed_seconds"]["total"] += 2e-8
        else:
            summary["new_unchecked_field"] = 1

    rewrite_expected(relocated, change)
    output = tmp_path / "failed_summary_receipt.json"
    with pytest.raises(ValueError, match="Summary"):
        replay.replay(relocated, output, allow_test_fixture=True)
    assert json.loads(output.read_text())["status"] == "failed_preserved"


def test_timing_tolerance_is_absolute_one_nanosecond_without_relaxing_integer_counts(
    relocated, tmp_path
):
    rewrite_expected(
        relocated,
        lambda s: s["models"]["llama"]["T1"]["costs"]["generation_elapsed_seconds"].__setitem__(
            "total",
            s["models"]["llama"]["T1"]["costs"]["generation_elapsed_seconds"]["total"] + 5e-10,
        ),
    )
    receipt = replay.replay(relocated, tmp_path / "tolerant.json", allow_test_fixture=True)
    assert 0 < receipt["summary_comparisons"]["maximum_absolute_difference"] <= 1e-9


@pytest.mark.parametrize(
    "mutation,error",
    [
        ("margin", "strict-zero bits"),
        ("fold", "factor fold"),
        ("parse", "answer reparse"),
        ("eos", "finish reason"),
        ("cap", "budget/EOS"),
        ("prefix", "prefix"),
    ],
)
def test_raw_decisions_and_stored_score_errors_fail_before_expected_results(
    relocated, tmp_path, monkeypatch, mutation, error
):
    def change(row):
        if mutation == "margin":
            row["latent"]["Mixed512"]["factor_margins"][0] *= -1
        elif mutation == "fold":
            row["latent"]["Mixed512"]["verdict"] ^= 1
        elif mutation == "parse":
            row["parsed"] = {"valid": True, "verdict": row["gold"], "invalid_reason": None}
        elif mutation == "eos":
            row["generation"]["finish_reason"] = "eos"
        elif mutation == "cap":
            row["generation"]["generated_token_ids"].append(5)
        else:
            row["generation"]["prompt_token_ids"] = [99]

    rewrite_rows(relocated, change)
    original_read = replay.read_json

    def guarded(path):
        assert Path(path).name != "summary.json", (
            "Expected summary opened before failed raw reconstruction"
        )
        return original_read(path)

    monkeypatch.setattr(replay, "read_json", guarded)
    with pytest.raises(ValueError, match=error):
        replay.replay(relocated, tmp_path / "failed_raw.json", allow_test_fixture=True)


def test_missing_or_extra_bundle_members_are_rejected(relocated, tmp_path):
    (relocated / "unexpected.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected or missing"):
        replay.replay(relocated, tmp_path / "extra.json", allow_test_fixture=True)


@pytest.mark.parametrize(
    "name", ["../outside", "/absolute", "C:/absolute", "x\\y", "x/../y", "./README.md", "x//y"]
)
def test_bundle_path_guards_do_not_follow_native_or_outside_paths(tmp_path, name):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    with pytest.raises(ValueError, match="Unsafe|escapes"):
        replay.member(bundle.resolve(), name)


def test_manifest_member_path_injection_is_rejected(relocated, tmp_path):
    path = relocated / "manifest.json"
    manifest = replay.read_json(path)
    manifest["members"]["../outside.json"] = manifest["members"].pop("README.md")
    put(path, manifest)
    with pytest.raises(ValueError, match="member inventory"):
        replay.replay(relocated, tmp_path / "outside_guard.json", allow_test_fixture=True)


def test_fixture_public_targets_and_existing_receipts_are_rejected(bundle, tmp_path):
    output = tmp_path / "public_fixture_rejected.json"
    with pytest.raises(ValueError, match="Public replay rejects fixture"):
        replay.replay(bundle, output)
    assert json.loads(output.read_text())["status"] == "failed_preserved"
    preserved = tmp_path / "preserved.json"
    preserved.write_text("keep exact bytes", encoding="utf-8")
    with pytest.raises(ValueError, match="fresh replay receipt"):
        replay.replay(bundle, preserved, allow_test_fixture=True)
    assert preserved.read_text() == "keep exact bytes"
    with pytest.raises(ValueError, match="outside the immutable bundle"):
        replay.replay(bundle, bundle / "new_receipt.json", allow_test_fixture=True)


def test_export_waits_for_both_models_before_opening_report_outcomes(native, tmp_path, monkeypatch):
    campaign = tmp_path / "incomplete_campaign"
    shutil.copytree(native["campaign"], campaign)
    path = campaign / "qwen/manifest.json"
    changed = exporter.read_json(path)
    changed["status"] = "running"
    put(path, changed)
    original = exporter.read_json

    def guarded(path):
        assert not Path(path).resolve().is_relative_to(native["report"].resolve())
        return original(path)

    monkeypatch.setattr(exporter, "read_json", guarded)
    output = tmp_path / "never_started_export"
    with pytest.raises(ValueError, match="Both complete real"):
        exporter.export(native["report"], campaign, native["seal"], output, allow_test_fixture=True)
    assert not output.exists()


def test_export_rejects_fixture_without_cli_escape_and_preserves_existing_target(native, bundle):
    with pytest.raises(ValueError, match="Both complete real"):
        exporter.export(
            native["report"], native["campaign"], native["seal"], native["base"] / "public_export"
        )
    before = replay.digest(bundle / "manifest.json")
    with pytest.raises(ValueError, match="fresh export"):
        exporter.export(
            native["report"], native["campaign"], native["seal"], bundle, allow_test_fixture=True
        )
    assert replay.digest(bundle / "manifest.json") == before
