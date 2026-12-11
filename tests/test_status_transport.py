"""Operational progress fixtures; scientific artifact access is forbidden."""

from __future__ import annotations

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "transport_operational_status", ROOT / "scripts/status_transport.py"
)
reporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reporter)
NOW = datetime(2026, 11, 29, 19, 10, tzinfo=UTC)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def running(tmp_path):
    campaign, control = tmp_path / "campaign", tmp_path / "control"
    campaign.mkdir()
    control.mkdir()
    put(
        control / "started.json",
        {"started_at": "2026-11-29T18:55:00Z", "pid": 373, "phase": "fresh_transport"},
    )
    (control / "heartbeat.txt").write_text("2026-11-29T19:09:55Z\n", encoding="utf-8")
    put(
        campaign / "campaign_state.json",
        {
            "schema": "transport-campaign-state-v1",
            "status": "running",
            "created_at": "2026-11-29T18:58:00Z",
            "current_stage": "llama_capture",
            "last_progress_at": "2026-11-29T18:58:00Z",
            "completed_stages": [],
            "stages": [{"name": "llama_capture", "started_at": "2026-11-29T18:58:00Z"}],
        },
    )
    put(
        campaign / "llama/manifest.json",
        {
            "schema": "transport-capture-manifest-v1",
            "status": "running",
            "model_key": "llama",
            "started_at": "2026-11-29T19:00:00Z",
            "last_progress_at": "2026-11-29T19:10:00Z",
            "completed_rows": 600,
            "planned_rows": 14976,
            "protocol_path": "/untrusted/foreign/path/DO_NOT_FOLLOW.json",
        },
    )
    return campaign, control


def test_current_capture_rate_window_and_no_unstarted_or_overall_eta(running):
    report = reporter.status(*running, now=NOW)
    assert report["status"] == "running" and report["current_stage"] == "llama_capture"
    current = report["captures"]["llama_capture"]
    assert current["completed_rows"] == 600 and current["planned_rows"] == 14976
    assert current["observed_throughput"]["rows_per_second"] == 1
    assert current["observed_throughput"]["elapsed_seconds"] == 600
    assert "includes model loading and engineering" in current["observed_throughput"]["basis"]
    assert current["row_capture_eta"]["remaining_seconds_at_observed_rate"] == 14376
    assert report["coordinator_last_stage_transition_at"] == "2026-11-29T18:58:00Z"
    assert current["last_completed_row_at"] == "2026-11-29T19:10:00Z"
    assert report["captures"]["qwen_capture"]["row_capture_eta"] is None
    assert report["captures"]["prose_capture"]["row_capture_eta"] is None
    assert report["overall_eta"] is None


def test_recent_heartbeat_does_not_mask_stale_completed_rows(running):
    campaign, _ = running
    manifest = reporter.read_json(campaign / "llama/manifest.json", [])
    manifest["last_progress_at"] = "2026-11-29T19:02:00Z"
    put(campaign / "llama/manifest.json", manifest)
    report = reporter.status(*running, now=NOW)
    assert report["control_worker"]["heartbeat"]["evidence"] == "recent"
    current = report["captures"]["llama_capture"]
    assert current["row_progress_stale"] is True
    assert current["last_completed_row_age_seconds"] == 480
    assert current["observed_throughput"] is not None
    assert current["row_capture_eta"] is None
    assert "does not establish measurement progress" in reporter.human(report)


def test_zero_rows_during_loading_are_not_reported_stalled(running):
    campaign, _ = running
    manifest = reporter.read_json(campaign / "llama/manifest.json", [])
    manifest.update(completed_rows=0)
    manifest.pop("last_progress_at")
    put(campaign / "llama/manifest.json", manifest)
    report = reporter.status(*running, now=NOW)
    current = report["captures"]["llama_capture"]
    assert current["row_progress_stale"] is None
    assert current["last_completed_row_at"] is None
    assert current["row_capture_eta"] is None
    assert "loading/engineering" in current["eta_unavailable_reason"]


def test_all_rows_is_not_completed_stage_until_finalization(running):
    campaign, _ = running
    manifest = reporter.read_json(campaign / "llama/manifest.json", [])
    manifest["completed_rows"] = 14976
    put(campaign / "llama/manifest.json", manifest)
    report = reporter.status(*running, now=NOW)
    assert report["status"] == "running"
    assert report["stage_flags"]["llama_capture"]["completed"] is False
    assert report["captures"]["llama_capture"]["row_capture_eta"] is None
    assert "finalization" in report["captures"]["llama_capture"]["eta_unavailable_reason"]


def test_preparing_before_campaign_and_stale_worker_are_distinct(tmp_path):
    campaign, control = tmp_path / "not_yet_created", tmp_path / "control"
    control.mkdir()
    put(control / "started.json", {"started_at": "2026-11-29T19:00:00Z", "pid": 23})
    (control / "heartbeat.txt").write_text("2026-11-29T19:09:59Z", encoding="utf-8")
    report = reporter.status(campaign, control, now=NOW)
    assert report["status"] == "preparing"
    assert report["current_stage"] is None
    assert report["control_worker"]["heartbeat"]["stale"] is False
    (control / "heartbeat.txt").write_text("2026-11-29T19:00:00Z", encoding="utf-8")
    report = reporter.status(campaign, control, now=NOW)
    assert report["control_worker"]["heartbeat"]["stale"] is True
    assert report["overall_eta"] is None


def test_terminal_failure_overrides_recent_heartbeat_and_suppresses_eta(running):
    _, control = running
    put(control / "finished.json", {"finished_at": "2026-11-29T19:09:58Z", "exit_code": 7})
    report = reporter.status(*running, now=NOW)
    assert report["status"] == "failed_preserved"
    assert report["terminal"]["failed"] is True
    assert report["control_worker"]["exit_code"] == 7
    assert report["captures"]["llama_capture"]["row_capture_eta"] is None
    assert "Worker terminal exit: 7" in reporter.human(report)


def test_nonzero_stage_exit_is_terminal_without_wrapper_or_failure_status(running):
    campaign, _ = running
    state = reporter.read_json(campaign / "campaign_state.json", [])
    state["stages"][0]["exit_code"] = 2
    put(campaign / "campaign_state.json", state)
    report = reporter.status(*running, now=NOW)
    assert report["status"] == "failed_preserved"
    assert report["terminal"]["finished_or_failed"] is True
    assert report["terminal"]["failed_stage"] == "llama_capture"
    assert report["captures"]["llama_capture"]["row_capture_eta"] is None


def test_completed_capture_transition_and_analysis_stage_flags(running):
    campaign, _ = running
    state = reporter.read_json(campaign / "campaign_state.json", [])
    state["completed_stages"] = ["llama_capture"]
    put(campaign / "campaign_state.json", state)
    report = reporter.status(*running, now=NOW)
    assert report["status"] == "transitioning"
    assert report["captures"]["llama_capture"]["completed_rows"] == 14976
    state.update(current_stage="prose_analysis", completed_stages=list(reporter.STAGES[:6]))
    put(campaign / "campaign_state.json", state)
    report = reporter.status(*running, now=NOW)
    assert report["current_stage"] == "prose_analysis"
    assert report["analysis_stage_flags"] == {
        "llama_analysis": True,
        "qwen_analysis": True,
        "latent_audit": True,
        "prose_analysis": False,
        "prose_audit": False,
    }
    assert [capture["completed_rows"] for capture in report["captures"].values()] == [
        14976,
        14976,
        3072,
    ]


def test_complete_pipeline_has_no_invented_whole_campaign_eta(running):
    campaign, control = running
    state = reporter.read_json(campaign / "campaign_state.json", [])
    state.update(
        status="complete_audited",
        current_stage=None,
        completed_stages=list(reporter.STAGES),
        finished_at="2026-11-29T19:09:59Z",
    )
    put(campaign / "campaign_state.json", state)
    put(control / "finished.json", {"finished_at": "2026-11-29T19:10:00Z", "exit_code": 0})
    report = reporter.status(*running, now=NOW)
    assert report["status"] == "complete_audited"
    assert report["terminal"]["finished_or_failed"] is True
    assert all(report["analysis_stage_flags"].values())
    assert report["overall_eta"] is None
    assert "no active stage" in reporter.human(report)


def test_stdout_whitelist_excludes_qualification_and_arbitrary_json(tmp_path):
    campaign, control = tmp_path / "campaign", tmp_path / "control"
    control.mkdir()
    lines = [
        '{"stage": "qwen_capture", "status": "starting", "at": "2026-11-29T19:00:00Z"}',
        "llama transport test: 14976/14976",
        "qwen transport test: 100/14976",
        "Qwen prose old_AB_qualification: 512/512",
        "Qwen prose fresh_BC_hard: 100/3072",
        '{"qualified": false, "selected_candidate": "SENTINEL_SCIENTIFIC_METADATA"}',
        "qwen transport test: 200/999",
        "qwen transport test: -1/14976",
    ]
    (control / "stdout.log").write_text("\n".join(lines), encoding="utf-8")
    report = reporter.status(campaign, control, now=NOW)
    assert report["current_stage"] == "qwen_capture"
    assert report["current_stage_source"] == "stdout_stage_start_fallback"
    assert report["last_recognized_stdout_progress"] == {
        "llama_capture": 14976,
        "qwen_capture": 100,
        "prose_capture": 100,
    }
    assert report["captures"]["qwen_capture"]["completed_rows"] == 100
    assert report["captures"]["qwen_capture"]["row_capture_eta"] is None
    assert "SENTINEL_SCIENTIFIC_METADATA" not in json.dumps(report)
    assert "qualified" not in json.dumps(report)


def test_only_fixed_operational_files_are_opened(running, monkeypatch):
    campaign, control = running
    allowed = {
        campaign / "campaign_state.json",
        campaign / "llama/manifest.json",
        control / "started.json",
        control / "finished.json",
        control / "heartbeat.txt",
        control / "stdout.log",
    }
    original = Path.open
    opened = []

    def guarded(path, *args, **kwargs):
        assert path in allowed, f"Reporter attempted forbidden file access: {path}"
        assert not args or args[0] in ("r", "rb")
        opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    reporter.status(campaign, control, now=NOW)
    assert set(opened) <= allowed


def test_incomplete_json_and_future_timestamps_are_reported_without_repair(running):
    campaign, control = running
    (control / "finished.json").write_text('{"exit_code":', encoding="utf-8")
    (control / "heartbeat.txt").write_text("2026-11-29T19:12:00Z", encoding="utf-8")
    report = reporter.status(campaign, control, now=NOW)
    assert report["control_worker"]["heartbeat"]["evidence"] == "timestamp_in_future"
    assert report["control_worker"]["terminal_receipt_present"] is False
    assert report["read_problems"][0]["error_type"] == "JSONDecodeError"
    manifest = reporter.read_json(campaign / "llama/manifest.json", [])
    manifest["completed_rows"] = True
    put(campaign / "llama/manifest.json", manifest)
    report = reporter.status(campaign, control, now=NOW)
    assert report["captures"]["llama_capture"]["status"] == "invalid_progress_manifest"


def test_invalid_terminal_receipt_and_stage_inventory_are_not_invented(running):
    campaign, control = running
    put(control / "finished.json", {})
    state = reporter.read_json(campaign / "campaign_state.json", [])
    state.update(stages=None, completed_stages=None)
    put(campaign / "campaign_state.json", state)
    report = reporter.status(*running, now=NOW)
    assert report["control_worker"]["terminal_receipt_present"] is False
    assert report["terminal"]["finished_or_failed"] is False
    assert {problem["error_type"] for problem in report["read_problems"]} == {
        "InvalidTerminalReceipt",
        "InvalidStageInventory",
    }


def test_unc_paths_and_foreign_manifest_paths_stay_lexical():
    path = Path("//server/share/campaign")
    assert path.as_posix().startswith("//server/share/")
    assert (path / "llama" / "manifest.json").as_posix().endswith("/campaign/llama/manifest.json")
    assert reporter.timestamp("2026-11-29T19:10:00") is None
    assert reporter.timestamp("invalid") is None


@pytest.mark.parametrize("threshold", [0, -1, True, float("inf"), float("nan")])
def test_invalid_freshness_threshold_rejected(tmp_path, threshold):
    with pytest.raises(ValueError, match="positive"):
        reporter.status(tmp_path, tmp_path, now=NOW, stale_after=threshold)
