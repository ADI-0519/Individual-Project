"""Read-only transport campaign progress, separate from scientific results.

Reads only fixed control receipts, recognized stdout progress lines, campaign
stage state and the current capture manifest. Never opens rows, journals,
features, predictions, analysis results or audit receipts. Does not query GPUs,
stop processes, retry work or modify any campaign/control file.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

STAGES = (
    "llama_capture",
    "qwen_capture",
    "prose_capture",
    "llama_analysis",
    "qwen_analysis",
    "latent_audit",
    "prose_analysis",
    "prose_audit",
)
CAPTURES = {
    "llama_capture": ("llama", 14976),
    "qwen_capture": ("qwen", 14976),
    "prose_capture": ("prose", 3072),
}
TERMINAL = {"complete_audited", "failed_preserved"}
LOG_LIMIT = 1024 * 1024


def timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else None
    except ValueError:
        return None


def iso(value):
    return value.isoformat().replace("+00:00", "Z") if value is not None else None


def read_json(path, problems):
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            value = json.load(stream)
        if not isinstance(value, dict):
            raise ValueError("Expected an object")
        return value
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        problems.append({"path": path.as_posix(), "error_type": type(error).__name__})
        return None


def stdout_progress(path, problems):
    """Discard every non-progress line, including final manifest JSON."""
    progress, last_start = {}, None
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            length = stream.tell()
            stream.seek(max(0, length - LOG_LIMIT))
            if length > LOG_LIMIT:
                stream.readline()  # Discard a possibly partial first line.
            lines = stream.read().decode("utf-8", errors="replace").splitlines()
        modified = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    except FileNotFoundError:
        return {"progress": progress, "last_stage_start": None, "modified_at": None}
    except OSError as error:
        problems.append({"path": path.as_posix(), "error_type": type(error).__name__})
        return {"progress": progress, "last_stage_start": None, "modified_at": None}
    patterns = (
        (r"(llama|qwen) transport test: ([0-9]+)/([0-9]+)", None),
        (r"Qwen prose fresh_BC_hard: ([0-9]+)/([0-9]+)", "prose_capture"),
    )
    for line in lines:
        for pattern, fixed_stage in patterns:
            match = re.fullmatch(pattern, line.strip())
            if match:
                stage = fixed_stage or match[1] + "_capture"
                done, total = (
                    (int(match[1]), int(match[2]))
                    if fixed_stage
                    else (int(match[2]), int(match[3]))
                )
                if total == CAPTURES[stage][1] and 0 <= done <= total:
                    progress[stage] = done
        # Coordinator start records are single-line JSON. No other JSON fields
        # or arbitrary log text are retained or exposed by this reporter.
        if line.startswith('{"stage":'):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("stage") in STAGES and event.get("status") == "starting":
                last_start = {"stage": event["stage"], "at": iso(timestamp(event.get("at")))}
    return {"progress": progress, "last_stage_start": last_start, "modified_at": iso(modified)}


def heartbeat(control, current, stale_after, problems):
    path = control / "heartbeat.txt"
    try:
        recorded = timestamp(path.read_text(encoding="utf-8-sig"))
        if recorded is None:
            problems.append({"path": path.as_posix(), "error_type": "InvalidTimestamp"})
    except FileNotFoundError:
        recorded = None
    except OSError as error:
        problems.append({"path": path.as_posix(), "error_type": type(error).__name__})
        recorded = None
    age = (current - recorded).total_seconds() if recorded else None
    state = (
        "missing"
        if age is None
        else "timestamp_in_future"
        if age < -5
        else "stale"
        if age > stale_after
        else "recent"
    )
    return {
        "at": iso(recorded),
        "age_seconds": age,
        "stale_after_seconds": stale_after,
        "stale": age > stale_after if age is not None else None,
        "evidence": state,
        "scope": "Control worker heartbeat only; does not establish row completion or GPU activity",
    }


def capture_summary(stage, completed, current_stage, manifest, logs, current, stale_after, stopped):
    folder, total = CAPTURES[stage]
    result = {
        "completed_rows": total if completed else 0,
        "planned_rows": total,
        "status": "complete" if completed else "not_started",
        "count_source": "coordinator_completed_stage" if completed else "coordinator_not_started",
        "capture_started_at": None,
        "last_completed_row_at": None,
        "last_completed_row_age_seconds": None,
        "row_progress_stale": None,
        "observed_throughput": None,
        "row_capture_eta": None,
        "eta_unavailable_reason": "Stage already complete"
        if completed
        else "Stage has not started",
    }
    if stage != current_stage or completed:
        return result
    result.update(
        status="starting_or_loading",
        count_source="no_current_manifest",
        eta_unavailable_reason="No completed-row timestamp yet; setup/loading is not evidence of a stalled capture",
    )
    if manifest is None:
        if stage in logs["progress"]:
            result.update(
                completed_rows=logs["progress"][stage],
                count_source="stdout_progress_lower_bound",
                eta_unavailable_reason="Stdout row counts have no per-line timestamps",
            )
        return result
    valid_schema = manifest.get("schema") == (
        "transport-prose-run-manifest-v1" if folder == "prose" else "transport-capture-manifest-v1"
    )
    valid_identity = (
        manifest.get("phase") == "fresh_BC_hard"
        if folder == "prose"
        else manifest.get("model_key") == folder
    )
    done = manifest.get("completed_rows")
    if not (
        valid_schema
        and valid_identity
        and type(done) is int
        and 0 <= done <= total
        and manifest.get("planned_rows") == total
    ):
        result.update(
            status="invalid_progress_manifest",
            eta_unavailable_reason="Current manifest schema, identity or row counters are inconsistent",
        )
        return result
    result.update(
        completed_rows=done,
        status=manifest.get("status", "unknown"),
        count_source="current_capture_manifest",
    )
    started, progress = (
        timestamp(manifest.get("started_at")),
        timestamp(manifest.get("last_progress_at")),
    )
    result["capture_started_at"] = iso(started)
    if done and progress:
        age = (current - progress).total_seconds()
        result.update(
            last_completed_row_at=iso(progress),
            last_completed_row_age_seconds=age,
            row_progress_stale=age > stale_after,
        )
    if stopped or manifest.get("status") == "failed_preserved":
        result["eta_unavailable_reason"] = (
            "Capture is stopped or failed; historical pace is not a live forecast"
        )
        return result
    if not done or progress is None or started is None:
        result["eta_unavailable_reason"] = (
            "No completed-row timing window yet; loading/engineering may still be in progress"
        )
        return result
    elapsed = (progress - started).total_seconds()
    if elapsed <= 0:
        result["eta_unavailable_reason"] = "Invalid or zero completed-row timing window"
        return result
    rate = done / elapsed
    result["observed_throughput"] = {
        "rows_per_second": rate,
        "seconds_per_row": elapsed / done,
        "completed_rows_in_window": done,
        "window_started_at": iso(started),
        "window_ended_at": iso(progress),
        "elapsed_seconds": elapsed,
        "basis": "Cumulative completed rows divided by time from capture manifest start through last completed row; includes model loading and engineering, excludes finalization",
    }
    if done == total:
        result["eta_unavailable_reason"] = (
            "All measured rows captured; finalization duration remains unknown"
        )
    elif result["row_progress_stale"]:
        result["eta_unavailable_reason"] = (
            "Completed-row progress is stale; historical throughput is not projected forward"
        )
    elif progress > current + timedelta(seconds=5):
        result["eta_unavailable_reason"] = (
            "Completed-row timestamp is in the future; check clock agreement"
        )
    elif done < 2:
        result["eta_unavailable_reason"] = "Fewer than two completed rows; no rate projection yet"
    else:
        remaining = (total - done) / rate
        result.update(
            row_capture_eta={
                "remaining_seconds_at_observed_rate": remaining,
                "projected_rows_complete_at": iso(current + timedelta(seconds=remaining)),
                "scope": "Current capture rows only, conditional on unchanged cumulative pace; excludes finalization and every later stage",
            },
            eta_unavailable_reason=None,
        )
    return result


def status(campaign, control, *, now=None, stale_after=120):
    """Return operational metadata only; caller supplies native or UNC roots."""
    if (
        not isinstance(stale_after, (int, float))
        or isinstance(stale_after, bool)
        or not math.isfinite(stale_after)
        or stale_after <= 0
    ):
        raise ValueError("stale_after must be positive seconds")
    campaign, control = Path(campaign), Path(control)
    current = now if now is not None else datetime.now(UTC)
    if current.tzinfo is None:
        raise ValueError("now must include a timezone")
    current = current.astimezone(UTC)
    problems = []
    state = read_json(campaign / "campaign_state.json", problems) or {}
    if state and state.get("schema") != "transport-campaign-state-v1":
        problems.append(
            {
                "path": (campaign / "campaign_state.json").as_posix(),
                "error_type": "InvalidCampaignStateSchema",
            }
        )
        state = {}
    started = read_json(control / "started.json", problems) or {}
    finished = read_json(control / "finished.json", problems)
    if finished is not None and (
        type(finished.get("exit_code")) is not int or timestamp(finished.get("finished_at")) is None
    ):
        problems.append(
            {"path": (control / "finished.json").as_posix(), "error_type": "InvalidTerminalReceipt"}
        )
        finished = None
    pulse = heartbeat(control, current, stale_after, problems)
    logs = stdout_progress(control / "stdout.log", problems)
    completed_records = state.get("completed_stages", [])
    stage_records = state.get("stages", [])
    if not isinstance(completed_records, list) or not isinstance(stage_records, list):
        problems.append(
            {
                "path": (campaign / "campaign_state.json").as_posix(),
                "error_type": "InvalidStageInventory",
            }
        )
    completed = (
        {s for s in completed_records if isinstance(s, str) and s in STAGES}
        if isinstance(completed_records, list)
        else set()
    )
    entries = {
        entry["name"]: entry
        for entry in (stage_records if isinstance(stage_records, list) else [])
        if isinstance(entry, dict) and entry.get("name") in STAGES
    }
    current_stage = state.get("current_stage") if state.get("current_stage") in STAGES else None
    stage_source = "campaign_state" if current_stage else None
    if not state and logs["last_stage_start"]:
        current_stage, stage_source = (
            logs["last_stage_start"]["stage"],
            "stdout_stage_start_fallback",
        )
    exit_code = (
        finished.get("exit_code") if finished and type(finished.get("exit_code")) is int else None
    )
    failed_entry = next(
        (
            s
            for s in STAGES
            if type(entries.get(s, {}).get("exit_code")) is int and entries[s]["exit_code"] != 0
        ),
        None,
    )
    campaign_status = state.get("status") if isinstance(state.get("status"), str) else None
    failed = (
        campaign_status == "failed_preserved"
        or failed_entry is not None
        or (exit_code is not None and exit_code != 0)
    )
    terminal = failed or finished is not None or campaign_status in TERMINAL
    manifest = None
    if current_stage in CAPTURES and current_stage not in completed:
        manifest = read_json(campaign / CAPTURES[current_stage][0] / "manifest.json", problems)
        failed = failed or bool(manifest and manifest.get("status") == "failed_preserved")
        terminal = terminal or bool(manifest and manifest.get("status") == "failed_preserved")
    if failed:
        overall = "failed_preserved"
    elif state.get("status") == "complete_audited":
        overall = "complete_audited"
    elif finished is not None:
        overall = "control_finished_without_confirmed_campaign_completion"
    elif current_stage in completed:
        overall = "transitioning"
    elif current_stage:
        overall = "running"
    elif not state and (pulse["evidence"] == "recent" or started):
        overall = "preparing"
    else:
        overall = "unknown"
    captures = {
        stage: capture_summary(
            stage, stage in completed, current_stage, manifest, logs, current, stale_after, terminal
        )
        for stage in CAPTURES
    }
    return {
        "schema": "transport-operational-status-v1",
        "observed_at": iso(current),
        "campaign": campaign.as_posix(),
        "control": control.as_posix(),
        "status": overall,
        "current_stage": current_stage,
        "current_stage_source": stage_source,
        "campaign_created_at": iso(timestamp(state.get("created_at"))),
        "coordinator_stage_started_at": iso(
            timestamp(entries.get(current_stage, {}).get("started_at"))
        ),
        "coordinator_last_stage_transition_at": iso(timestamp(state.get("last_progress_at"))),
        "control_worker": {
            "started_at": iso(timestamp(started.get("started_at"))),
            "pid_recorded_at_start": started.get("pid")
            if type(started.get("pid")) is int
            else None,
            "heartbeat": pulse,
            "finished_at": iso(timestamp(finished.get("finished_at"))) if finished else None,
            "exit_code": exit_code,
            "terminal_receipt_present": finished is not None,
            "liveness_evidence": "terminal_receipt"
            if finished is not None
            else pulse["evidence"] + "_heartbeat",
        },
        "terminal": {
            "finished_or_failed": terminal,
            "failed": failed,
            "failed_stage": failed_entry or (current_stage if failed else None),
            "error_type": state.get("error_type")
            or (manifest.get("error_type") if manifest else None),
        },
        "captures": captures,
        "completed_stages": [s for s in STAGES if s in completed],
        "stage_flags": {
            s: {
                "completed": s in completed,
                "started_at": iso(timestamp(entries.get(s, {}).get("started_at"))),
                "finished_at": iso(timestamp(entries.get(s, {}).get("finished_at"))),
                "exit_code": entries.get(s, {}).get("exit_code")
                if type(entries.get(s, {}).get("exit_code")) is int
                else None,
            }
            for s in STAGES
        },
        "analysis_stage_flags": {s: s in completed for s in STAGES if s not in CAPTURES},
        "last_recognized_stdout_progress": logs["progress"],
        "stdout_modified_at": logs["modified_at"],
        "stdout_timestamp_scope": "Log modification time, not a timestamp for each progress line",
        "overall_eta": None,
        "overall_eta_unavailable_reason": "Later unstarted capture stages and analysis/audit durations have no measured rate; no whole-campaign projection",
        "read_problems": problems,
        "scope": "Operational metadata only; a recent heartbeat is not evidence of row completion or GPU progress",
    }


def duration(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    return f"{seconds / 3600:.2f}h"


def human(report):
    lines = [f"{report['status']}: {report['current_stage'] or 'no active stage'}"]
    for stage, capture in report["captures"].items():
        lines.append(
            f"{stage}: {capture['completed_rows']:,}/{capture['planned_rows']:,} ({capture['status']}; {capture['count_source']})"
        )
    current = report["captures"].get(report["current_stage"])
    if current:
        lines.append("Last completed row: " + (current["last_completed_row_at"] or "none recorded"))
        if current["row_progress_stale"]:
            lines.append(
                "Completed-row progress is stale; heartbeat freshness does not establish measurement progress."
            )
        if current["observed_throughput"]:
            rate = current["observed_throughput"]["rows_per_second"]
            lines.append(
                f"Observed cumulative throughput: {rate:.3f} rows/s, including setup/engineering through last row."
            )
        eta = current["row_capture_eta"]
        lines.append(
            "Current capture rows ETA: "
            + (
                "~"
                + duration(eta["remaining_seconds_at_observed_rate"])
                + " at that pace; excludes finalization/later stages"
                if eta
                else "unavailable — " + current["eta_unavailable_reason"]
            )
        )
    pulse = report["control_worker"]["heartbeat"]
    age = "" if pulse["age_seconds"] is None else f" ({duration(max(0, pulse['age_seconds']))} old)"
    lines.append(f"Worker heartbeat: {pulse['evidence']}{age}; liveness evidence only.")
    if report["control_worker"]["terminal_receipt_present"]:
        lines.append(f"Worker terminal exit: {report['control_worker']['exit_code']}")
    lines.append(
        f"Completed stages: {len(report['completed_stages'])}/{len(STAGES)}; overall ETA unavailable."
    )
    if report["read_problems"]:
        lines.append(
            f"Unavailable or invalid metadata files: {len(report['read_problems'])}; see JSON read_problems."
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--human", action="store_true")
    parser.add_argument(
        "--stale-after",
        type=float,
        default=120,
        help="Heartbeat and completed-row freshness threshold in seconds",
    )
    args = parser.parse_args()
    if not math.isfinite(args.stale_after) or args.stale_after <= 0:
        parser.error("--stale-after must be positive seconds")
    report = status(args.campaign, args.control, stale_after=args.stale_after)
    print(human(report) if args.human else json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
