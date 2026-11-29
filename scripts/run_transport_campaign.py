"""Prepare, authorize and finish the finite fresh-context transport study.

No stage changes fitting, prompts, endpoints or case counts. Failures preserve
their directory and halt the sequence. Old A/B qualification is a separate run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from latent_probes.storage import atomic_json, file_sha256, read_json, utc_now
from latent_probes.transport_capture import POLICY_FILES as CAPTURE_SOURCES
from latent_probes.transport_capture import (
    check_repo,
    native,
    prepare,
    verify_authorization,
)
from latent_probes.transport_prose import POLICY_FILES as PROSE_SOURCES
from latent_probes.transport_prose import prepare_fresh, verify_preparation

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/belief_main/transport_v1/compiled_v1/bank.json"
PROTOCOL = ROOT / "docs/TRANSPORT_EXECUTION_PROTOCOL_V1.md"
CORE_FILES = (
    "src/latent_probes/transport_bank.py",
    "src/latent_probes/transport_analysis.py",
    "src/latent_probes/transport_prose_analysis.py",
    "src/latent_probes/format_adaptation_analysis.py",
    "scripts/run_transport_campaign.py",
    "scripts/build_transport_bank.py",
    "scripts/review_transport_bank.py",
    "scripts/analyse_transport.py",
    "scripts/analyse_transport_prose.py",
    "scripts/audit_transport.py",
    "scripts/audit_transport_prose.py",
    "tests/test_transport_bank.py",
    "tests/test_transport_analysis.py",
    "tests/test_transport_capture.py",
    "tests/test_transport_prose.py",
    "tests/test_transport_prose_analysis.py",
    "tests/test_audit_transport.py",
    "tests/test_audit_transport_prose.py",
    "tests/test_transport_campaign.py",
    "docs/TRANSPORT_EXECUTION_PROTOCOL_V1.md",
    "docs/TRANSPORT_RESEARCH_RATIONALE_2026-11-29.md",
    "docs/validation/2026-11-29-transport-input-review-v1.json",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def common_sources():
    data_files = [
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "data/belief_main/transport_v1").rglob("*.json")
    ]
    files = sorted(set((*CAPTURE_SOURCES, *PROSE_SOURCES, *CORE_FILES, *data_files)))
    require(
        all((ROOT / p).is_file() for p in files),
        "Missing a scientific source/input before preparation",
    )
    return files


def prepare_all(prepared, frozen_root, qualification_result):
    prepared, frozen_root, qualification_result = (
        Path(p).resolve() for p in (prepared, frozen_root, qualification_result)
    )
    native(prepared)
    require(not prepared.exists(), "Preparation root exists; preserve it")
    selected = read_json(qualification_result)
    require(
        selected.get("schema") == "transport-prose-qualification-result-v1"
        and selected.get("status") == "complete"
        and selected.get("test_fixture") is False,
        "Require completed real old-format qualification",
    )
    sources = common_sources()
    prepared.mkdir(parents=True, exist_ok=False)
    plans = {}
    for model in ("llama", "qwen"):
        plans[model] = prepare(
            BANK,
            model,
            frozen_root / model / "protocol.json",
            frozen_root / (model + "_fit"),
            prepared / model,
            protocol_path=PROTOCOL,
            source_paths=sources,
        )
    plans["prose"] = prepare_fresh(
        BANK,
        qualification_result,
        frozen_root / "qwen/protocol.json",
        prepared / "prose",
        protocol_path=PROTOCOL,
        source_paths=sources,
    )
    require(
        plans["llama"]["source_sha256"]
        == plans["qwen"]["source_sha256"]
        == plans["prose"]["source_sha256"],
        "All three scientific plans need identical source closure",
    )
    require(
        all(plan["bank_sha256"] == file_sha256(BANK) for plan in plans.values()),
        "All three scientific plans need the same frozen bank",
    )
    result = {
        "schema": "transport-campaign-preparation-v1",
        "status": "prepared_no_cohort_calls",
        "created_at": utc_now(),
        "bank_sha256": file_sha256(BANK),
        "source_sha256": plans["llama"]["source_sha256"],
        "prepared_protocol_sha256": {
            key: file_sha256(prepared / key / "protocol.json") for key in plans
        },
        "qualification_result": str(qualification_result),
        "qualification_result_sha256": file_sha256(qualification_result),
        "qualified_prose": selected["qualified"],
        "selected_prose_candidate": selected["selected_candidate"],
        "inventory": {"llama": 14976, "qwen": 14976, "prose": 3072},
        "human_review_complete": False,
    }
    atomic_json(prepared / "campaign_preparation.json", result)
    return result


def verify_qualification_audit(qualification_audit, qualification):
    """Check the independent receipt and every raw input before cohort calls."""
    audit = read_json(qualification_audit)
    require(
        audit.get("schema") == "transport-prose-qualification-independent-audit-v1"
        and audit.get("phase") == "old_AB_qualification"
        and audit.get("status") == "pass"
        and audit.get("test_fixture") is False
        and audit.get("production_functions_imported") is False
        and type(audit.get("model_calls")) is int
        and audit["model_calls"] == 0
        and type(audit.get("classifier_fits")) is int
        and audit["classifier_fits"] == 0
        and type(audit.get("raw_records_reparsed")) is int
        and audit["raw_records_reparsed"] == 512,
        "Require a real independent raw qualification audit with the exact contract",
    )
    require(
        audit.get("auditor_sha256") == file_sha256(ROOT / "scripts/audit_transport_prose.py"),
        "Qualification auditor changed",
    )
    expected = file_sha256(qualification)
    inputs = audit.get("input_sha256", {})
    require(
        audit.get("qualification_result_sha256") == expected
        and inputs.get(str(qualification.resolve())) == expected,
        "Qualification audit does not bind the exact selected result",
    )
    require(
        all(Path(path).is_absolute() and file_sha256(path) == sha for path, sha in inputs.items()),
        "Qualification audit raw inputs changed",
    )
    return audit


def authorize(prepared, authorization_path, qualification_audit):
    prepared, authorization_path, qualification_audit = (
        Path(p).resolve() for p in (prepared, authorization_path, qualification_audit)
    )
    require(not authorization_path.exists(), "Preserve existing authorization")
    preparation = read_json(prepared / "campaign_preparation.json")
    require(preparation.get("status") == "prepared_no_cohort_calls", "Wrong campaign preparation")
    check_repo(preparation["source_sha256"])
    for key, expected in preparation["prepared_protocol_sha256"].items():
        require(
            file_sha256(prepared / key / "protocol.json") == expected, "Changed prepared protocol"
        )
    qualification = Path(preparation["qualification_result"])
    require(
        file_sha256(qualification) == preparation["qualification_result_sha256"],
        "Changed finite policy selection",
    )
    verify_qualification_audit(qualification_audit, qualification)
    verify_preparation(prepared / "prose")
    reviews = {
        name: file_sha256(ROOT / name)
        for name in (
            "data/belief_main/transport_v1/semantic_review_receipt_v2.json",
            "docs/validation/2026-11-29-transport-input-review-v1.json",
        )
    }
    auth = {
        "schema": "transport-execution-authorization-v1",
        "created_at": utc_now(),
        "bank_sha256": preparation["bank_sha256"],
        "source_sha256": preparation["source_sha256"],
        "models": {
            key: {"prepared_protocol_sha256": preparation["prepared_protocol_sha256"][key]}
            for key in ("llama", "qwen")
        },
        "prose": {
            "prepared_protocol_sha256": preparation["prepared_protocol_sha256"]["prose"],
            "qualification_result_sha256": preparation["qualification_result_sha256"],
            "qualification_audit_path": str(qualification_audit),
            "qualification_audit_sha256": file_sha256(qualification_audit),
        },
        "review_receipt_sha256": reviews,
        "human_review_complete": False,
        "research_status": "prospectively_fixed_agent_audited_exploratory",
        "primary": "llama/C/correction_hard/Mixed512_minus_A512",
        "model_call_policy": "no_cohort_call_before_authorization; preserve_unknown_attempts",
        "fixed_inventory_per_model": 14976,
        "new_cohort_calls_before_authorization": 0,
        "old_AB_qualification_calls": 512,
        "excluded_alignment_calls_planned": 2,
    }
    atomic_json(authorization_path, auth)
    for model in ("llama", "qwen"):
        verify_authorization(prepared / model, authorization_path)
    return auth


def run_stage(state, root, name, command):
    require(name not in state["completed_stages"], "Cannot repeat a scientific stage")
    state.update(current_stage=name, last_progress_at=utc_now())
    state["stages"].append({"name": name, "started_at": utc_now(), "command": command})
    atomic_json(root / "campaign_state.json", state)
    print(json.dumps({"stage": name, "status": "starting", "at": utc_now()}), flush=True)
    result = subprocess.run(command, cwd=ROOT, check=False)
    state["stages"][-1].update(finished_at=utc_now(), exit_code=result.returncode)
    require(result.returncode == 0, "Stage failed and is preserved: " + name)
    state["completed_stages"].append(name)
    atomic_json(root / "campaign_state.json", state)


def execute(prepared, frozen_root, campaign, authorization_path):
    prepared, frozen_root, campaign, authorization_path = (
        Path(p).resolve() for p in (prepared, frozen_root, campaign, authorization_path)
    )
    native(campaign)
    require(not campaign.exists(), "Campaign exists; do not resume or overwrite attempts")
    for model in ("llama", "qwen"):
        protocol, _ = verify_authorization(prepared / model, authorization_path)
        require(
            Path(protocol["frozen_fit"]).resolve() == frozen_root / (model + "_fit"),
            "Wrong frozen instrument root before cohort capture",
        )
    auth = read_json(authorization_path)
    extra = auth["prose"]
    require(
        file_sha256(extra["qualification_audit_path"]) == extra["qualification_audit_sha256"],
        "Qualification audit changed",
    )
    prose = verify_preparation(prepared / "prose")
    require(
        file_sha256(prepared / "prose/protocol.json") == extra["prepared_protocol_sha256"]
        and prose["bank_sha256"] == auth["bank_sha256"]
        and prose["source_sha256"] == auth["source_sha256"]
        and prose["qualification_result_sha256"] == extra["qualification_result_sha256"],
        "Changed prose preparation or qualification before cohort capture",
    )
    qualification = Path(read_json(prepared / "campaign_preparation.json")["qualification_result"])
    require(
        file_sha256(qualification) == extra["qualification_result_sha256"],
        "Changed qualification result before cohort capture",
    )
    verify_qualification_audit(Path(extra["qualification_audit_path"]), qualification)
    campaign.mkdir(parents=True, exist_ok=False)
    state = {
        "schema": "transport-campaign-state-v1",
        "status": "running",
        "created_at": utc_now(),
        "authorization_path": str(authorization_path),
        "authorization_sha256": file_sha256(authorization_path),
        "stages": [],
        "completed_stages": [],
        "human_review_complete": False,
    }
    latent_audit = campaign.with_name(campaign.name + "_audit")
    prose_audit = campaign.with_name(campaign.name + "_prose_audit")
    python = sys.executable
    stages = []
    for model in ("llama", "qwen"):
        stages.append(
            (
                model + "_capture",
                [
                    python,
                    "scripts/run_transport_capture.py",
                    "capture",
                    "--prepared",
                    str(prepared / model),
                    "--output",
                    str(campaign / model),
                    "--authorization",
                    str(authorization_path),
                ],
            )
        )
    stages.append(
        (
            "prose_capture",
            [
                python,
                "scripts/run_transport_prose.py",
                "execute-fresh",
                "--prepared",
                str(prepared / "prose"),
                "--output",
                str(campaign / "prose"),
                "--authorization",
                str(authorization_path),
                "--latent-prepared",
                str(prepared / "qwen"),
            ],
        )
    )
    for model in ("llama", "qwen"):
        stages.append(
            (
                model + "_analysis",
                [
                    python,
                    "scripts/analyse_transport.py",
                    "--capture",
                    str(campaign / model),
                    "--frozen-fit",
                    str(frozen_root / (model + "_fit")),
                    "--output",
                    str(campaign / (model + "_analysis")),
                ],
            )
        )
    stages.append(
        (
            "latent_audit",
            [
                python,
                "scripts/audit_transport.py",
                "--campaign",
                str(campaign),
                "--frozen-root",
                str(frozen_root),
                "--output",
                str(latent_audit),
            ],
        )
    )
    stages.append(
        (
            "prose_analysis",
            [
                python,
                "scripts/analyse_transport_prose.py",
                "--prose-run",
                str(campaign / "prose"),
                "--latent-root",
                str(campaign),
                "--latent-audit",
                str(latent_audit),
                "--output",
                str(campaign / "prose_analysis"),
            ],
        )
    )
    stages.append(
        (
            "prose_audit",
            [
                python,
                "scripts/audit_transport_prose.py",
                "--prose-run",
                str(campaign / "prose"),
                "--qualification",
                str(
                    Path(
                        read_json(prepared / "campaign_preparation.json")["qualification_result"]
                    ).parent
                ),
                "--latent-root",
                str(campaign),
                "--latent-audit",
                str(latent_audit),
                "--analysis",
                str(campaign / "prose_analysis"),
                "--output",
                str(prose_audit),
            ],
        )
    )
    try:
        for name, command in stages:
            run_stage(state, campaign, name, command)
        state.update(
            status="complete_audited",
            finished_at=utc_now(),
            current_stage=None,
            latent_audit=str(latent_audit),
            prose_audit=str(prose_audit),
        )
        atomic_json(campaign / "campaign_state.json", state)
        return state
    except BaseException as error:
        state.update(
            status="failed_preserved",
            failed_at=utc_now(),
            error_type=type(error).__name__,
            error=str(error),
        )
        atomic_json(campaign / "campaign_state.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    preparation = sub.add_parser("prepare")
    preparation.add_argument("--prepared", required=True, type=Path)
    preparation.add_argument("--frozen-root", required=True, type=Path)
    preparation.add_argument("--qualification-result", required=True, type=Path)
    auth = sub.add_parser("authorize")
    auth.add_argument("--prepared", required=True, type=Path)
    auth.add_argument("--authorization", required=True, type=Path)
    auth.add_argument("--qualification-audit", required=True, type=Path)
    run = sub.add_parser("run")
    run.add_argument("--prepared", required=True, type=Path)
    run.add_argument("--frozen-root", required=True, type=Path)
    run.add_argument("--campaign", required=True, type=Path)
    run.add_argument("--authorization", required=True, type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        result = prepare_all(args.prepared, args.frozen_root, args.qualification_result)
    elif args.stage == "authorize":
        result = authorize(args.prepared, args.authorization, args.qualification_audit)
    else:
        result = execute(args.prepared, args.frozen_root, args.campaign, args.authorization)
    print(json.dumps({"stage": args.stage, "result_keys": list(result)}, indent=2))


if __name__ == "__main__":
    main()
