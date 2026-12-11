"""Verify the published robustness artifacts and replay their CPU-only report."""

from __future__ import annotations

import json
from pathlib import Path

from latent_probes.probe_robustness_analysis import analyze, calibrate, validate_roster
from latent_probes.storage import file_sha256, read_json

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "docs/results/main/probe-robustness-v1"


def verify():
    manifest = read_json(RELEASE / "release_manifest.json")
    expected = manifest["members"]
    if {path.name for path in RELEASE.iterdir()} != set(expected) | {"release_manifest.json"}:
        raise ValueError("Release membership differs")
    for name, checksum in expected.items():
        if Path(name).name != name or file_sha256(RELEASE / name) != checksum:
            raise ValueError(f"Release artifact changed: {name}")
    plan_path = ROOT / "docs/review/probe_robustness_v1/plan.json"
    plan = read_json(plan_path)
    if file_sha256(plan_path) != manifest["input_plan_sha256"]:
        raise ValueError("Published input plan differs")
    calibration, evaluation = [
        read_json(RELEASE / f"{scope}_scores.json") for scope in ("calibration", "evaluation")
    ]
    for payload in (calibration, evaluation):
        validate_roster(payload, plan, file_sha256(plan_path))
    cutoff = calibrate(
        calibration, calibration_scores_sha256=file_sha256(RELEASE / "calibration_scores.json")
    )
    if cutoff != read_json(RELEASE / "threshold.json"):
        raise ValueError("Published cutoff differs from independent-control recomputation")
    report = analyze(evaluation, cutoff, threshold_sha256=file_sha256(RELEASE / "threshold.json"))
    report["evaluation_scores_sha256"] = file_sha256(RELEASE / "evaluation_scores.json")
    if report != read_json(RELEASE / "report.json"):
        raise ValueError("Published report is not reproducible from its frozen scores")
    audit = read_json(RELEASE / "independent_audit.json")
    if audit["passed"] is not True:
        raise ValueError("Independent numerical audit did not pass")
    return {
        "passed": True,
        "artifacts": len(expected),
        "evaluation_rows": len(evaluation["rows"]),
        "model_calls": 0,
    }


if __name__ == "__main__":
    print(json.dumps(verify()))
