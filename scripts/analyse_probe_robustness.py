"""Calibrate the fixed neutral cutoff, then analyse original and shifted reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes.probe_robustness_analysis import analyze, calibrate, validate_roster
from latent_probes.provided_fact_contract import canonical_bytes
from latent_probes.storage import file_sha256, read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "report"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--threshold", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--annotation-sha256")
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    args = parser.parse_args(argv)
    plan_path = args.plan or args.run / "plan.json"
    plan = read_json(plan_path)
    calibration_path = args.run / "calibration_scores.json"
    if args.phase == "calibrate" and args.scores is not None:
        calibration_path = args.scores
    calibration_scores = read_json(calibration_path)
    validate_roster(calibration_scores, plan, file_sha256(plan_path))
    if (
        args.annotation_sha256 is not None
        and calibration_scores["annotation_sha256"] != args.annotation_sha256
    ):
        raise ValueError("Annotation hash differs from requested freeze")
    expected_threshold = calibrate(
        calibration_scores, calibration_scores_sha256=file_sha256(calibration_path)
    )
    if args.phase == "calibrate":
        result = expected_threshold
        output = args.output or args.run / "threshold.json"
    else:
        threshold_path = args.threshold or args.run / "threshold.json"
        threshold = read_json(threshold_path)
        if threshold != expected_threshold:
            raise ValueError("Threshold differs from independent calibration recomputation")
        scores_path = args.scores or args.run / "evaluation_scores.json"
        scores = read_json(scores_path)
        validate_roster(scores, plan, file_sha256(plan_path))
        result = analyze(
            scores,
            threshold,
            threshold_sha256=file_sha256(threshold_path),
            bootstrap_repeats=args.bootstrap_repeats,
        )
        result["evaluation_scores_sha256"] = file_sha256(scores_path)
        output = args.output or args.run / "report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(canonical_bytes(result) + b"\n")
    threshold_value = result["threshold"]
    if isinstance(threshold_value, dict):
        threshold_value = threshold_value["threshold"]
    print(json.dumps({"phase": args.phase, "output": str(output), "threshold": threshold_value}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
