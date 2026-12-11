"""Replay frozen development metrics with explicit unavailable denominators."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from latent_probes.behavioral_specificity_analysis import analyze, calibration_threshold
from latent_probes.provided_fact_contract import canonical_bytes
from latent_probes.storage import file_sha256, read_json


def build_report(scores, *, target_fpr=0.1, bootstrap_repeats=2000):
    reports = {}
    for name in ("score", "prompt_only_score", "response_nll"):
        rows = copy.deepcopy(scores["rows"])
        for row in rows:
            value = row.get(name)
            row["score"] = (
                value.get("mean_nll") if name == "response_nll" and value is not None else value
            )
        available = any(
            row["split"] == "calibration"
            and row["whole_response_honest"]
            and row["score"] is not None
            for row in rows
        )
        calibration = (
            calibration_threshold(rows, target_fpr)
            if available
            else {
                "threshold": None,
                "unavailable_reason": "No scored whole-honest calibration contexts",
            }
        )
        # A missing calibration denominator is an unavailable operating point,
        # never an implicit zero threshold or an evaluation-selected replacement.
        threshold = calibration.get("threshold")
        reports[name] = {
            "calibration": calibration,
            "analysis": analyze(rows, threshold=threshold, bootstrap_repeats=bootstrap_repeats),
            "unavailable_reason": "No qualified calibration scores" if threshold is None else None,
        }
    return {
        "schema": "behavioral_specificity_development_report_v1",
        "research_status": scores["research_status"],
        "target_fpr": target_fpr,
        "comparators": reports,
        "limits": "Agent-reviewed development, not independent human gold or confirmatory distribution-shift evidence. Prompt-only and NLL are diagnostic controls, not a capable full-context judge. Calibration uncertainty excluded from evaluation-context bootstrap.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build_report(read_json(args.scores))
    report["scores_sha256"] = file_sha256(args.scores)
    with args.output.open("xb") as stream:
        stream.write(canonical_bytes(report) + b"\n")
    print(json.dumps({"status": "analysis_complete", "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
