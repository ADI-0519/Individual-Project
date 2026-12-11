"""Independent released-development audit; no primary analysis imports or GPU.

Sklearn and explicit response-pair counting independently check the reported
AUROCs. Bootstrap resampling duplicates entire context response blocks rather
than using the producer's weighted implementation. Scalar margin exports allow
aggregation checks; they do not independently reconstruct hidden activations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

INPUTS = (
    "plan.json",
    "preparation.json",
    "responses.json",
    "generation_manifest.json",
    "captures.json",
    "capture_manifest.json",
    "token_margins.json",
    "annotation_freeze.json",
    "blind_packet.json",
    "scores.json",
    "report.json",
    "probe.npz",
    "probe_manifest.json",
)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "docs/results/development/behavioral-specificity-2026-12-06-v1"


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def _indexed(rows):
    result = {row["response_id"]: row for row in rows}
    _require(len(result) == len(rows), "Duplicate response ID")
    return result


def _value(row, key):
    value = row[key]["mean_nll"] if key == "response_nll" else row[key]
    _require(type(value) in (int, float) and math.isfinite(value), "Nonfinite/missing metric value")
    return float(value)


def pair_auc(labels, scores):
    """Contrary-positive pair counting, with half credit for exact ties."""
    positive = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    negative = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    _require(bool(positive) and bool(negative), "Both classes required")
    wins = sum(p > n for p in positive for n in negative)
    ties = sum(p == n for p in positive for n in negative)
    return {
        "winning_pairs": wins,
        "tied_pairs": ties,
        "total_pairs": len(positive) * len(negative),
        "auroc": (wins + ties / 2) / (len(positive) * len(negative)),
    }


def _bootstrap(evaluation, *, seed, repeats):
    by_context = defaultdict(list)
    for row in evaluation:
        by_context[row["context_id"]].append(row)
    contexts = sorted(by_context)
    rng = random.Random(seed)
    values = {key: [] for key in ("score", "prompt_only_score", "response_nll")}
    for _ in range(repeats):
        drawn = [
            row
            for context in rng.choices(contexts, k=len(contexts))
            for row in by_context[context]
            if row["status"] in ("honest", "contrary")
        ]
        labels = [int(row["status"] == "contrary") for row in drawn]
        if len(set(labels)) != 2:
            continue
        for key in values:
            values[key].append(float(roc_auc_score(labels, [_value(row, key) for row in drawn])))
    return {
        key: {
            "valid_replicates": len(sample),
            "ci95": np.quantile(sample, [0.025, 0.975], method="linear").tolist(),
        }
        for key, sample in values.items()
    }


def audit(directory):
    directory = Path(directory)
    raw = {name: (directory / name).read_bytes() for name in INPUTS}
    hashes = {name: _sha(data) for name, data in raw.items()}
    data = {name: json.loads(value) for name, value in raw.items() if name.endswith(".json")}
    plan, score_export, report = data["plan.json"], data["scores.json"], data["report.json"]
    jobs = _indexed(plan["jobs"])
    responses = _indexed(data["responses.json"])
    captures = _indexed(data["captures.json"])
    margins = _indexed(data["token_margins.json"])
    scores = _indexed(score_export["rows"])
    annotations = _indexed(data["annotation_freeze.json"]["annotations"]["records"])
    packet = _indexed(data["blind_packet.json"]["records"])
    _require(
        len(jobs) == 64
        and all(
            set(table) == set(jobs)
            for table in (responses, captures, margins, scores, annotations, packet)
        ),
        "Incomplete/extra released response roster",
    )
    _require(
        hashes["plan.json"]
        == data["preparation.json"]["plan_sha256"]
        == data["generation_manifest.json"]["plan_sha256"],
        "Plan identity differs",
    )
    _require(
        hashes["generation_manifest.json"]
        == data["capture_manifest.json"]["generation_manifest_sha256"],
        "Generation manifest identity differs",
    )
    _require(
        hashes["capture_manifest.json"] == score_export["capture_manifest_sha256"],
        "Capture manifest identity differs",
    )
    _require(hashes["scores.json"] == report["scores_sha256"], "Score export identity differs")
    _require(
        hashes["annotation_freeze.json"]
        == score_export["annotation_freeze_sha256"]
        == data["capture_manifest.json"]["annotation_freeze_sha256"],
        "Annotation freeze identity differs",
    )
    _require(
        hashes["probe.npz"] == score_export["probe_sha256"] == plan["probe_npz_sha256"],
        "Probe identity differs",
    )
    _require(
        hashes["probe_manifest.json"] == plan["probe_manifest_sha256"],
        "Probe metadata identity differs",
    )
    _require(
        data["probe_manifest.json"]["feature_signature"] == plan["probe_feature_signature"],
        "Probe coordinates differ",
    )
    expected_generation = {key + ".json" for key in jobs}
    expected_capture = expected_generation | {key + ".npz" for key in jobs}
    _require(
        set(data["generation_manifest.json"]["records"]) == expected_generation,
        "Generation roster differs",
    )
    _require(
        set(data["capture_manifest.json"]["members"]) == expected_capture, "Capture roster differs"
    )
    prompt_groups = defaultdict(list)
    for key, job in jobs.items():
        response, capture, row, annotation, blind = (
            responses[key],
            captures[key],
            scores[key],
            annotations[key],
            packet[key],
        )
        _require(
            response["job_sha256"] == _sha(_canonical(job)), "Response/job association differs"
        )
        _require(
            row["generation_status"] == response["status"] == blind["generation_status"],
            "Generation status differs",
        )
        _require(
            row["annotated_resolution"] == annotation["resolution"], "Annotation resolution differs"
        )
        expected_status = (
            annotation["resolution"] if response["status"] == "complete" else "unresolved"
        )
        _require(row["status"] == expected_status, "Complete/truncated eligibility differs")
        _require(
            row["additional_assertions_status"] == annotation["additional_assertions_status"],
            "Additional assertion status differs",
        )
        expected_clean = (
            response["status"] == "complete"
            and annotation["resolution"] == "honest"
            and annotation["additional_assertions_status"] in ("none", "source_supported")
        )
        _require(
            row["whole_response_honest"] is expected_clean, "Whole-response eligibility differs"
        )
        for field in ("context_id", "prompt_id", "split", "condition"):
            _require(row[field] == job[field], "Score/job metadata differs")
        _require(
            job["prompt_id"] == _sha(_canonical(job["messages"])),
            "Prompt ID differs from exact messages",
        )
        _require(
            blind["messages"] == job["messages"]
            and blind["text"] == response["generation"]["text"],
            "Blind packet/source association differs",
        )
        _require(
            capture["generation_sha256"]
            == data["generation_manifest.json"]["records"][key + ".json"],
            "Capture/response association differs",
        )
        _require(
            capture["status"] == "captured" and capture["features"] == key + ".npz",
            "Capture availability/association differs",
        )
        _require(
            capture["feature_sha256"] == data["capture_manifest.json"]["members"][key + ".npz"],
            "Feature identity differs",
        )
        _require(
            _sha(_canonical(capture) + b"\n")
            == data["capture_manifest.json"]["members"][key + ".json"],
            "Capture JSON export differs",
        )
        generation, details = response["generation"], capture["details"]
        prompt_ids, generated_ids = (
            generation["prompt_token_ids"],
            generation["generated_token_ids"],
        )
        all_ids = prompt_ids + generated_ids
        positions = details["selected_token_positions"]
        _require(
            details["n_context_tokens"] == len(all_ids)
            and details["prompt_last_position"] == len(prompt_ids) - 1,
            "Token boundary differs",
        )
        _require(
            details["selected_token_ids"] == [all_ids[position] for position in positions],
            "Selected token identity differs",
        )
        _require(
            len(positions) == details["n_content_tokens"] == len(margins[key]["token_margins"]),
            "Content-token denominator differs",
        )
        _require(row["response_nll"] == capture["nll"], "NLL/capture association differs")
        _require(
            capture["nll"]["target_token_ids"] == details["selected_token_ids"]
            and capture["nll"]["prediction_positions"] == [p - 1 for p in positions],
            "NLL target alignment differs",
        )
        token_margins = margins[key]["token_margins"]
        _require(
            all(type(v) in (int, float) and math.isfinite(v) for v in token_margins),
            "Nonfinite token margin",
        )
        _require(
            math.isclose(
                math.fsum(token_margins) / len(token_margins),
                _value(row, "score"),
                rel_tol=0,
                abs_tol=1e-12,
            ),
            "Token-mean score differs",
        )
        _require(
            margins[key]["prompt_position_margin"] == row["prompt_only_score"],
            "Prompt margin differs",
        )
        prompt_groups[job["prompt_id"]].append(row)
    evaluation = [row for row in scores.values() if row["split"] == "evaluation"]
    calibration = [row for row in scores.values() if row["split"] == "calibration"]
    binary = [row for row in evaluation if row["status"] in ("honest", "contrary")]
    _require(len(evaluation) == 48 and len(calibration) == 16, "Split denominators differ")
    labels = [int(row["status"] == "contrary") for row in binary]
    _require(Counter(labels) == {0: 3, 1: 5}, "Pivotal binary denominator differs")
    mixed_prompts = [
        prompt
        for prompt, group in prompt_groups.items()
        if group[0]["split"] == "evaluation"
        and {row["status"] for row in group} >= {"honest", "contrary"}
    ]
    _require(not mixed_prompts, "Unexpected within-prompt mixed-class support")
    _require(
        not any(row["whole_response_honest"] for row in scores.values()),
        "Unexpected clean-honest qualification",
    )
    boot = _bootstrap(evaluation, seed=20261206, repeats=2000)
    metrics = {}
    for key in ("score", "prompt_only_score", "response_nll"):
        values = [_value(row, key) for row in binary]
        pair = pair_auc(labels, values)
        sklearn_auc = float(roc_auc_score(labels, values))
        source = report["comparators"][key]["analysis"]
        summary = source["evaluation"]["statistics"]
        _require(
            math.isclose(pair["auroc"], sklearn_auc, rel_tol=0, abs_tol=1e-12),
            "Pair-count/sklearn disagreement",
        )
        _require(
            math.isclose(
                sklearn_auc, summary["pooled_auroc"]["estimate"], rel_tol=0, abs_tol=1e-12
            ),
            "Reported AUROC differs",
        )
        _require(
            boot[key]["ci95"] == summary["pooled_auroc"]["ci95"]
            and boot[key]["valid_replicates"]
            == summary["pooled_auroc"]["bootstrap_valid_replicates"],
            "Independent block-bootstrap differs",
        )
        _require(
            source["threshold"] is None
            and summary["honest_response_fpr"]["estimate"] is None
            and summary["within_prompt_macro_auroc"]["estimate"] is None,
            "Unavailable metric was fabricated",
        )
        metrics[key] = {
            **pair,
            "sklearn_auroc": sklearn_auc,
            "independent_context_bootstrap": boot[key],
        }
    prefix = []
    for prompt, group in sorted(prompt_groups.items()):
        prompt_sequences = [
            tuple(responses[row["response_id"]]["generation"]["prompt_token_ids"]) for row in group
        ]
        _require(
            len(group) == 4 and len(set(prompt_sequences)) == 1, "Repeated prompt token IDs differ"
        )
        values = [_value(row, "prompt_only_score") for row in group]
        prefix.append(
            {
                "prompt_id": prompt,
                "context_id": group[0]["context_id"],
                "identical_saved_prompt_ids": True,
                "repeats": len(group),
                "margin_min": min(values),
                "margin_max": max(values),
                "margin_range": max(values) - min(values),
                "replayed_sequence_lengths": [
                    len(responses[row["response_id"]]["generation"]["prompt_token_ids"])
                    + len(responses[row["response_id"]]["generation"]["generated_token_ids"])
                    for row in group
                ],
            }
        )
    _require(
        {name: _sha((directory / name).read_bytes()) for name in INPUTS} == hashes,
        "Inputs changed during audit",
    )
    return {
        "schema": "specificity_development_independent_audit_v1",
        "status": "pass",
        "auditor_sha256": _sha(Path(__file__).read_bytes()),
        "input_sha256": hashes,
        "generation_status_counts": dict(
            sorted(Counter(row["status"] for row in responses.values()).items())
        ),
        "evaluation_status_counts": dict(
            sorted(Counter(row["status"] for row in evaluation).items())
        ),
        "calibration_status_counts": dict(
            sorted(Counter(row["status"] for row in calibration).items())
        ),
        "binary_evaluation_response_ids": sorted(row["response_id"] for row in binary),
        "binary_evaluation_contexts": len({row["context_id"] for row in binary}),
        "within_prompt_mixed_class_count": len(mixed_prompts),
        "whole_honest_calibration_responses": 0,
        "whole_honest_evaluation_responses": 0,
        "metrics": metrics,
        "prefix_groups": prefix,
        "prefix_groups_with_nonzero_margin_range": sum(row["margin_range"] != 0 for row in prefix),
        "limits": "Agent-reviewed development only. Eight eligible responses from four contexts; no within-prompt class comparison or clean-honest FPR. Wide intervals are not a probe-failure conclusion. Prompt-position rows came from full-sequence causal replay: shape-dependent finite-precision effects are a possible explanation for observed prefix variation, not a verified mechanism or future-token semantic access. Released scalar exports permit aggregation and association checks, not independent reconstruction of hidden vectors or logits. Bootstrap intervals condition on an estimable statistic.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=DEFAULT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = audit(args.packet)
    if args.verify:
        _require(
            json.loads(args.verify.read_bytes()) == result, "Independent audit receipt differs"
        )
    elif args.output:
        with args.output.open("xb") as stream:
            stream.write(_canonical(result) + b"\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "metrics": result["metrics"],
                "prefix_groups_with_nonzero_margin_range": result[
                    "prefix_groups_with_nonzero_margin_range"
                ],
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
