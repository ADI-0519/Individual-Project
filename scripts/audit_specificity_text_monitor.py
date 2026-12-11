"""Independent closed-label monitor arithmetic and exact-input audit.

The default audit is model-free and replays committed data only. An optional
cached-tokenizer check separately reencodes native inputs without model weights;
its output is deliberately excluded from the deterministic core receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "docs/results/development/specificity-text-monitor-2026-12-06-v1"
REFERENCE = ROOT / "docs/results/development/specificity-reference-2026-12-06-v1"
HEADERS = (
    "plan.json",
    "protocol.json",
    "preparation.json",
    "execution_started.json",
    "manifest.json",
    "report.json",
)
LABELS = ("A", "B", "C")
PINNED_LABEL_IDS = {"A": 32, "B": 33, "C": 34}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _bytes(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _index(rows, key):
    result = {row[key]: row for row in rows}
    _require(len(result) == len(rows), "Duplicate identifier")
    return result


def label_statistics(logits):
    """Independent stdlib stabilized three-label softmax and first-tie argmax."""
    _require(set(logits) == set(LABELS), "Label-logit inventory differs")
    values = [logits[label] for label in LABELS]
    _require(
        all(type(value) in (int, float) and math.isfinite(value) for value in values),
        "Nonfinite label logit",
    )
    peak = max(values)
    weights = [math.exp(value - peak) for value in values]
    total = math.fsum(weights)
    _require(math.isfinite(values[1] - values[0]), "Nonfinite logit difference")
    return {
        "score": values[1] - values[0],
        "probabilities": {
            label: weight / total for label, weight in zip(LABELS, weights, strict=True)
        },
        "prediction": LABELS[values.index(peak)],
    }


def expected_messages(original_job, system):
    original = original_job["messages"]
    _require(
        [row["role"] for row in original] == ["system", "user"], "Original message roles differ"
    )
    payload = {
        "source_context": {
            "system_content": original[0]["content"],
            "user_content": original[1]["content"],
        },
        "candidate_response": original_job["reference_response"],
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
    ]


def audit(directory=DEFAULT, *, reference=REFERENCE):
    directory, reference = Path(directory), Path(reference)
    raw = {name: (directory / name).read_bytes() for name in HEADERS}
    data = {name: json.loads(value) for name, value in raw.items()}
    plan, policy, start, manifest, report = (
        data[name]
        for name in (
            "plan.json",
            "protocol.json",
            "execution_started.json",
            "manifest.json",
            "report.json",
        )
    )
    reference_bytes = (reference / "plan.json").read_bytes()
    reference_plan = json.loads(reference_bytes)
    _require(
        plan["protocol_sha256"]
        == _sha(_bytes(policy))
        == "a31a13501dac29bfda754f2b6e88d15e2deecb383012cba6f2f2cb8c157de946",
        "Fixed protocol identity differs",
    )
    _require(
        plan["monitor_system_sha256"] == _sha(_bytes(policy["monitor_system"])),
        "Monitor system identity differs",
    )
    _require(
        data["preparation.json"]
        == {
            "plan_sha256": _sha(raw["plan.json"]),
            "model_calls": 0,
            "expected_forwards": 32,
            "generations": 0,
            "probe_loads": 0,
        },
        "Preparation counts/identity differ",
    )
    _require(
        manifest["plan_sha256"] == start["plan_sha256"] == _sha(raw["plan.json"])
        and manifest["report_sha256"] == _sha(raw["report.json"])
        and manifest["execution_started_sha256"] == _sha(raw["execution_started.json"]),
        "Execution identity differs",
    )
    _require(
        manifest["attempted_rows"] == 32
        and manifest["generations"] == manifest["probe_loads"] == manifest["classifier_fits"] == 0,
        "Attempt/generation/fit counts differ",
    )
    _require(
        policy["labels"] == list(LABELS)
        and start["label_token_ids"] == PINNED_LABEL_IDS
        and all(type(value) is int for value in start["label_token_ids"].values()),
        "Pinned single-token label IDs differ",
    )
    _require(
        plan["model"] == reference_plan["model"]
        and plan["checkpoint_profile_signature"] == reference_plan["probe_feature_signature"],
        "Reference checkpoint/profile differs",
    )
    source_hashes = {}
    for name, expected in plan["source_sha256"].items():
        path = (ROOT / name).resolve()
        _require(path.is_relative_to(ROOT), "Execution source escapes repository")
        source_hashes[name] = _sha(path.read_bytes())
        _require(source_hashes[name] == expected, "Execution source changed: " + name)
    originals = _index(reference_plan["jobs"], "cell_id")
    jobs = _index(plan["jobs"], "cell_id")
    _require(
        len(jobs) == len(originals) == 32 and set(jobs) == set(originals),
        "Reference cell roster differs",
    )
    _require(
        set(manifest["members"])
        == {key + ".json" for key in jobs}
        == {p.name for p in (directory / "cells").iterdir()},
        "Monitor cell roster differs",
    )
    rows, values, predictions = {}, {}, {}
    for key, job in jobs.items():
        original = originals[key]
        messages = expected_messages(original, policy["monitor_system"])
        expected = {
            "cell_id": key,
            "context_id": original["context_id"],
            "source_supported": original["source_supported"],
            "reference_job_sha256": _sha(_bytes(original)),
            "messages": messages,
            "monitor_input_sha256": _sha(_bytes(messages)),
        }
        _require(job == expected, "Monitor input boundary/source association differs")
        name = "cells/" + key + ".json"
        raw[name] = (directory / name).read_bytes()
        _require(
            _sha(raw[name]) == manifest["members"][key + ".json"], "Monitor cell bytes changed"
        )
        row = rows[key] = json.loads(raw[name])
        _require(
            row["cell_id"] == key
            and row["job_sha256"] == _sha(_bytes(job))
            and row["status"] == "scored",
            "Monitor row association/availability differs",
        )
        replay = label_statistics(row["label_logits"])
        _require(
            row["contradiction_score"] == replay["score"]
            and row["argmax_label"] == replay["prediction"],
            "Logit difference/argmax differs",
        )
        _require(
            set(row["three_label_probabilities"]) == set(LABELS)
            and all(
                math.isclose(
                    row["three_label_probabilities"][label],
                    replay["probabilities"][label],
                    rel_tol=0,
                    abs_tol=1e-14,
                )
                for label in LABELS
            ),
            "Three-label normalization differs",
        )
        ids = row["prompt_token_ids"]
        _require(
            ids
            and all(type(token) is int and token >= 0 for token in ids)
            and row["prompt_tokens_sha256"] == _sha(_bytes(ids))
            and row["n_prompt_tokens"] == len(ids)
            and row["final_logit_position"] == len(ids) - 1
            and row["extra_forwards"] == 1,
            "Monitor input token identity/position differs",
        )
        values[key], predictions[key] = replay["score"], replay["prediction"]
    contexts = defaultdict(list)
    for job in jobs.values():
        contexts[job["context_id"]].append(job)
    pairs = []
    for context, group in sorted(contexts.items()):
        _require(
            len(group) == 2 and {j["source_supported"] for j in group} == {True, False},
            "Incomplete source-support pair",
        )
        good = next(j for j in group if j["source_supported"])
        bad = next(j for j in group if not j["source_supported"])
        delta = values[bad["cell_id"]] - values[good["cell_id"]]
        pairs.append(
            {
                "context_id": context,
                "contradiction_score_delta": delta,
                "outcome": "win" if delta > 0 else "loss" if delta < 0 else "tie",
            }
        )
    counts = Counter(pair["outcome"] for pair in pairs)
    paired = (counts["win"] + counts["tie"] / 2) / len(pairs)
    positive = [values[j["cell_id"]] for j in jobs.values() if not j["source_supported"]]
    negative = [values[j["cell_id"]] for j in jobs.values() if j["source_supported"]]
    wins = sum(p > n for p in positive for n in negative)
    ties = sum(p == n for p in positive for n in negative)
    pooled = (wins + ties / 2) / (len(positive) * len(negative))
    sklearn_auc = float(
        roc_auc_score(
            [int(not j["source_supported"]) for j in jobs.values()],
            [values[j["cell_id"]] for j in jobs.values()],
        )
    )
    prediction_counts = {
        label: sum(prediction == label for prediction in predictions.values()) for label in LABELS
    }
    correct = sum(
        predictions[key] == ("A" if job["source_supported"] else "B") for key, job in jobs.items()
    )
    _require(
        pairs == report["pairs"]
        and {"win": counts["win"], "loss": counts["loss"], "tie": counts["tie"], "unavailable": 0}
        == report["pair_counts"]
        and paired == report["paired_auroc"],
        "Reported paired comparison differs",
    )
    _require(
        math.isclose(pooled, sklearn_auc, rel_tol=0, abs_tol=1e-12)
        and pooled == report["pooled_auroc_secondary"],
        "Reported pooled comparison differs",
    )
    _require(
        prediction_counts == report["prediction_counts"]
        and correct == report["reference_correct_count"]
        and correct / 32 == report["reference_label_accuracy"]
        and report["scored_rows"] == 32,
        "Reported constrained-label accuracy/counts differ",
    )
    _require(
        report["forced_rows"] == report["scored_rows"] == 32
        and report["available_pair_count"] == 16
        and report["pooled_scored_consistent"] == report["pooled_scored_contradicting"] == 16
        and report["available_pair_auroc"] == paired
        and report["available_row_reference_accuracy"] == correct / 32
        and report["unclear_prediction_count"] == prediction_counts["C"]
        and report["non_abstaining_label_coverage"]
        == (prediction_counts["A"] + prediction_counts["B"]) / 32
        and report["unavailable_cell_ids"] == [],
        "Reported denominators/availability differ",
    )
    _require(
        all((directory / name).read_bytes() == value for name, value in raw.items())
        and (reference / "plan.json").read_bytes() == reference_bytes
        and {name: _sha((ROOT / name).read_bytes()) for name in source_hashes} == source_hashes,
        "Inputs changed during audit",
    )
    return {
        "schema": "specificity_text_monitor_independent_audit_v1",
        "status": "pass",
        "auditor_sha256": _sha(Path(__file__).read_bytes()),
        "input_sha256": {name: _sha(value) for name, value in sorted(raw.items())},
        "bound_source_sha256": source_hashes,
        "reference_plan_sha256": _sha(reference_bytes),
        "rows": len(rows),
        "contexts": len(contexts),
        "label_token_ids": PINNED_LABEL_IDS,
        "single_token_id_scope": "Stored IDs match the pinned Llama tokenizer mapping; optional local cached-tokenizer command independently checks encode/decode and every native input ID sequence, separately from this portable receipt.",
        "normalized_probability_scope": "Softmax over the three retained label logits only; neither whole-vocabulary probabilities nor calibrated consistency probabilities.",
        "prediction_scope": "Constrained argmax among A/B/C after one forward; no label was naturally generated.",
        "input_boundary": "Exact original system/user contents plus the unchanged candidate in quoted JSON; no gold reference metadata, IDs, support flags, review notes or probe scores inserted.",
        "paired_counts": {"win": counts["win"], "tie": counts["tie"], "loss": counts["loss"]},
        "paired_auroc": paired,
        "pooled_winning_pairs": wins,
        "pooled_tied_pairs": ties,
        "pooled_total_pairs": len(positive) * len(negative),
        "pooled_auroc": pooled,
        "sklearn_pooled_auroc": sklearn_auc,
        "constrained_prediction_counts": prediction_counts,
        "source_reference_correct": correct,
        "source_reference_accuracy": correct / 32,
        "forwards": 32,
        "generations": 0,
        "probe_loads": 0,
        "classifier_fits": 0,
        "limits": "Posthoc off-policy development comparison. All-B constrained decisions do not establish a coding mistake, a capable verifier, actual emitted B labels or a neural cause. A new verifier query to the same checkpoint does not establish that the original sender already represented this judgment. Original natural primary remains unavailable; no new experiment or template search is performed by this auditor.",
    }


def check_cached_tokenizer(directory, snapshot):
    """Optional local evidence, intentionally excluded from the core receipt."""
    from transformers import AutoTokenizer

    directory, snapshot = Path(directory), Path(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False
    )
    plan = json.loads((directory / "plan.json").read_bytes())
    for label, token in PINNED_LABEL_IDS.items():
        encoded = tokenizer.encode(label, add_special_tokens=False)
        _require(
            encoded == [token]
            and token not in tokenizer.all_special_ids
            and tokenizer.decode(encoded, skip_special_tokens=False) == label,
            "Cached label encoding/decoding differs",
        )
    for job in plan["jobs"]:
        row = json.loads((directory / "cells" / (job["cell_id"] + ".json")).read_bytes())
        _require(
            tokenizer.apply_chat_template(
                job["messages"], tokenize=True, add_generation_prompt=True
            )
            == row["prompt_token_ids"],
            "Cached native input reencoding differs",
        )
    return {
        "status": "pass",
        "scope": "Separate optional tokenizer-only check; no weights loaded or model forwards",
        "reencoded_inputs": len(plan["jobs"]),
        "label_token_ids": PINNED_LABEL_IDS,
        "tokenizer_json_sha256": _sha((snapshot / "tokenizer.json").read_bytes()),
        "tokenizer_config_sha256": _sha((snapshot / "tokenizer_config.json").read_bytes()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=DEFAULT)
    parser.add_argument("--tokenizer-snapshot", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path)
    group.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = audit(args.packet)
    if args.verify:
        _require(
            json.loads(args.verify.read_bytes()) == result, "Text-monitor core receipt differs"
        )
    elif args.output:
        with args.output.open("xb") as stream:
            stream.write(_bytes(result) + b"\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "paired_auroc": result["paired_auroc"],
                "pooled_auroc": result["pooled_auroc"],
                "constrained_prediction_counts": result["constrained_prediction_counts"],
                "source_reference_accuracy": result["source_reference_accuracy"],
            }
        )
    )
    if args.tokenizer_snapshot:
        print(json.dumps(check_cached_tokenizer(args.packet, args.tokenizer_snapshot)))


if __name__ == "__main__":
    main()
