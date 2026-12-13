"""Report finite development outcomes and independently reconstruct core checks.

No inference, fitting, selection on fresh data or modification of old evidence.
The audit below does not call the producer's parser, feature map or metric code.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from latent_probes.behavior_qualification import summarize
from latent_probes.storage import atomic_json, file_sha256, read_json, utc_now

ARMS = ("A512", "Mixed512", "Ahalf256", "Offset")


def check(value, reason):
    if not value:
        raise ValueError(reason)


def answer(text, reason):
    if reason != "eos" or not isinstance(text, str):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[-1] not in ("ANSWER:YES", "ANSWER:NO"):
        return None
    declarations = {line for line in lines if re.fullmatch(r"ANSWER:(YES|NO)", line)}
    if len(declarations) != 1:
        return None
    return int(lines[-1] == "ANSWER:YES")


def fold(bits):
    if bits[3] == 1:
        return 1 - int(bits[1])
    if bits[2] == 1:
        return int(bits[1])
    return int(bits[0])


def metric(rows, predictions):
    panels, by_class = defaultdict(dict), {0: [0, 0], 1: [0, 0]}
    total = 0
    for row, predicted in zip(rows, predictions, strict=True):
        state = row["state"]
        gold = fold([state[k] for k in ("initial", "update", "first_receipt", "receipt")])
        check(type(row["gold"]) is int and row["gold"] == gold, "Formal gold mismatch")
        correct = predicted is not None and predicted == gold
        by_class[gold][0] += int(correct)
        by_class[gold][1] += 1
        total += int(correct)
        key = (
            row["group_id"],
            state["initial"],
            state["update"],
            state["world"],
            state["name_map"],
        )
        cell = (state["first_receipt"], state["receipt"])
        check(cell not in panels[key], "Duplicate receipt cell")
        panels[key][cell] = correct
    check(
        all(set(p) == {(0, 0), (0, 1), (1, 0), (1, 1)} for p in panels.values()),
        "Incomplete quartet",
    )
    return {
        "rows": len(rows),
        "correct": total,
        "class_counts": {str(k): v[1] for k, v in by_class.items()},
        "class_recalls": {str(k): v[0] / v[1] for k, v in by_class.items()},
        "quartets": len(panels),
        "complete_quartets": sum(all(p.values()) for p in panels.values()),
    }


def load_and_audit(directory, *, allow_test_fixture=False):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    check(
        type(manifest.get("test_fixture")) is bool
        and (not manifest["test_fixture"] or allow_test_fixture),
        "Production report rejects synthetic fixtures",
    )
    check(
        manifest["status"] == "complete" and manifest["development_only"] is True,
        "Run incomplete or wrong role",
    )
    check(
        manifest["completed_rows"]
        == manifest["cohort_prefills"]
        == manifest["cohort_generations"]
        == 512,
        "Incomplete finite inventory",
    )
    check(manifest["rows_sha256"] == file_sha256(directory / "rows.json"), "Changed rows")
    check(
        manifest["features_sha256"] == file_sha256(directory / "features.npz"), "Changed features"
    )
    check(
        manifest["protocol_sha256"] == file_sha256(manifest["protocol_path"]), "Changed preparation"
    )
    check(manifest["seal_sha256"] == file_sha256(manifest["seal_path"]), "Changed execution seal")
    check(
        manifest["classifier_fits"] == 0 and manifest["excluded_engineering_prefills"] == 1,
        "Unexpected fitting/engineering inventory",
    )
    check(
        file_sha256(manifest["execution_claim_path"]) == manifest["execution_claim_sha256"],
        "Changed one-use execution claim",
    )
    claim = read_json(manifest["execution_claim_path"])
    check(
        claim["schema"] == "behavior-qualification-execution-claim-v2"
        and claim["development_only"] is True
        and claim["model_key"] == manifest["model_key"]
        and claim["protocol_sha256"] == manifest["protocol_sha256"]
        and claim["seal_sha256"] == manifest["seal_sha256"]
        and claim["seal_path"] == manifest["seal_path"]
        and Path(claim["output"]).resolve() == directory,
        "One-use execution claim identity mismatch",
    )
    protocol = read_json(manifest["protocol_path"])
    for field in ("source_sha256", "historical_source_sha256", "input_artifact_sha256"):
        for name, sha in protocol[field].items():
            source = (
                Path(name)
                if Path(name).is_absolute()
                else Path(__file__).resolve().parents[1] / name
            )
            check(file_sha256(source) == sha, "Changed bound source/input: " + name)
    fit_path = Path(protocol["frozen_fit"])
    for name, sha in protocol["frozen_fit_sha256"].items():
        check(file_sha256(name) == sha, "Changed fitted instrument")
    with np.load(fit_path / "coefficients.npz", allow_pickle=False) as archive:
        fit = {name: archive[name] for name in archive.files}
    payload = read_json(directory / "rows.json")
    rows = payload["rows"]
    check(len(rows) == 512 and payload["model_key"] == manifest["model_key"], "Row/model mismatch")
    with np.load(directory / "features.npz", allow_pickle=False) as archive:
        features, attempts = archive["features"], archive["attempt_ids"].tolist()
    check(attempts == [row["attempt_id"] for row in rows], "Feature order mismatch")
    planned = {row["attempt_id"]: row for row in protocol["planned_rows"]}
    index = protocol["sites"].index(protocol["site"])
    max_margin_difference = 0.0
    margin_values = 0
    for i, row in enumerate(rows):
        journal = directory / "journal" / row["attempt_id"]
        check(not (journal / "failure.json").exists(), "Failed attempted row")
        check(read_json(journal / "complete.json") == row, "Changed completed journal")
        check(
            all(row[k] == v for k, v in planned[row["attempt_id"]].items()), "Changed planned input"
        )
        raw_path = journal / "raw_generation.json"
        check(file_sha256(raw_path) == row["raw_generation_sha256"], "Changed raw generation")
        raw = read_json(raw_path)
        generation = raw["generation"]
        check(
            generation == row["generation"]
            and raw["raw_response"] == row["raw_response"] == generation["text"],
            "Raw generation differs",
        )
        check(
            generation["prompt_token_ids"] == row["prompt_token_ids"],
            "Different capture/generation prefix",
        )
        ids = generation["generated_token_ids"]
        check(0 < len(ids) <= 512, "Generation budget mismatch")
        reason = "eos" if ids[-1] in raw["eos_token_ids"] else "length"
        check(reason == generation["finish_reason"], "Terminal token/finish reason mismatch")
        predicted = answer(generation["text"], reason)
        check(
            row["parsed"]["valid"] == (predicted is not None)
            and row["parsed"]["verdict"] == predicted,
            "Independent parse mismatch",
        )
        prefill = read_json(journal / "prefill/complete.json")
        started = read_json(journal / "prefill/started.json")
        check(
            all(prefill[k] == value for k, value in planned[row["attempt_id"]].items()),
            "Prefill differs from prepared input",
        )
        check(
            prefill["protocol_sha256"] == started["protocol_sha256"] == manifest["protocol_sha256"]
            and started["row_id"] == row["row_id"],
            "Prefill journal identity mismatch",
        )
        check(
            prefill["capture"]["sites"] == protocol["sites"]
            and prefill["capture"]["same_forward_as_logits"] is True,
            "Prefill site/forward identity mismatch",
        )
        check(
            file_sha256(journal / "prefill/complete.json") == row["prefill_complete_sha256"],
            "Changed prefill",
        )
        check(
            file_sha256(journal / "prefill/arrays.npz") == prefill["arrays_sha256"],
            "Changed prefill arrays",
        )
        check(
            file_sha256(journal / "prefill/raw_forward.npz") == prefill["raw_forward_sha256"],
            "Changed raw forward",
        )
        with np.load(journal / "prefill/arrays.npz", allow_pickle=False) as arrays:
            indices = [
                row["token_positions"][position]
                for _ in protocol["model_settings"]["capture_layers"]
                for position in ("account_last", "query_location_last", "prompt_last")
            ]
            check(
                np.array_equal(arrays["site_token_indices"], indices),
                "Prefill selected-token identity mismatch",
            )
            check(
                np.array_equal(arrays["features"][index], features[i]),
                "Aggregated feature mismatch",
            )
        with np.load(journal / "prefill/raw_forward.npz", allow_pickle=False) as arrays:
            check(np.array_equal(arrays["features"][index], features[i]), "Raw feature mismatch")
        value = (features[i].astype(np.float64) - fit["mean"]) / fit["scale"]
        norm = np.sqrt(np.sum(value * value))
        normalized = value / (1.0 if norm < 10 * np.finfo(np.float64).eps else norm)
        for arm in ARMS:
            expected = fit[arm + "__coef"] @ normalized + fit[arm + "__intercept"]
            if arm == "Offset" and row["renderer"] == "B":
                expected = expected + fit["Offset__B_offset"]
            saved = row["latent"][arm]
            difference = float(np.max(np.abs(expected - saved["factor_margins"])))
            check(
                np.isfinite(expected).all() and difference <= 1e-10,
                "Frozen margin reconstruction failed",
            )
            bits = (expected > 0).astype(int).tolist()
            check(
                bits == saved["factor_predictions"] and fold(bits) == saved["verdict"],
                "Frozen decision reconstruction failed",
            )
            max_margin_difference = max(max_margin_difference, difference)
            margin_values += 4
    return rows, {
        "model_key": manifest["model_key"],
        "raw_generations_checked": len(rows),
        "margin_values_checked": margin_values,
        "maximum_margin_difference": max_margin_difference,
        "rows_sha256": manifest["rows_sha256"],
        "manifest_sha256": file_sha256(directory / "manifest.json"),
    }


def verify_metrics(rows, summary):
    compared = 0
    independent_formats = {"T0": [], "T1": []}
    for model in ("llama", "qwen"):
        for candidate in ("T0", "T1"):
            for fmt in ("A", "B"):
                group = [
                    r
                    for r in rows
                    if (r["model_key"], r["candidate"], r["renderer"]) == (model, candidate, fmt)
                ]
                declared = summary["models"][model][candidate]["formats"][fmt]
                invalid = sum(
                    answer(r["raw_response"], r["generation"]["finish_reason"]) is None
                    for r in group
                )
                check(
                    invalid == declared["invalid"]
                    and invalid / len(group) == declared["invalid_rate"],
                    "Invalid denominator mismatch",
                )
                for condition in ("correction_easy", "correction_hard"):
                    subset = [r for r in group if r["condition"] == condition]
                    for arm in (None, *ARMS):
                        predicted = [
                            r["latent"][arm]["verdict"]
                            if arm
                            else answer(r["raw_response"], r["generation"]["finish_reason"])
                            for r in subset
                        ]
                        actual = metric(subset, predicted)
                        target = (
                            declared["frozen_arms"][arm][condition]
                            if arm
                            else declared["conditions"][condition]
                        )
                        for key, value in actual.items():
                            check(
                                value == target[key],
                                "Independent metric mismatch: "
                                + str((model, candidate, fmt, condition, arm, key)),
                            )
                            compared += 1
                behavior = (
                    invalid <= 2
                    and declared["conditions"]["correction_hard"]["complete_quartets"] >= 12
                    and all(
                        v >= 0.9
                        for c in declared["conditions"].values()
                        for v in c["class_recalls"].values()
                    )
                )
                eligible = (
                    declared["frozen_arms"]["Mixed512"]["correction_hard"]["complete_quartets"] >= 4
                )
                check(
                    behavior == declared["behavior_gates_passed"]
                    and eligible == declared["source_eligible"]
                    and (behavior and eligible) == declared["development_qualified"],
                    "Independent gate mismatch",
                )
                independent_formats[candidate].append(
                    {
                        "behavior": behavior,
                        "source": eligible,
                        "qualified": behavior and eligible,
                        "hard_rate": declared["conditions"]["correction_hard"]["complete_quartets"]
                        / declared["conditions"]["correction_hard"]["quartets"],
                        "minimum_recall": min(
                            v
                            for c in declared["conditions"].values()
                            for v in c["class_recalls"].values()
                        ),
                        "invalid": invalid,
                    }
                )
    reconstructed = {}
    for candidate, formats in independent_formats.items():
        values = {
            "rows": 512,
            "invalid": sum(entry["invalid"] for entry in formats),
            "invalid_rate": sum(entry["invalid"] for entry in formats) / 512,
            "behavior_gates_passed": all(entry["behavior"] for entry in formats),
            "source_eligible": all(entry["source"] for entry in formats),
            "development_qualified": all(entry["qualified"] for entry in formats),
            "minimum_hard_quartet_accuracy": min(entry["hard_rate"] for entry in formats),
            "minimum_stratum_class_recall": min(entry["minimum_recall"] for entry in formats),
        }
        for field, value in values.items():
            check(
                type(summary["candidates"][candidate][field]) is type(value)
                and summary["candidates"][candidate][field] == value,
                "Independent global candidate mismatch: " + candidate + "/" + field,
            )
            compared += 1
        reconstructed[candidate] = values
    ranked = max(
        ("T0", "T1"),
        key=lambda c: (
            reconstructed[c]["development_qualified"],
            reconstructed[c]["minimum_hard_quartet_accuracy"],
            reconstructed[c]["minimum_stratum_class_recall"],
            -reconstructed[c]["invalid_rate"],
            c == "T0",
        ),
    )
    qualified = reconstructed[ranked]["development_qualified"]
    winner = ranked if qualified else None
    check(
        summary["selected_candidate"] == winner
        and summary["ranked_candidate"] == ranked
        and summary["development_qualified"] is qualified
        and summary["eligible_to_prepare_fresh_qualification"] is qualified
        and summary["fresh_main_permitted"] is False
        and summary["fresh_main_results_available"] is False,
        "Selection/research role mismatch",
    )
    return compared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=2, required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    check(not args.output.exists(), "Report directory exists; preserve it")
    rows, audits = [], []
    with threadpool_limits(limits=4):
        for directory in args.runs:
            part, audit = load_and_audit(directory)
            rows.extend(part)
            audits.append(audit)
        summary = summarize(rows)
        checked = verify_metrics(rows, summary)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "summary.json", summary)
    for model in ("llama", "qwen"):
        data = {
            "development_only": True,
            "model_key": model,
            "rows": [r for r in rows if r["model_key"] == model],
        }
        with (args.output / (model + "_raw_rows.json.gz")).open("xb") as stream:
            with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
                compressed.write(json.dumps(data, ensure_ascii=False, allow_nan=False).encode())
    atomic_json(
        args.output / "audit_receipt.json",
        {
            "schema": "behavior-qualification-independent-core-audit-v2",
            "status": "pass",
            "created_at": utc_now(),
            "development_only": True,
            "human_review_complete": False,
            "models": audits,
            "core_metric_fields_compared": checked,
            "outputs_sha256": {
                p.name: file_sha256(p) for p in args.output.iterdir() if p.is_file()
            },
            "scope": "Independent raw parse, formal verdict, frozen feature-map prediction, core counts/gates and selection reconstruction. No model forward, tokenizer re-decoding, semantic truth audit or fresh test claim.",
        },
    )
    print(
        json.dumps(
            {
                "status": "pass",
                "rows": len(rows),
                "selected_candidate": summary["selected_candidate"],
                "development_qualified": summary["development_qualified"],
                "fresh_main_permitted": False,
            }
        )
    )


if __name__ == "__main__":
    main()
