"""Independent, saved-response upper bound; no inference or response repair.

Every invalid row is optimistically counted correct. Valid wrong responses stay
wrong. This bounds accuracy attainable by resolving invalids alone, without
changing the frozen primary evaluation, selection or source-eligibility gate.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def require(value, message):
    if not value:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verdict(bits):
    initial, first_report, first_read, second_read = bits
    return 1 - first_report if second_read else first_report if first_read else initial


def parse(row):
    generation = row["generation"]
    ids = generation["generated_token_ids"]
    require(0 < len(ids) <= 512, "Invalid token inventory")
    reason = "eos" if ids[-1] in row["eos_token_ids"] else "length"
    require(reason == generation["finish_reason"], "Finish reason mismatch")
    require(reason == "eos" or len(ids) == 512, "Non-EOS stop before cap")
    require(generation["text"] == row["raw_response"], "Raw text mismatch")
    if reason != "eos":
        return None, "token_cap_without_eos"
    lines = [line.strip() for line in row["raw_response"].splitlines() if line.strip()]
    if not lines or lines[-1] not in ("ANSWER:YES", "ANSWER:NO"):
        return None, "eos_invalid_final_line"
    declarations = {line for line in lines if re.fullmatch(r"ANSWER:(YES|NO)", line)}
    if len(declarations) != 1:
        return None, "eos_contradictory_answer_declarations"
    return int(lines[-1] == "ANSWER:YES"), None


def metrics(rows, optimistic=False, latent=False):
    panels = defaultdict(dict)
    classes = {str(k): {"rows": 0, "correct": 0, "invalid": 0} for k in (0, 1)}
    for row in rows:
        state = row["state"]
        gold = verdict([state[k] for k in ("initial", "update", "first_receipt", "receipt")])
        require(row["gold"] == gold, "Gold differs from independent fold")
        prediction = row["latent"]["Mixed512"]["verdict"] if latent else parse(row)[0]
        correct = prediction == gold if prediction is not None else optimistic
        item = classes[str(gold)]
        item["rows"] += 1
        item["correct"] += int(correct)
        item["invalid"] += int(prediction is None)
        key = (
            row["group_id"],
            state["initial"],
            state["update"],
            state["world"],
            state["name_map"],
        )
        cell = (state["first_receipt"], state["receipt"])
        require(cell not in panels[key], "Duplicate receipt cell")
        panels[key][cell] = bool(correct)
    require(len(rows) == 64 and len(panels) == 16, "Wrong stratum inventory")
    require(
        all(set(cells) == {(0, 0), (0, 1), (1, 0), (1, 1)} for cells in panels.values()),
        "Incomplete panel",
    )
    for item in classes.values():
        require(item["rows"] == 32, "Wrong class denominator")
        item["recall"] = item["correct"] / item["rows"]
    return {
        "rows": 64,
        "classes": classes,
        "complete_hard_or_easy_panels": sum(all(cells.values()) for cells in panels.values()),
        "panels": 16,
    }


def audit(report, output):
    report, output = Path(report).resolve(), Path(output).resolve()
    require(not output.exists(), "Output already exists")
    require(not output.is_relative_to(report), "Output must be outside immutable report")
    rows = []
    bindings = {}
    for model in ("llama", "qwen"):
        path = report / (model + "_raw_rows.json.gz")
        bindings[str(path)] = sha256(path)
        payload = json.loads(gzip.decompress(path.read_bytes()))
        require(
            payload["model_key"] == model and payload["development_only"] is True,
            "Wrong raw payload",
        )
        require(len(payload["rows"]) == 512, "Incomplete model")
        rows.extend(payload["rows"])
    require(len({(r["model_key"], r["attempt_id"]) for r in rows}) == 1024, "Duplicate attempt")
    scopes = []
    for model in ("llama", "qwen"):
        for candidate in ("T0", "T1"):
            for renderer in ("A", "B"):
                group = [
                    r
                    for r in rows
                    if (r["model_key"], r["candidate"], r["renderer"])
                    == (model, candidate, renderer)
                ]
                require(
                    len(group) == 128 and len({r["group_id"] for r in group}) == 8,
                    "Wrong scope inventory",
                )
                invalid = Counter()
                valid_wrong = 0
                for row in group:
                    prediction, reason = parse(row)
                    require(
                        row["parsed"]["valid"] == (prediction is not None)
                        and row["parsed"]["verdict"] == prediction,
                        "Saved parser mismatch",
                    )
                    invalid[reason] += int(reason is not None)
                    valid_wrong += int(prediction is not None and prediction != row["gold"])
                    state = row["state"]
                    expected_condition = (
                        "correction_easy"
                        if state["initial"] == state["update"]
                        else "correction_hard"
                    )
                    require(row["condition"] == expected_condition, "Wrong easy/hard label")
                    for arm, saved in row["latent"].items():
                        bits = [int(x > 0) for x in saved["factor_margins"]]
                        require(
                            len(bits) == 4
                            and bits == saved["factor_predictions"]
                            and verdict(bits) == saved["verdict"],
                            "Saved latent decision mismatch: " + arm,
                        )
                invalid.pop(None, None)
                primary, upper = {}, {}
                for condition in ("correction_easy", "correction_hard"):
                    subset = [r for r in group if r["condition"] == condition]
                    primary[condition] = metrics(subset)
                    upper[condition] = metrics(subset, optimistic=True)
                hard = [r for r in group if r["condition"] == "correction_hard"]
                mixed_hard = metrics(hard, latent=True)["complete_hard_or_easy_panels"]
                primary_accuracy = primary["correction_hard"][
                    "complete_hard_or_easy_panels"
                ] >= 12 and all(
                    c["correct"] >= 29 for m in primary.values() for c in m["classes"].values()
                )
                upper_accuracy = upper["correction_hard"][
                    "complete_hard_or_easy_panels"
                ] >= 12 and all(
                    c["correct"] >= 29 for m in upper.values() for c in m["classes"].values()
                )
                scopes.append(
                    {
                        "model": model,
                        "candidate": candidate,
                        "format": renderer,
                        "rows": 128,
                        "primary": primary,
                        "invalid": sum(invalid.values()),
                        "invalid_categories": dict(sorted(invalid.items())),
                        "valid_wrong": valid_wrong,
                        "Mixed512_source_hard_complete_panels": mixed_hard,
                        "source_eligible": mixed_hard >= 4,
                        "primary_behavior_gates_passed": primary_accuracy
                        and sum(invalid.values()) <= 2,
                        "optimistic_all_invalid_correct": upper,
                        "optimistic_accuracy_gates_possible": upper_accuracy,
                    }
                )
    # All raw-response reconstruction above precedes opening the saved summary.
    path = report / "summary.json"
    bindings[str(path)] = sha256(path)
    summary = json.loads(path.read_text())
    for scope in scopes:
        declared = summary["models"][scope["model"]][scope["candidate"]]["formats"][scope["format"]]
        require(
            declared["rows"] == 128 and declared["invalid"] == scope["invalid"],
            "Summary scope/invalid mismatch",
        )
        for condition, actual in scope["primary"].items():
            saved = declared["conditions"][condition]
            require(
                saved["rows"] == 64
                and saved["quartets"] == 16
                and saved["complete_quartets"] == actual["complete_hard_or_easy_panels"],
                "Summary panel mismatch",
            )
            require(
                saved["correct"] == sum(c["correct"] for c in actual["classes"].values()),
                "Summary correct mismatch",
            )
            require(
                saved["class_counts"] == {k: 32 for k in ("0", "1")}
                and saved["class_recalls"]
                == {k: c["recall"] for k, c in actual["classes"].items()},
                "Summary class mismatch",
            )
        require(
            declared["source_Mixed512_hard"]["complete_quartets"]
            == scope["Mixed512_source_hard_complete_panels"],
            "Summary source panel mismatch",
        )
        require(
            declared["behavior_gates_passed"] == scope["primary_behavior_gates_passed"]
            and declared["source_eligible"] == scope["source_eligible"],
            "Summary gate mismatch",
        )
    candidates = {}
    for candidate in ("T0", "T1"):
        ss = [s for s in scopes if s["candidate"] == candidate]
        behavior = all(s["primary_behavior_gates_passed"] for s in ss)
        source = all(s["source_eligible"] for s in ss)
        values = {
            "rows": 512,
            "invalid": sum(s["invalid"] for s in ss),
            "invalid_rate": sum(s["invalid"] for s in ss) / 512,
            "behavior_gates_passed": behavior,
            "source_eligible": source,
            "development_qualified": behavior and source,
            "minimum_hard_quartet_accuracy": min(
                s["primary"]["correction_hard"]["complete_hard_or_easy_panels"] / 16 for s in ss
            ),
            "minimum_stratum_class_recall": min(
                c["recall"]
                for s in ss
                for m in s["primary"].values()
                for c in m["classes"].values()
            ),
        }
        require(summary["candidates"][candidate] == values, "Candidate global aggregate mismatch")
        candidates[candidate] = {
            **values,
            "optimistic_accuracy_gates_possible_all_models_formats": all(
                s["optimistic_accuracy_gates_possible"] for s in ss
            ),
        }

    def rank(candidate):
        c = candidates[candidate]
        return (
            c["development_qualified"],
            c["minimum_hard_quartet_accuracy"],
            c["minimum_stratum_class_recall"],
            -c["invalid_rate"],
            candidate == "T0",
        )

    ranked = max(candidates, key=rank)
    selected = ranked if candidates[ranked]["development_qualified"] else None
    require(
        summary["ranked_candidate"] == ranked and summary["selected_candidate"] == selected,
        "Selection mismatch",
    )
    require(summary["development_qualified"] == (selected is not None), "Qualification mismatch")
    require(
        summary["eligible_to_prepare_fresh_qualification"] == (selected is not None)
        and summary["fresh_main_permitted"] is False
        and summary["fresh_main_results_available"] is False,
        "Fresh-study flag mismatch",
    )
    result = {
        "schema": "behavior-qualification-optimistic-upper-bound-v1",
        "status": "pass",
        "development_only": True,
        "raw_rows_reparsed": 1024,
        "scope_rows_checked": 8,
        "source": str(report),
        "input_sha256": bindings,
        "auditor_sha256": sha256(__file__),
        "production_functions_imported": False,
        "model_calls": 0,
        "classifier_fits": 0,
        "method": "Strict frozen EOS/final-line parser independently reconstructed. Hypothetical upper bound counts every invalid row correct and retains every valid wrong row as wrong; all class denominators and all receipt-panel cells retained. This is not reparsing, repair, candidate selection, or a change to primary invalid accounting. Optimistic accuracy gates omit the invalid-rate gate only in the hypothetical all-invalids-resolved scenario. Source eligibility remains unchanged.",
        "floors": {
            "per_format_rows": 128,
            "stratum_class_rows": 32,
            "minimum_stratum_class_correct": 29,
            "hard_panels": 16,
            "minimum_complete_hard_panels": 12,
            "maximum_primary_invalid": 2,
            "minimum_Mixed512_source_hard_panels": 4,
        },
        "scopes": scopes,
        "candidates": candidates,
        "ranked_candidate": ranked,
        "selected_candidate": selected,
        "development_qualified": selected is not None,
        "conclusion": "Neither candidate can meet all fixed behavioral accuracy gates even if every invalid response were corrected. Invalid responses alone cannot account for the common qualification failure. This does not identify their reasoning ability or establish inability under other elicitation procedures.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    receipt = audit(arguments.report, arguments.output)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "raw_rows_reparsed": receipt["raw_rows_reparsed"],
                "selected_candidate": receipt["selected_candidate"],
                "optimistic_common_behavior_possible": {
                    c: v["optimistic_accuracy_gates_possible_all_models_formats"]
                    for c, v in receipt["candidates"].items()
                },
            }
        )
    )
