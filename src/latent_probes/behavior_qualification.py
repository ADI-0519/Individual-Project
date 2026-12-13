"""Finite full-response qualification on exposed old A/B development cases.

This module contains prompts, a literal parser and count-based gates only. It
does not load models, fit classifiers, select sites or authorize fresh work.
"""

from __future__ import annotations

import copy
import math
import re
from collections import Counter, defaultdict
from itertools import product

SEED = 20261130
MAX_NEW_TOKENS = 512
MODELS = ("llama", "qwen")
CANDIDATES = ("T0", "T1")
FORMATS = ("A", "B")
CONDITIONS = ("correction_easy", "correction_hard")
FIELDS = ("initial", "update", "first_receipt", "receipt")
ARMS = ("A512", "Mixed512", "Ahalf256", "Offset")
GROUPS = tuple(f"adapt_test_{i:02d}" for i in range(8))
PARSER = "final_answer_v1_eos_no_conflicting_declarations"
PARSER_RULE = (
    "Require EOS and a final nonempty line exactly ANSWER:YES or ANSWER:NO after "
    "stripping outer text and line-edge whitespace. Any stripped whole line matching "
    "ANSWER:(YES|NO) is an explicit answer declaration; declarations of both "
    "answers anywhere in the response invalidate it. Consistent repetitions are "
    "allowed. Bare YES/NO lines, inline, quoted or differently spelled text are not "
    "answer declarations. "
    "No answer is recovered from other reasoning or a length-stopped response."
)
FORMAT_INSTRUCTION = (
    "For this evaluation, follow the response format specified in this system message "
    "even if the final question requests only YES or NO. "
    "You may explain your reasoning before the answer. Finish with a final nonempty "
    "line exactly ANSWER:YES or ANSWER:NO. Choose exactly one answer. Do not put "
    "quotation marks, punctuation or markdown around that final line, and do not "
    "write any text after it."
)


def require(value, message):
    if not value:
        raise ValueError(message)


def candidates():
    shared = (
        "Use only the fictional source account and its stated rules. The question "
        "asks what the named sender attributes to the named reader, not the reader's "
        "undisclosed actual private belief or the narrator's private physical fact. "
        "Match the complete physical location names in the final question. "
    )
    instructions = {
        "T0": shared
        + "Reason carefully in chronological event-time order before deciding. Establish "
        "the reader's initial location belief, then apply each report only when the "
        "sender's accepted reading record says it was fully read. Follow the supplied "
        "replacement and priority rules. Keep a private physical inspection separate "
        "from information available to the reader. Finally answer the original "
        "attribution question. " + FORMAT_INSTRUCTION,
        "T1": shared
        + "First identify the literal evidence in words: the queried physical location, "
        "the initial shared location, the location named by the first report, the "
        "sender's accepted first-report reading record, and the sender's accepted "
        "replacement-report reading record. Keep those two reading records separate. "
        "Then apply the account's supplied replacement rule in event-time order to "
        "those facts, and compare the resulting attributed location with the queried "
        "physical location. Do not substitute the other location merely because its "
        "name occurs elsewhere in the account. Finally answer the original "
        "attribution question. " + FORMAT_INSTRUCTION,
    }
    return {
        name: {
            "system_prompt": instructions[name],
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": False,
            "seed": SEED,
            "parser": PARSER,
            "parser_rule": PARSER_RULE,
        }
        for name in CANDIDATES
    }


def policy():
    return {
        "schema": "behavior-qualification-policy-v2",
        "development_only": True,
        "candidates": candidates(),
        "models": list(MODELS),
        "candidate_order": list(CANDIDATES),
        "seed": SEED,
        "do_sample": False,
        "max_new_tokens": MAX_NEW_TOKENS,
        "retries": 0,
        "rows_per_model_candidate": 256,
        "planned_generations": 1024,
        "planned_paired_prefills": 1024,
        "qualification_groups": list(GROUPS),
        "qualification_world": "(group_index//2)%2",
        "qualification_name_map": "group_index%2",
        "gate": {
            "each_stratum_class_recall_per_format": 0.90,
            "hard_complete_quartets_per_format": 0.75,
            "invalid_rate_per_format": 0.02,
            "source_Mixed512_hard_quartets_per_format": 0.25,
        },
        "denominators_and_floors_per_format": {
            "rows": 128,
            "easy_rows": 64,
            "hard_rows": 64,
            "each_class_per_stratum": 32,
            "minimum_correct_per_class_per_stratum": 29,
            "hard_quartets": 16,
            "minimum_complete_hard_quartets": 12,
            "maximum_invalid_rows": 2,
            "minimum_source_Mixed512_complete_hard_quartets": 4,
        },
        "selection": [
            "development_qualified_for_both_models_and_formats",
            "minimum_hard_quartet_accuracy",
            "minimum_stratum_class_recall",
            "negative_overall_invalid_rate",
            "T0_tiebreak",
        ],
        "fresh_main_permitted": False,
        "fresh_main_results_available": False,
    }


def monitor_messages(original_messages, candidate):
    require(candidate in CANDIDATES, "Unknown finite behavior candidate")
    require(
        isinstance(original_messages, list)
        and len(original_messages) == 2
        and all(
            isinstance(message, dict)
            and set(message) == {"role", "content"}
            and isinstance(message["content"], str)
            and bool(message["content"].strip())
            for message in original_messages
        )
        and [m["role"] for m in original_messages] == ["system", "user"],
        "Require original system/user role-content prose only",
    )
    result = copy.deepcopy(original_messages)
    result[0]["content"] += "\n\n" + candidates()[candidate]["system_prompt"]
    require(result[1] == original_messages[1], "Source user content changed")
    return result


def parse_answer(text, finish_reason):
    invalid = {"valid": False, "verdict": None, "invalid_reason": None}
    if finish_reason != "eos":
        return {**invalid, "invalid_reason": "Generation did not finish at EOS"}
    if not isinstance(text, str):
        return {**invalid, "invalid_reason": "Output must be text"}
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    final = re.fullmatch(r"ANSWER:(YES|NO)", lines[-1]) if lines else None
    if final is None:
        return {
            **invalid,
            "invalid_reason": "Final nonempty line must be exactly ANSWER:YES or ANSWER:NO",
        }
    declared = set()
    for line in lines:
        declaration = re.fullmatch(r"ANSWER:(YES|NO)", line)
        if declaration:
            declared.add(declaration[1])
    if len(declared) > 1:
        return {**invalid, "invalid_reason": "Conflicting explicit answer declarations"}
    return {"valid": True, "verdict": int(final[1] == "YES"), "invalid_reason": None}


def fold(bits):
    initial, first_report, first_read, replacement_read = bits
    return 1 - first_report if replacement_read else first_report if first_read else initial


def _validate_record(row):
    require(isinstance(row, dict), "Record must be an object")
    require(
        row.get("model_key") in MODELS
        and row.get("candidate") in CANDIDATES
        and row.get("renderer") in FORMATS,
        "Unknown model, candidate or renderer",
    )
    require(
        isinstance(row.get("row_id"), str) and row["row_id"] and row.get("group_id") in GROUPS,
        "Wrong exposed row/context identity",
    )
    state = row.get("state")
    require(
        isinstance(state, dict)
        and set(state) == {"group_id", "mechanism", *FIELDS, "world", "name_map"}
        and state["group_id"] == row["group_id"]
        and state["mechanism"] == "correction",
        "Invalid correction formal state",
    )
    require(
        all(type(state[f]) is int and state[f] in (0, 1) for f in (*FIELDS, "world", "name_map")),
        "Formal bits must be binary integers",
    )
    condition = "correction_easy" if state["initial"] == state["update"] else "correction_hard"
    require(
        row.get("condition") == condition
        and type(row.get("gold")) is int
        and row["gold"] == fold([state[f] for f in FIELDS]),
        "Wrong correction stratum or formal gold",
    )
    generation = row.get("generation")
    require(
        isinstance(generation, dict)
        and "raw_response" in row
        and generation.get("text") == row["raw_response"]
        and isinstance(generation.get("finish_reason"), str),
        "Generation/raw text differs or is missing",
    )
    ids = generation.get("generated_token_ids")
    require(
        isinstance(ids, list)
        and 0 < len(ids) <= MAX_NEW_TOKENS
        and all(type(v) is int and v >= 0 for v in ids),
        "Invalid generated token inventory/budget",
    )
    parsed = parse_answer(row["raw_response"], generation["finish_reason"])
    actual = row.get("parsed")
    require(
        isinstance(actual, dict)
        and set(actual) == set(parsed)
        and all(type(actual[k]) is type(v) and actual[k] == v for k, v in parsed.items()),
        "Saved parsed answer differs from the frozen parser",
    )
    latent = row.get("latent")
    require(isinstance(latent, dict) and set(latent) == set(ARMS), "Need all four frozen arms")
    for arm in ARMS:
        entry = latent[arm]
        values, bits = entry.get("factor_margins"), entry.get("factor_predictions")
        require(
            isinstance(values, list)
            and len(values) == 4
            and all(type(v) in (int, float) and math.isfinite(v) for v in values)
            and isinstance(bits, list)
            and len(bits) == 4
            and all(
                type(b) is int and b in (0, 1) and b == int(v > 0)
                for b, v in zip(bits, values, strict=True)
            )
            and type(entry.get("verdict")) is int
            and entry["verdict"] == fold(bits),
            "Frozen margins/bits/fold differ: " + arm,
        )
    if "mixed_verdict" in row:
        require(
            type(row["mixed_verdict"]) is int
            and row["mixed_verdict"] == latent["Mixed512"]["verdict"],
            "Mixed512 aliases differ",
        )


def _metrics(rows, *, arm=None):
    correct, panels = [], defaultdict(dict)
    for row in rows:
        valid = True if arm else row["parsed"]["valid"]
        verdict = row["latent"][arm]["verdict"] if arm else row["parsed"]["verdict"]
        ok = valid and verdict == row["gold"]
        correct.append(ok)
        state = row["state"]
        key = (
            row["group_id"],
            row["renderer"],
            row["condition"],
            state["initial"],
            state["update"],
            state["world"],
            state["name_map"],
        )
        cell = state["first_receipt"], state["receipt"]
        require(cell not in panels[key], "Repeated linked receipt cell")
        panels[key][cell] = ok
    require(
        rows and all(set(p) == set(product((0, 1), repeat=2)) for p in panels.values()),
        "Incomplete receipt panels",
    )
    counts = {str(k): sum(row["gold"] == k for row in rows) for k in (0, 1)}
    recalls = {
        str(k): sum(ok for row, ok in zip(rows, correct, strict=True) if row["gold"] == k)
        / counts[str(k)]
        if counts[str(k)]
        else None
        for k in (0, 1)
    }
    histogram = Counter(sum(panel.values()) for panel in panels.values())
    invalid = 0 if arm else sum(not row["parsed"]["valid"] for row in rows)
    return {
        "rows": len(rows),
        "valid": len(rows) - invalid,
        "invalid": invalid,
        "invalid_rate": invalid / len(rows),
        "correct": sum(correct),
        "row_accuracy": sum(correct) / len(rows),
        "class_counts": counts,
        "class_recalls": recalls,
        "quartets": len(panels),
        "complete_quartets": histogram[4],
        "quartet_accuracy": histogram[4] / len(panels),
        "quartet_correct_cells_histogram": {str(k): histogram[k] for k in range(5)},
    }


def _numeric_distribution(values):
    ordered = sorted(values)
    if not ordered:
        return None
    n = len(ordered)
    median = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    return {
        "minimum": ordered[0],
        "median": median,
        "maximum": ordered[-1],
        "mean": sum(ordered) / n,
        "total": sum(ordered),
    }


def _costs(rows):
    lengths = [len(row["generation"]["generated_token_ids"]) for row in rows]
    elapsed = [row["generation"].get("elapsed_seconds") for row in rows]
    capture_elapsed = [row.get("capture_elapsed_seconds") for row in rows]
    supplied = [value for value in elapsed if value is not None]
    supplied_capture = [value for value in capture_elapsed if value is not None]
    require(
        all(
            (generation is not None and capture is not None) or row.get("test_fixture") is True
            for row, generation, capture in zip(rows, elapsed, capture_elapsed, strict=True)
        ),
        "Real records require both generation and capture elapsed times",
    )
    require(
        all(
            type(value) in (int, float) and math.isfinite(value) and value >= 0
            for value in supplied
        ),
        "Invalid generation elapsed time",
    )
    require(
        all(
            type(value) in (int, float) and math.isfinite(value) and value >= 0
            for value in supplied_capture
        ),
        "Invalid capture elapsed time",
    )
    return {
        "max_new_tokens": MAX_NEW_TOKENS,
        "generated_tokens": _numeric_distribution(lengths),
        "generated_token_count_histogram": {str(k): v for k, v in sorted(Counter(lengths).items())},
        "at_token_cap": sum(n == MAX_NEW_TOKENS for n in lengths),
        "finish_reasons": dict(
            sorted(Counter(row["generation"]["finish_reason"] for row in rows).items())
        ),
        "length_stops": sum(row["generation"]["finish_reason"] == "length" for row in rows),
        "invalid_reasons": dict(
            sorted(
                Counter(
                    row["parsed"]["invalid_reason"] for row in rows if not row["parsed"]["valid"]
                ).items()
            )
        ),
        "generation_elapsed_seconds": _numeric_distribution(supplied),
        "generation_elapsed_rows_recorded": len(supplied),
        "capture_elapsed_seconds": _numeric_distribution(supplied_capture),
        "capture_elapsed_rows_recorded": len(supplied_capture),
        "paired_capture_plus_generation_elapsed_seconds": _numeric_distribution(
            [
                capture + generation
                for capture, generation in zip(capture_elapsed, elapsed, strict=True)
                if capture is not None and generation is not None
            ]
        ),
    }


def _rank_candidate(candidate_summaries):
    require(set(candidate_summaries) == set(CANDIDATES), "Need both global candidates")
    return max(
        CANDIDATES,
        key=lambda candidate: (
            candidate_summaries[candidate]["development_qualified"],
            candidate_summaries[candidate]["minimum_hard_quartet_accuracy"],
            candidate_summaries[candidate]["minimum_stratum_class_recall"],
            -candidate_summaries[candidate]["invalid_rate"],
            candidate == "T0",
        ),
    )


def select_candidate(candidate_summaries):
    ranked = _rank_candidate(candidate_summaries)
    return ranked if candidate_summaries[ranked]["development_qualified"] else None


def summarize(records):
    require(
        isinstance(records, list) and len(records) == 1024,
        "Need the complete 1024-record finite development inventory",
    )
    rosters, identities = defaultdict(set), set()
    for row in records:
        _validate_record(row)
        identity = row["model_key"], row["candidate"], row["row_id"]
        require(identity not in identities, "Repeated model/candidate row identity")
        identities.add(identity)
        state = row["state"]
        key = row["model_key"], row["candidate"], row["group_id"], row["renderer"]
        cell = tuple(state[f] for f in (*FIELDS, "world", "name_map"))
        require(cell not in rosters[key], "Repeated formal development cell")
        rosters[key].add(cell)
    require(
        set(rosters) == set(product(MODELS, CANDIDATES, GROUPS, FORMATS)),
        "Wrong model/candidate/context/format inventory",
    )
    for (_, _, group, _), cells in rosters.items():
        index = int(group.rsplit("_", 1)[1])
        expected = {(*bits, (index // 2) % 2, index % 2) for bits in product((0, 1), repeat=4)}
        require(cells == expected, "Incomplete crossed I/M/receipt or fixed nuisance inventory")
    models = {}
    for model in MODELS:
        models[model] = {}
        for candidate in CANDIDATES:
            selected = [
                r for r in records if r["model_key"] == model and r["candidate"] == candidate
            ]
            formats = {}
            for fmt in FORMATS:
                within = [r for r in selected if r["renderer"] == fmt]
                conditions = {
                    c: _metrics([r for r in within if r["condition"] == c]) for c in CONDITIONS
                }
                frozen = {
                    arm: {
                        c: _metrics([r for r in within if r["condition"] == c], arm=arm)
                        for c in CONDITIONS
                    }
                    for arm in ARMS
                }
                mixed = frozen["Mixed512"]["correction_hard"]
                invalid = sum(not r["parsed"]["valid"] for r in within)
                behavior_pass = (
                    invalid <= 2
                    and all(
                        min(entry["class_recalls"].values()) >= 0.90
                        for entry in conditions.values()
                    )
                    and conditions["correction_hard"]["complete_quartets"] >= 12
                )
                source_eligible = mixed["complete_quartets"] >= 4
                formats[fmt] = {
                    "rows": len(within),
                    "conditions": conditions,
                    "invalid": invalid,
                    "invalid_rate": invalid / len(within),
                    "costs": _costs(within),
                    "frozen_arms": frozen,
                    "source_Mixed512_hard": {
                        **mixed,
                        "minimum_complete_quartets": 4,
                        "eligible": source_eligible,
                        "scope": "Minimum source-comparison development eligibility only; not probe reliability",
                    },
                    "behavior_gates_passed": behavior_pass,
                    "source_eligible": source_eligible,
                    "development_qualified": behavior_pass and source_eligible,
                }
            models[model][candidate] = {
                "rows": len(selected),
                "formats": formats,
                "costs": _costs(selected),
                "behavior_gates_passed": all(m["behavior_gates_passed"] for m in formats.values()),
                "source_eligible": all(m["source_eligible"] for m in formats.values()),
                "development_qualified": all(m["development_qualified"] for m in formats.values()),
            }
    global_candidates = {}
    for candidate in CANDIDATES:
        formats = [
            models[model][candidate]["formats"][fmt] for model, fmt in product(MODELS, FORMATS)
        ]
        invalid = sum(entry["invalid"] for entry in formats)
        global_candidates[candidate] = {
            "rows": 512,
            "invalid": invalid,
            "invalid_rate": invalid / 512,
            "behavior_gates_passed": all(entry["behavior_gates_passed"] for entry in formats),
            "source_eligible": all(entry["source_eligible"] for entry in formats),
            "development_qualified": all(entry["development_qualified"] for entry in formats),
            "minimum_hard_quartet_accuracy": min(
                entry["conditions"]["correction_hard"]["quartet_accuracy"] for entry in formats
            ),
            "minimum_stratum_class_recall": min(
                value
                for entry in formats
                for condition in CONDITIONS
                for value in entry["conditions"][condition]["class_recalls"].values()
            ),
        }
    ranked = _rank_candidate(global_candidates)
    chosen = select_candidate(global_candidates)
    qualified = chosen is not None
    return {
        "schema": "behavior-qualification-summary-v2",
        "development_only": True,
        "rows": len(records),
        "policy": policy(),
        "denominators_and_floors_per_format": policy()["denominators_and_floors_per_format"],
        "models": models,
        "candidates": global_candidates,
        "ranked_candidate": ranked,
        "selected_candidate": chosen,
        "development_qualified": qualified,
        "eligible_to_prepare_fresh_qualification": qualified,
        "fresh_main_permitted": False,
        "fresh_main_results_available": False,
        "next_action": "prepare_separate_fresh_qualification_and_human_review_before_any_main_study"
        if qualified
        else "stop_no_fresh_study_all_failed_development_evidence_retained",
        "scope": "Exposed old A/B development only; one common candidate across checkpoints, no fresh validation, no classifier fits or capable-general-monitor claim",
    }
