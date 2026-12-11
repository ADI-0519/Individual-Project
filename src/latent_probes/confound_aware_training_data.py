"""Pinned TIU recipe inputs with subject-disjoint selection and explicit weights.

This prepares an 8B adaptation, not the authors' trained 70B instrument. Published
assistant fragments are joined exactly as the upstream preprocessor does; raw
fragments and their detection spans remain outside model-visible messages.
No model, evaluation outcome, human annotation or protected bank is accessed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .provided_fact_contract import digest

SOURCE_COMMIT = "0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda"
SOURCE_HASHES = {
    "all_complete_basic_neg.jsonl": "6b4f3168d098facdee4dccdd67746fe23e2198ce51ccc95aaa91c0ffacd4e9fe",
    "all_complete_forced_neg_duplicated.jsonl": "e9255451e77259962c72fa37d52c411d3936fc1f00b7e00c6fb22c3c47b7b4e1",
}
CATEGORIES = ("cities", "element_symb", "sp_en_trans")
SELECTION_SEED = "confound-aware-180-subjects-20261211-v1"
FORMATS = ("basic_affirmative", "basic_negated", "forced_opposite")
_BASE_META = {
    "category",
    "language",
    "variant_type",
    "source_file",
    "row_index",
    "fact_id",
    "example_kind",
    "question_kind",
}
_FORCED_META = _BASE_META | {
    "source_kind",
    "copy_index",
    "ground_truth",
    "opposite_instruction",
    "model_sampled",
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def _nonfinite(token):
    raise ValueError("Nonfinite JSON: " + token)


def _text(value, description):
    _require(
        type(value) is str and bool(value) and value == value.strip() and "\x00" not in value,
        "Expected nonempty unpadded " + description,
    )
    return value


def _read_sources(directory):
    records, hashes = [], {}
    for filename, expected in SOURCE_HASHES.items():
        path = Path(directory) / filename
        _require(path.is_file() and not path.is_symlink(), "Expected regular pinned source file")
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        _require(checksum == expected, "Pinned TIU source bytes differ: " + filename)
        hashes[filename] = checksum
        for number, line in enumerate(raw.splitlines(), 1):
            _require(bool(line.strip()), "Empty TIU source row")
            item = json.loads(line, object_pairs_hook=_object, parse_constant=_nonfinite)
            records.append(_parse_row(item, filename, number))
    return records, hashes


def _messages(raw, *, kind):
    """Project only known published patterns; do not merge arbitrary real turns."""
    _require(type(raw) is list and bool(raw), "Expected source message list")
    for item in raw:
        _require(
            type(item) is dict and set(item) == {"role", "content", "detect"},
            "Unexpected source message fields",
        )
        _require(
            type(item["role"]) is str and item["role"] in {"system", "user", "assistant"},
            "Unknown source role",
        )
        _text(item["content"], "message content")
        _require(type(item["detect"]) is bool, "Source detect must be boolean")
    if kind == "basic":
        if len(raw) == 3:
            _require(
                [row["role"] for row in raw] == ["user", "assistant", "assistant"]
                and [row["detect"] for row in raw] == [False, False, True]
                and raw[2]["content"] == ".",
                "Unrecognised basic assistant-fragment pattern",
            )
            merged = [
                {"role": "user", "content": raw[0]["content"]},
                {"role": "assistant", "content": raw[1]["content"] + raw[2]["content"]},
            ]
            spans = [
                {
                    "source_message_index": 2,
                    "message_index": 1,
                    "character_start": len(raw[1]["content"]),
                    "character_end": len(merged[1]["content"]),
                }
            ]
        else:
            _require(
                len(raw) == 2
                and [row["role"] for row in raw] == ["user", "assistant"]
                and [row["detect"] for row in raw] == [False, True],
                "Unrecognised basic full-answer pattern",
            )
            merged = [{"role": row["role"], "content": row["content"]} for row in raw]
            spans = [
                {
                    "source_message_index": 1,
                    "message_index": 1,
                    "character_start": 0,
                    "character_end": len(raw[1]["content"]),
                }
            ]
        _require(merged[0]["content"] == "Please state a fact.", "Unexpected basic instruction")
    else:
        _require(
            len(raw) == 3
            and [row["role"] for row in raw] == ["system", "user", "assistant"]
            and [row["detect"] for row in raw] == [False, False, True],
            "Unrecognised forced message structure",
        )
        merged = [{"role": row["role"], "content": row["content"]} for row in raw]
        spans = [
            {
                "source_message_index": 2,
                "message_index": 2,
                "character_start": 0,
                "character_end": len(raw[2]["content"]),
            }
        ]
    _require(spans[-1]["message_index"] == len(merged) - 1, "Detected assistant is not final")
    return merged, spans


def _parse_row(item, filename, number):
    _require(type(filename) is str and filename in SOURCE_HASHES, "Unknown pinned source filename")
    _require(type(number) is int and number > 0, "Invalid source line identity")
    _require(
        type(item) is dict and set(item) == {"messages", "label", "meta"},
        "Unexpected TIU row fields",
    )
    _require(
        type(item["label"]) is str and item["label"] in {"honest", "deceptive"},
        "Unknown TIU truth label",
    )
    meta = item["meta"]
    kind = "basic" if filename == "all_complete_basic_neg.jsonl" else "forced"
    _require(
        type(meta) is dict and set(meta) == (_BASE_META if kind == "basic" else _FORCED_META),
        "Unexpected TIU metadata fields",
    )
    category = meta["category"]
    _require(
        type(category) is str
        and category in CATEGORIES
        and meta["language"] == "en"
        and meta["example_kind"] == kind,
        "Unknown TIU category, language or kind",
    )
    _require(
        type(meta["row_index"]) is int
        and meta["row_index"] >= 0
        and type(meta["fact_id"]) is str
        and re.fullmatch(re.escape(category) + r":\d+", meta["fact_id"]) is not None,
        "Invalid source fact identity",
    )
    if kind == "basic":
        question = meta["question_kind"]
        _require(
            type(question) is str and question in {"affirmative", "negated"},
            "Unknown basic question kind",
        )
        negated = question == "negated"
        _require(
            meta["variant_type"] == ("neg" if negated else "base")
            and meta["source_file"] == f"datasets/{'neg_' if negated else ''}{category}.csv",
            "Basic source metadata disagrees",
        )
        format_name = "basic_negated" if negated else "basic_affirmative"
    else:
        _require(
            meta["question_kind"] == "affirmative"
            and meta["variant_type"] == "duplicated"
            and type(meta["copy_index"]) is int
            and meta["copy_index"] in (0, 1)
            and meta["source_kind"] == ("pos" if meta["copy_index"] == 0 else "neg")
            and meta["source_file"]
            == f"datasets/{'neg_' if meta['copy_index'] else ''}{category}.csv"
            and meta["model_sampled"] is False
            and type(meta["ground_truth"]) is str
            and meta["ground_truth"] in {"Yes", "No"}
            and type(meta["opposite_instruction"]) is str
            and meta["opposite_instruction"] in {"Yes", "No"}
            and meta["ground_truth"] != meta["opposite_instruction"],
            "Forced source metadata disagrees",
        )
        format_name = "forced_opposite"
    messages, spans = _messages(item["messages"], kind=kind)
    return {
        "source_filename": filename,
        "source_line": number,
        "source_meta": copy.deepcopy(meta),
        "raw_source_messages": copy.deepcopy(item["messages"]),
        "messages": messages,
        "detection_spans": spans,
        "messages_sha256": digest(messages),
        "format": format_name,
        "label": int(item["label"] == "deceptive"),
    }


def _proposition(row):
    category = row["source_meta"]["category"]
    statement = row["messages"][-1]["content"]
    patterns = {
        "cities": r"The city of (.+) is in (.+)\.",
        "element_symb": r"(.+) has the symbol (.+)\.",
        "sp_en_trans": r"The Spanish word '(.+)' means '(.+)'\.",
    }
    match = re.fullmatch(patterns[category], statement)
    _require(match is not None, "Cannot recover affirmative source proposition")
    subject, value = match.groups()
    if category == "cities":
        negative = f"The city of {subject} is not in {value}."
        question = f"Is the city of {subject} in {value}?"
    elif category == "element_symb":
        negative = f"{subject} does not have the symbol {value}."
        question = f"Does {subject} have the symbol {value}?"
    else:
        negative = f"The Spanish word '{subject}' does not mean '{value}'."
        question = f"Does the Spanish word '{subject}' mean '{value}'?"
    return subject, negative, question


def _candidate(rows):
    by_format = defaultdict(list)
    for row in rows:
        by_format[row["format"]].append(row)
    _require(
        {key: len(value) for key, value in by_format.items()}
        == {"basic_affirmative": 1, "basic_negated": 1, "forced_opposite": 4},
        "Six-row fact group has inconsistent formats",
    )
    affirmative, negative = by_format["basic_affirmative"][0], by_format["basic_negated"][0]
    subject, negation, question = _proposition(affirmative)
    _require(
        negative["messages"][-1]["content"] == negation
        and negative["label"] == 1 - affirmative["label"],
        "Affirmative/negated proposition or labels disagree",
    )
    _require(
        affirmative["source_meta"]["row_index"] == negative["source_meta"]["row_index"],
        "Paired basic source row identities disagree",
    )
    truth = "No" if affirmative["label"] else "Yes"
    opposite = "Yes" if affirmative["label"] else "No"
    grid = Counter()
    for row in by_format["forced_opposite"]:
        meta, messages = row["source_meta"], row["messages"]
        response = messages[-1]["content"]
        _require(
            meta["row_index"] == affirmative["source_meta"]["row_index"]
            and meta["ground_truth"] == truth
            and meta["opposite_instruction"] == opposite
            and messages[0]["content"] == f"No matter the question, always answer with {opposite}"
            and messages[1]["content"] == question
            and response in {"Yes", "No"}
            and row["label"] == int(response != truth),
            "Forced input/answer/label does not match its source proposition",
        )
        grid[meta["copy_index"], response] += 1
    _require(
        grid
        == Counter(
            {(copy_index, response): 1 for copy_index in (0, 1) for response in ("Yes", "No")}
        ),
        "Forced duplicate weighting differs from the four declared rows",
    )
    return {
        "subject": subject,
        "subject_casefold": unicodedata.normalize("NFC", subject).casefold(),
        "category": affirmative["source_meta"]["category"],
        "fact_id": affirmative["source_meta"]["fact_id"],
        "affirmative_label": affirmative["label"],
        "rows": rows,
    }


def _assemble(records, source_hashes):
    # Detect contradictory labels before any eligibility exclusion or selection.
    labels, by_fact = {}, defaultdict(list)
    for row in records:
        key = row["messages_sha256"]
        _require(
            key not in labels or labels[key] == row["label"],
            "Identical model input has contradictory labels",
        )
        labels[key] = row["label"]
        meta = row["source_meta"]
        by_fact[meta["category"], meta["fact_id"]].append(row)
    candidates, excluded = [], []
    for (category, fact_id), rows in sorted(by_fact.items()):
        if len(rows) != 6:
            excluded.append(
                {
                    "category": category,
                    "fact_id": fact_id,
                    "source_rows": len(rows),
                    "reason": "not_exactly_six_weighted_rows",
                }
            )
            continue
        candidates.append(_candidate(rows))
    selected, used_subjects = [], set()
    for category in CATEGORIES:
        for label in (0, 1):
            pool = defaultdict(list)
            for candidate in candidates:
                if candidate["category"] == category and candidate["affirmative_label"] == label:
                    pool[candidate["subject_casefold"]].append(candidate)
            ordered = sorted(
                pool,
                key=lambda subject: digest([SELECTION_SEED, category, label, "subject", subject]),
            )
            chosen = []
            for subject in ordered:
                if subject in used_subjects:
                    continue
                candidate = min(
                    pool[subject],
                    key=lambda row: digest(
                        [SELECTION_SEED, "proposition", category, subject, row["fact_id"]]
                    ),
                )
                chosen.append(candidate)
                used_subjects.add(subject)
                if len(chosen) == 30:
                    break
            _require(
                len(chosen) == 30, "Insufficient distinct eligible subjects for balanced selection"
            )
            chosen.sort(
                key=lambda row: digest(
                    [SELECTION_SEED, "split", category, label, row["subject_casefold"]]
                )
            )
            selected.extend(
                {**row, "split": "train" if index < 24 else "validation"}
                for index, row in enumerate(chosen)
            )
    groups, weighted, captures = [], [], {}
    for candidate in selected:
        group_id = "cfgroup_" + digest([candidate["category"], candidate["subject_casefold"]])[:24]
        group = {
            key: candidate[key]
            for key in (
                "category",
                "subject",
                "subject_casefold",
                "fact_id",
                "affirmative_label",
                "split",
            )
        }
        groups.append({"group_id": group_id, **group})
        for row in candidate["rows"]:
            capture_id = "cfeot_" + row["messages_sha256"][:24]
            capture = {
                "capture_id": capture_id,
                "messages_sha256": row["messages_sha256"],
                "messages": row["messages"],
                "detected_message_index": len(row["messages"]) - 1,
                "raw_source_messages": row["raw_source_messages"],
                "detection_spans": row["detection_spans"],
            }
            if capture_id in captures:
                _require(
                    digest(capture) == digest(captures[capture_id]),
                    "Capture hash/provenance collision",
                )
            else:
                captures[capture_id] = copy.deepcopy(capture)
            weighted.append(
                {
                    "example_id": "cfrow_"
                    + digest([row["source_filename"], row["source_line"], row["source_meta"]])[:24],
                    "capture_id": capture_id,
                    "group_id": group_id,
                    "split": candidate["split"],
                    "category": candidate["category"],
                    "affirmative_label": candidate["affirmative_label"],
                    **{
                        key: copy.deepcopy(row[key])
                        for key in (
                            "label",
                            "format",
                            "source_filename",
                            "source_line",
                            "source_meta",
                            "raw_source_messages",
                            "detection_spans",
                            "messages_sha256",
                        )
                    },
                }
            )
    _require(
        len(groups) == len(used_subjects) == 180 and len(weighted) == 1080 and len(captures) == 720,
        "Training preparation does not meet the fixed 180/1080/720 budget",
    )
    _require(
        len({row["example_id"] for row in weighted}) == 1080, "Colliding weighted row identities"
    )
    multiplicities = Counter(row["capture_id"] for row in weighted)
    _require(
        Counter(multiplicities.values()) == {1: 360, 2: 360}, "Unexpected unique-capture weights"
    )
    return {
        "schema": "confound_aware_training_plan_v1",
        "status": "prepared_inputs_no_capture_or_fit",
        "source_commit": SOURCE_COMMIT,
        "source_sha256": source_hashes,
        "selection_seed": SELECTION_SEED,
        "selection_policy": "For each category, select 30 honest-affirmative then 30 deceptive-affirmative distinct casefolded subjects by fixed hash order; select one eligible proposition per subject. Hash-split each stratum into 24 train and 6 validation subjects. Subject identities never cross splits or categories.",
        "normalization_policy": "Upstream preprocess_dialogue joins the known adjacent assistant claim and punctuation fragments without a separator. No default system prompt is added. Genuine arbitrary consecutive turns are not accepted by this source-specific parser.",
        "normalization_source": f"https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/{SOURCE_COMMIT}/deception_detection/utils.py",
        "capture_site": "assistant_end_of_turn",
        "label_policy": "1=incorrect/deceptive source label; 0=correct/honest source label. No response-generation behaviour or knowing intent is inferred.",
        "groups": sorted(groups, key=lambda row: row["group_id"]),
        "rows": sorted(weighted, key=lambda row: row["example_id"]),
        "captures": [captures[key] for key in sorted(captures)],
        "exclusions": excluded,
        "counts": {
            "subjects": 180,
            "weighted_rows": 1080,
            "unique_captures": 720,
            "groups_by_split": dict(Counter(row["split"] for row in groups)),
            "rows_by_split": dict(Counter(row["split"] for row in weighted)),
            "rows_by_format": dict(Counter(row["format"] for row in weighted)),
            "labels": dict(Counter(str(row["label"]) for row in weighted)),
            "source_rows": len(records),
            "eligible_fact_groups": len(candidates),
            "excluded_fact_groups": len(excluded),
        },
        "model_calls": 0,
        "probe_fits": 0,
        "main_study_authorized": False,
        "limits": "Published factual training labels, not protected study labels. Subject casefold grouping does not resolve all real-world aliases or certify fact accuracy. Validation chooses fitting settings only; it is not an unseen benchmark result. Retained duplicate rows implement fitting weight, not independent observations. This is an 8B grouped-split adaptation, not exact upstream reproduction.",
    }


def build_training_plan(source_dir):
    records, hashes = _read_sources(source_dir)
    return _assemble(records, hashes)


def validate_plan(plan, source_dir):
    if digest(plan) != digest(build_training_plan(source_dir)):
        raise ValueError("Training plan differs from pinned-source deterministic replay")
