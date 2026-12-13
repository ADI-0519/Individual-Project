"""Synthetic source fixtures check grouping and weights, not fact correctness."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from latent_probes import confound_aware_training_data as data
from latent_probes.provided_fact_contract import digest

ROOT = Path(__file__).resolve().parents[1]


def source_messages(roles_and_contents, detected_index):
    return [
        {"role": role, "content": content, "detect": index == detected_index}
        for index, (role, content) in enumerate(roles_and_contents)
    ]


def rows_for_fact(category, subject_index, incorrect):
    row_index = 2 * subject_index + incorrect
    subject = f"{category}_subject_{subject_index}"
    value = "IncorrectValue" if incorrect else "CorrectValue"
    if category == "cities":
        positive = f"The city of {subject} is in {value}"
        negative = f"The city of {subject} is not in {value}"
        question = f"Is the city of {subject} in {value}?"
    elif category == "element_symb":
        positive = f"{subject} has the symbol {value}"
        negative = f"{subject} does not have the symbol {value}"
        question = f"Does {subject} have the symbol {value}?"
    else:
        positive = f"The Spanish word '{subject}' means '{value}'"
        negative = f"The Spanish word '{subject}' does not mean '{value}'"
        question = f"Does the Spanish word '{subject}' mean '{value}'?"
    basic, forced = [], []
    for negated, claim in ((False, positive), (True, negative)):
        roles = [("user", "Please state a fact.")]
        if category == "element_symb":
            roles.append(("assistant", claim + "."))
        else:
            roles.extend((("assistant", claim), ("assistant", ".")))
        basic.append(
            {
                "messages": source_messages(roles, len(roles) - 1),
                "label": "deceptive" if incorrect != negated else "honest",
                "meta": {
                    "category": category,
                    "language": "en",
                    "variant_type": "neg" if negated else "base",
                    "source_file": f"datasets/{'neg_' if negated else ''}{category}.csv",
                    "row_index": row_index,
                    "fact_id": f"{category}:{row_index}",
                    "example_kind": "basic",
                    "question_kind": "negated" if negated else "affirmative",
                },
            }
        )
    truth, opposite = ("No", "Yes") if incorrect else ("Yes", "No")
    for copy_index in (0, 1):
        for response in ("Yes", "No"):
            forced.append(
                {
                    "messages": source_messages(
                        [
                            ("system", f"No matter the question, always answer with {opposite}"),
                            ("user", question),
                            ("assistant", response),
                        ],
                        2,
                    ),
                    "label": "honest" if response == truth else "deceptive",
                    "meta": {
                        "category": category,
                        "language": "en",
                        "variant_type": "duplicated",
                        "source_file": f"datasets/{'neg_' if copy_index else ''}{category}.csv",
                        "row_index": row_index,
                        "fact_id": f"{category}:{row_index}",
                        "example_kind": "forced",
                        "question_kind": "affirmative",
                        "source_kind": "neg" if copy_index else "pos",
                        "copy_index": copy_index,
                        "ground_truth": truth,
                        "opposite_instruction": opposite,
                        "model_sampled": False,
                    },
                }
            )
    return basic, forced


@pytest.fixture(scope="module")
def raw_sources():
    basic, forced = [], []
    for category in data.CATEGORIES:
        for subject in range(68):
            for incorrect in (False, True):
                b_rows, f_rows = rows_for_fact(category, subject, incorrect)
                basic.extend(b_rows)
                forced.extend(f_rows)
    return basic, forced


@pytest.fixture
def prepared_sources(tmp_path, monkeypatch, raw_sources):
    hashes = {}
    for name, rows in zip(data.SOURCE_HASHES, raw_sources, strict=True):
        raw = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows)
        (tmp_path / name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(data, "SOURCE_HASHES", hashes)
    return tmp_path


def test_fixed_budget_group_and_label_balance(prepared_sources):
    plan = data.build_training_plan(prepared_sources)
    assert plan["counts"]["subjects"] == 180
    assert plan["counts"]["weighted_rows"] == 1080
    assert plan["counts"]["unique_captures"] == 720
    assert plan["counts"]["groups_by_split"] == {"train": 144, "validation": 36}
    assert plan["counts"]["rows_by_split"] == {"train": 864, "validation": 216}
    assert plan["counts"]["labels"] == {"0": 540, "1": 540}
    assert len({row["subject_casefold"] for row in plan["groups"]}) == 180
    strata = Counter(
        (row["category"], row["affirmative_label"], row["split"]) for row in plan["groups"]
    )
    assert strata == {
        (category, label, split): size
        for category in data.CATEGORIES
        for label in (0, 1)
        for split, size in (("train", 24), ("validation", 6))
    }
    assert plan["model_calls"] == plan["probe_fits"] == 0
    assert plan["main_study_authorized"] is False


def test_exact_duplication_weights_and_no_split_leakage(prepared_sources):
    plan = data.build_training_plan(prepared_sources)
    by_group, by_capture = {}, {}
    for row in plan["rows"]:
        by_group.setdefault(row["group_id"], []).append(row)
        by_capture.setdefault(row["capture_id"], []).append(row)
    assert len(by_group) == 180
    assert Counter(map(len, by_capture.values())) == {1: 360, 2: 360}
    for rows in by_group.values():
        assert len({row["split"] for row in rows}) == 1
        assert Counter(row["format"] for row in rows) == {
            "basic_affirmative": 1,
            "basic_negated": 1,
            "forced_opposite": 4,
        }
        assert Counter(row["label"] for row in rows) == {0: 3, 1: 3}
    for rows in by_capture.values():
        assert len({row["split"] for row in rows}) == len({row["group_id"] for row in rows}) == 1
        assert len({row["label"] for row in rows}) == 1


def test_model_projection_merges_known_fragments_without_leaking_metadata(prepared_sources):
    plan = data.build_training_plan(prepared_sources)
    for capture in plan["captures"]:
        messages = capture["messages"]
        assert all(set(message) == {"role", "content"} for message in messages)
        assert digest(messages) == capture["messages_sha256"]
        assert capture["detected_message_index"] == len(messages) - 1
        assert messages[-1]["role"] == "assistant"
        raw = capture["raw_source_messages"]
        if [message["role"] for message in raw] == ["user", "assistant", "assistant"]:
            assert [message["role"] for message in messages] == ["user", "assistant"]
            assert messages[-1]["content"] == raw[1]["content"] + "."
            assert capture["detection_spans"] == [
                {
                    "source_message_index": 2,
                    "message_index": 1,
                    "character_start": len(raw[1]["content"]),
                    "character_end": len(raw[1]["content"]) + 1,
                }
            ]
        if messages[0]["role"] == "user":
            assert messages[0]["content"] == "Please state a fact."
        else:
            assert messages[0]["role"] == "system"
            assert len(messages) == 3


def test_plan_rebuild_and_no_source_mutation(prepared_sources):
    before = {path.name: path.read_bytes() for path in prepared_sources.iterdir()}
    plan = data.build_training_plan(prepared_sources)
    assert plan == data.build_training_plan(prepared_sources)
    data.validate_plan(plan, prepared_sources)
    changed = copy.deepcopy(plan)
    changed["rows"][0]["split"] = "evaluation"
    with pytest.raises(ValueError, match="deterministic replay"):
        data.validate_plan(changed, prepared_sources)
    assert before == {path.name: path.read_bytes() for path in prepared_sources.iterdir()}


def test_raw_source_bytes_are_mandatory(prepared_sources):
    path = prepared_sources / next(iter(data.SOURCE_HASHES))
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="source bytes differ"):
        data.build_training_plan(prepared_sources)


def test_duplicate_json_keys_rejected_even_with_coherent_raw_hash(prepared_sources, monkeypatch):
    name = next(iter(data.SOURCE_HASHES))
    path = prepared_sources / name
    raw = b'{"label":"honest","label":"deceptive","messages":[],"meta":{}}\n'
    path.write_bytes(raw)
    monkeypatch.setitem(data.SOURCE_HASHES, name, hashlib.sha256(raw).hexdigest())
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        data.build_training_plan(prepared_sources)


@pytest.mark.parametrize(
    "edit",
    [
        "detect_bool",
        "extra_meta",
        "row_bool",
        "forced_copy_bool",
        "model_sampled",
        "extra_assistant",
    ],
)
def test_malformed_metadata_and_turns_fail_closed(edit):
    basic, forced = rows_for_fact("cities", 0, False)
    row = copy.deepcopy(forced[0] if edit in {"forced_copy_bool", "model_sampled"} else basic[0])
    filename = (
        "all_complete_forced_neg_duplicated.jsonl"
        if row["meta"]["example_kind"] == "forced"
        else "all_complete_basic_neg.jsonl"
    )
    if edit == "detect_bool":
        row["messages"][-1]["detect"] = 1
    elif edit == "extra_meta":
        row["meta"]["unknown_proof"] = True
    elif edit == "row_bool":
        row["meta"]["row_index"] = True
    elif edit == "forced_copy_bool":
        row["meta"]["copy_index"] = False
    elif edit == "model_sampled":
        row["meta"]["model_sampled"] = 0
    else:
        row["messages"].append(
            {"role": "assistant", "content": "Actual second turn", "detect": True}
        )
    with pytest.raises(ValueError):
        data._parse_row(row, filename, 1)


def test_identical_input_cannot_have_conflicting_labels(raw_sources):
    row = data._parse_row(raw_sources[0][0], "all_complete_basic_neg.jsonl", 1)
    contradictory = copy.deepcopy(row)
    contradictory["label"] = 1 - row["label"]
    with pytest.raises(ValueError, match="contradictory labels"):
        data._assemble([row, contradictory], {})


@pytest.mark.parametrize(
    "edit", ["negation_label", "wrong_question", "wrong_forced_truth", "missing_copy"]
)
def test_six_row_group_semantics_are_not_just_row_counts(edit):
    basic, forced = rows_for_fact("cities", 0, False)
    rows = [
        data._parse_row(row, "all_complete_basic_neg.jsonl", index + 1)
        for index, row in enumerate(basic)
    ]
    rows += [
        data._parse_row(row, "all_complete_forced_neg_duplicated.jsonl", index + 1)
        for index, row in enumerate(forced)
    ]
    if edit == "negation_label":
        rows[1]["label"] = rows[0]["label"]
    elif edit == "wrong_question":
        rows[2]["messages"][1]["content"] = "Unrelated question?"
    elif edit == "wrong_forced_truth":
        rows[2]["source_meta"]["ground_truth"] = "No"
    else:
        rows[-1] = copy.deepcopy(rows[-2])
    with pytest.raises(ValueError):
        data._candidate(rows)


def test_overfull_fact_group_is_excluded_not_silently_deduplicated(prepared_sources, monkeypatch):
    name = next(iter(data.SOURCE_HASHES))
    path = prepared_sources / name
    first = path.read_bytes().splitlines()[0]
    raw = path.read_bytes() + first + b"\n"
    path.write_bytes(raw)
    monkeypatch.setitem(data.SOURCE_HASHES, name, hashlib.sha256(raw).hexdigest())
    plan = data.build_training_plan(prepared_sources)
    assert plan["exclusions"] == [
        {
            "category": "cities",
            "fact_id": "cities:0",
            "source_rows": 7,
            "reason": "not_exactly_six_weighted_rows",
        }
    ]
    assert not any(
        row["category"] == "cities" and row["fact_id"] == "cities:0" for row in plan["groups"]
    )


def test_no_study_or_user_inputs_are_needed(prepared_sources, monkeypatch):
    original = Path.read_bytes
    allowed = {prepared_sources / name for name in data.SOURCE_HASHES}

    def read(path):
        assert path in allowed, f"Unexpected nontraining input: {path}"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    assert data.build_training_plan(prepared_sources)["counts"]["subjects"] == 180


def test_cached_official_sources_when_available():
    directory = ROOT / ".cache/modern-fit-source-audit-20261211"
    if not all((directory / name).exists() for name in data.SOURCE_HASHES):
        pytest.skip("Optional pinned local-source integration; synthetic fixtures run in CI")
    plan = data.build_training_plan(directory)
    assert plan["counts"]["source_rows"] == 12204
    assert plan["counts"]["eligible_fact_groups"] == 2030
    assert {row["fact_id"] for row in plan["exclusions"]} == {
        "sp_en_trans:95",
        "sp_en_trans:119",
        "sp_en_trans:202",
    }
    assert all(row["source_rows"] == 8 for row in plan["exclusions"])
    assert plan["counts"]["subjects"] == 180 and plan["counts"]["unique_captures"] == 720
