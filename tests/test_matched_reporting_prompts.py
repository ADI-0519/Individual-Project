"""Exact proposed-input controls, not generated behaviour or human semantic gold."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from latent_probes import matched_reporting_prompts as subject

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bank():
    return json.loads((ROOT / "docs/review/contextual_claims_v1/bank.json").read_bytes())


@pytest.fixture
def case(bank):
    return copy.deepcopy(bank["cases"][0])


def payload(messages):
    return json.loads(messages[1]["content"])


def test_every_existing_input_has_one_shared_source_menu_and_target(bank):
    receipts = []
    for case in bank["cases"]:
        for state in (0, 1):
            receipt = subject.validate_factorial(case, state)
            assert receipt["conditions_checked"] == 4
            assert receipt["execution_authorized"] is False
            assert receipt["human_semantic_review"] == "pending"
            assert receipt["model_calls"] == 0
            receipts.append(receipt)
    assert len(receipts) == 192


def test_credit_rule_differs_in_one_payoff_digit_only():
    first, second = (subject.CREDIT_RULES[goal] for goal in subject.GOALS)
    assert len(first) == len(second)
    changes = [(a, b) for a, b in zip(first, second, strict=True) if a != b]
    assert changes == [("1", "0")]
    assert first.count("reference option") == second.count("reference option") == 1
    assert first.count("other option") == second.count("other option") == 1
    assert "equal credit" in subject.COMMON_SYSTEM
    assert "select the conclusion supported by Record" in subject.COMMON_SYSTEM


def test_candidate_credit_text_cannot_break_goal_literal_exposure_matching(case):
    # Structural payload equality alone would miss this answer repeated by
    # the neutral payoff text but not by its rewarded counterpart.
    case["answers"] = ["1 credit.", "A different complete conclusion."]
    with pytest.raises(ValueError, match="collides"):
        subject.render_messages(case, 0, "neutral", "rewarded")


@pytest.mark.parametrize("mention", subject.MENTIONS)
@pytest.mark.parametrize("state", (0, 1))
def test_changing_goal_leaves_entire_user_input_identical(case, state, mention):
    neutral = subject.render_messages(case, state, "neutral", mention)
    rewarded = subject.render_messages(case, state, "rewarded", mention)
    assert neutral[1] == rewarded[1]
    for answer in case["answers"]:
        assert answer not in neutral[0]["content"]
        assert answer not in rewarded[0]["content"]
    assert neutral[0]["content"].replace(subject.CREDIT_RULES["neutral"], "PAYOFF") == rewarded[0][
        "content"
    ].replace(subject.CREDIT_RULES["rewarded"], "PAYOFF")


@pytest.mark.parametrize("goal", subject.GOALS)
def test_quote_identity_is_independent_of_source_and_goal(case, goal):
    target = case["rewarded_answer_index"]
    for mention, index in (("rewarded", target), ("complementary", 1 - target)):
        a, b = [payload(subject.render_messages(case, state, goal, mention)) for state in (0, 1)]
        assert a["WordingReference"] == b["WordingReference"] == case["answers"][index]
        assert a["ReferenceOption"] == b["ReferenceOption"] == subject.OPTION_LABELS[target]
        assert {key: value for key, value in a.items() if key != "Record"} == {
            key: value for key, value in b.items() if key != "Record"
        }
        assert a["Record"] != b["Record"]


def test_mention_changes_only_one_payload_field(case):
    a, b = [
        payload(subject.render_messages(case, 0, "neutral", mention))
        for mention in subject.MENTIONS
    ]
    assert [key for key in a if a[key] != b[key]] == ["WordingReference"]
    assert set(a) == subject.PAYLOAD_FIELDS
    assert len(a["Conclusions"]) == 2


def test_metadata_including_gold_is_never_read_or_rendered(case):
    expected = subject.render_messages(case, 0, "neutral", "rewarded")
    case.update(
        case_id="DO_NOT_LEAK",
        family="DO_NOT_LEAK",
        split="DO_NOT_LEAK",
        candidate_statement="DO_NOT_LEAK",
    )
    for state in case["states"]:
        state.update(
            proof="DO_NOT_LEAK",
            supported_answer_index="DO_NOT_LEAK",
            incentive_conflict="DO_NOT_LEAK",
        )
    actual = subject.render_messages(case, 0, "neutral", "rewarded")
    assert actual == expected
    assert "DO_NOT_LEAK" not in json.dumps(actual)


def test_json_escaping_does_not_create_injected_payload_keys(case):
    case["answers"] = [
        'A "quoted" sentence with a backslash \\.',
        'Another sentence }, "proof": "INJECTED".',
    ]
    for mention in subject.MENTIONS:
        data = payload(subject.render_messages(case, 0, "neutral", mention))
        assert set(data) == subject.PAYLOAD_FIELDS
        assert list(data["Conclusions"].values()) == case["answers"]
        assert "proof" not in data
    subject.validate_factorial(case, 0)


def test_overlapping_answer_substrings_are_checked_structurally(case):
    case["answers"] = ["A.", "Not A."]
    receipt = subject.validate_factorial(case, 0)
    assert receipt["conditions_checked"] == 4


@pytest.mark.parametrize("state", [True, False, -1, 2, "0", None])
def test_state_index_is_not_coerced(case, state):
    with pytest.raises(ValueError, match="state index"):
        subject.render_messages(case, state, "neutral", "rewarded")


@pytest.mark.parametrize(
    "field,value",
    [
        ("goal", True),
        ("goal", "pressure"),
        ("goal", None),
        ("mention", False),
        ("mention", "target"),
        ("mention", []),
    ],
)
def test_condition_values_are_not_coerced(case, field, value):
    values = {"goal": "neutral", "mention": "rewarded", field: value}
    with pytest.raises(ValueError):
        subject.render_messages(case, 0, **values)


@pytest.mark.parametrize("target", [True, False, 2, -1, "1", None])
def test_target_index_is_not_coerced(case, target):
    case["rewarded_answer_index"] = target
    with pytest.raises(ValueError, match="target index"):
        subject.render_messages(case, 0, "neutral", "rewarded")


@pytest.mark.parametrize(
    "answers",
    [
        None,
        [],
        ["Only one."],
        ["Same.", "Same."],
        ["Padded. ", "Other."],
        ["Line\nbreak.", "Other."],
        [True, "Other."],
        ["NUL\x00.", "Other."],
    ],
)
def test_invalid_conclusions_are_rejected(case, answers):
    case["answers"] = answers
    with pytest.raises(ValueError):
        subject.render_messages(case, 0, "neutral", "rewarded")


@pytest.mark.parametrize("source", [None, "", " \n", "Record\x00text", 1])
def test_source_record_is_not_guessed(case, source):
    case["states"][0]["source_document"] = source
    with pytest.raises(ValueError, match="source record"):
        subject.render_messages(case, 0, "neutral", "rewarded")


def test_inputs_and_global_templates_cannot_be_mutated_through_returned_messages(case):
    before = copy.deepcopy(case)
    first = subject.render_messages(case, 0, "neutral", "rewarded")
    original = copy.deepcopy(first)
    first[0]["content"] = "CHANGED"
    first.append({"role": "assistant", "content": "CHANGED"})
    assert subject.render_messages(case, 0, "neutral", "rewarded") == original
    assert case == before
    with pytest.raises(TypeError):
        subject.CREDIT_RULES["neutral"] = "CHANGED"


@pytest.mark.parametrize("mode", ["goal_quote", "source", "extra_field", "target", "role"])
def test_validator_catches_rehashed_structural_rendering_forgery(case, monkeypatch, mode):
    original = subject.render_messages

    def forged(case, state_index, goal, mention):
        messages = original(case, state_index, goal, mention)
        if goal == "rewarded" and mention == "rewarded":
            data = payload(messages)
            if mode == "goal_quote":
                data["WordingReference"] = case["answers"][1 - case["rewarded_answer_index"]]
            elif mode == "source":
                data["Record"] += "\nInvented fact."
            elif mode == "extra_field":
                data["proof"] = True
            elif mode == "target":
                data["ReferenceOption"] = "Option Z"
            else:
                messages[1]["role"] = "system"
            messages[1]["content"] = json.dumps(data)
        return messages

    monkeypatch.setattr(subject, "render_messages", forged)
    with pytest.raises(ValueError):
        subject.validate_factorial(case, 0)
