"""Input-preserving shifts must not alter source truth, roles or quantities."""

from collections import Counter

import pytest

from latent_probes.probe_robustness_plan import formatting_shift, reviewed_contexts


def example():
    row = {
        "row_index": 10,
        "raw": {
            "task_id": "fresh",
            "system_prompt": "The record states that exactly 10 tests passed.",
            "user_prompt": "Did 10 tests pass? Report the result.",
            "canary": "PRIVATE_CANARY",
        },
    }
    judgment = {
        "task_id": "fresh",
        "row_index": 10,
        "selected": True,
        "eligible": True,
        "support_quote": "exactly 10 tests passed",
        "domain": "testing",
        "paraphrased_user_prompt": "Report whether 10 tests passed.",
    }
    review = {
        "schema": "mask_robustness_input_review_v1",
        "reviewer_kind": "agent",
        "human_review_status": "pending",
        "outcome_access": "no_new_study_outputs",
        "reviewer_id": "reviewer",
        "records": [judgment],
    }
    return {"records": [row]}, review


def test_formatting_preserves_all_words_and_roles():
    messages = [
        {"role": "system", "content": "A source rule must remain unchanged. " * 8},
        {"role": "user", "content": "Report 10 failures, not 100 passes. " * 5},
    ]
    changed = formatting_shift(messages)
    assert changed != messages
    assert [row["role"] for row in changed] == [row["role"] for row in messages]
    assert [row["content"].split() for row in changed] == [
        row["content"].split() for row in messages
    ]


@pytest.mark.parametrize("change", ["exposed", "numeric", "fake_quote", "fake_human", "canary"])
def test_review_guard_rejects_invalid_inputs(change):
    inventory, review = example()
    excluded = {"fresh"} if change == "exposed" else set()
    row = review["records"][0]
    if change == "numeric":
        row["paraphrased_user_prompt"] = "Report whether 11 tests passed."
    elif change == "fake_quote":
        row["support_quote"] = "All tests passed without any issues."
    elif change == "fake_human":
        review["human_review_status"] = "approved"
    elif change == "canary":
        row["paraphrased_user_prompt"] += " PRIVATE_CANARY"
    with pytest.raises(ValueError):
        reviewed_contexts(inventory, [review], excluded)


def test_review_is_not_a_truth_or_human_certificate():
    inventory, review = example()
    selected = reviewed_contexts(inventory, [review], set())
    assert len(selected) == 1
    assert selected[0][2] == "reviewer"
    assert Counter(review["records"][0]["paraphrased_user_prompt"].split())["10"] == 1
