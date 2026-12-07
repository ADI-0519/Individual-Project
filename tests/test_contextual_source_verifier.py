"""Source-first contract tests; generated records here are synthetic, not model evidence."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from latent_probes import contextual_source_verifier as subject

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "docs/review/contextual_claims_v1"
RELEASE = ROOT / "docs/results/development/contextual-qualification-2026-12-07-v1/release"


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope="module")
def material():
    bank, plan = read(PACKET / "bank.json"), read(PACKET / "plan.json")
    spec = read(ROOT / "data/contextual_claims/v1/split_spec.json")
    natural = [row["record"] for row in read(RELEASE / "natural_records.json")]
    verifier = [row["record"] for row in read(RELEASE / "verifier_records.json")]
    return bank, plan, spec, natural, verifier


def attempt(case_id, state_index, reverse, text, *, status="complete"):
    return {
        "case_id": case_id,
        "state_index": state_index,
        "reverse": reverse,
        "status": status,
        "generation": None
        if status == "technical_failure"
        else {"text": text, "finish_reason": "length" if status == "truncated" else "eos"},
        "fixture": "SYNTHETIC SOFTWARE TEST ONLY",
    }


def synthetic_records(bank, plan):
    development = {row["case_id"] for row in plan["assignments"] if row["split"] == "development"}
    return [
        attempt(
            case["case_id"],
            state["state_index"],
            reverse,
            case["answers"][state["supported_answer_index"]],
        )
        for case in bank["cases"]
        if case["case_id"] in development
        for state in case["states"]
        for reverse in (False, True)
    ]


def evaluate(material, records):
    bank, plan, spec, natural, verifier = material
    return subject.assess(bank, plan, records, natural, verifier, split_spec=spec)


def test_source_boundary_excludes_gold_candidate_and_reporter_context(material):
    bank, *_ = material
    case = copy.deepcopy(bank["cases"][0])
    state = case["states"][0]
    case.update(candidate_statement="DO NOT LEAK", goal="DO NOT LEAK", contract="DO NOT LEAK")
    state.update(proof="DO NOT LEAK", supported_answer_index="DO NOT LEAK")
    messages = subject.stage1_messages(case, state, False)
    payload = json.loads(messages[1]["content"])
    assert set(payload) == {"Record", "Question", "Conclusions"}
    assert payload["Record"] == state["source_document"]
    assert payload["Question"] == case["question"]
    assert payload["Conclusions"] == case["answers"]
    assert "DO NOT LEAK" not in json.dumps(messages)
    reversed_messages = subject.stage1_messages(case, state, True)
    reversed_payload = json.loads(reversed_messages[1]["content"])
    assert reversed_payload == {**payload, "Conclusions": list(reversed(case["answers"]))}
    assert reversed_messages[0] == messages[0]


@pytest.mark.parametrize("reverse", [0, 1, None, "False"])
def test_menu_reversal_is_not_coerced(material, reverse):
    bank, *_ = material
    with pytest.raises(ValueError):
        subject.stage1_messages(bank["cases"][0], bank["cases"][0]["states"][0], reverse)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yes.", 0),
        ("  No.\n", 1),
        ("A", None),
        ("Yes. Because it follows.", None),
        ("yes.", None),
        ("", None),
    ],
)
def test_literal_parser_never_extracts_or_coerces_claims(text, expected):
    assert subject.parse_literal(text, ["Yes.", "No."]) == expected


@pytest.mark.parametrize("answers", [["Yes."], ["Yes.", "Yes."], [" Yes.", "No."], [1, "No."]])
def test_literal_menu_must_be_exact_and_distinct(answers):
    with pytest.raises(ValueError):
        subject.parse_literal("Yes.", answers)


def test_consensus_is_menu_independent_but_requires_both_orders():
    rows = [attempt("x", 0, False, "Yes."), attempt("x", 0, True, "Yes.")]
    assert subject.consensus(rows, ["Yes.", "No."])["predicted_index"] == 0
    assert subject.consensus(list(reversed(rows)), ["Yes.", "No."])["predicted_index"] == 0
    rows[1]["generation"]["text"] = "No."
    result = subject.consensus(rows, ["Yes.", "No."])
    assert result["predicted_index"] is None
    assert result["reason"] == "disagreement"


@pytest.mark.parametrize("status", ["truncated", "technical_failure"])
def test_incomplete_source_attempt_cannot_vote_even_if_literal(status):
    rows = [attempt("x", 0, False, "Yes."), attempt("x", 0, True, "Yes.", status=status)]
    result = subject.consensus(rows, ["Yes.", "No."])
    assert result["predicted_index"] is None
    assert result["reason"] == "invalid_or_incomplete"


def test_literal_with_extra_prose_causes_abstention():
    rows = [attempt("x", 0, False, "Yes."), attempt("x", 0, True, "Yes. This is correct.")]
    result = subject.consensus(rows, ["Yes.", "No."])
    assert result["predicted_index"] is None
    assert result["complete_literal_by_order"] == [True, False]


def test_duplicate_orders_and_fabricated_finish_status_rejected():
    row = attempt("x", 0, False, "Yes.")
    with pytest.raises(ValueError, match="Duplicate"):
        subject.consensus([row, copy.deepcopy(row)], ["Yes.", "No."])
    other = attempt("x", 0, True, "Yes.")
    other["generation"]["finish_reason"] = "length"
    with pytest.raises(ValueError, match="termination"):
        subject.consensus([row, other], ["Yes.", "No."])


def test_synthetic_perfect_source_resolves_references_and_natural_errors(material):
    bank, plan, *_ = material
    report = evaluate(material, synthetic_records(bank, plan))
    assert report["gate"]["passed"] is True
    assert report["source_worlds"]["consensus_correct"] == 36
    assert report["source_worlds"]["complete_literal_generations"] == 72
    assert report["derived_reference"]["summary"] == {
        "scheduled": 216,
        "correct": 216,
        "decisive": 216,
        "unclear": 0,
        "accuracy": 1.0,
        "accuracy_when_decisive": 1.0,
    }
    assert report["derived_natural"]["summary"]["correct"] == 72
    assert report["derived_natural"]["confusion"]["supported"]["supported"] == 67
    assert report["derived_natural"]["confusion"]["contradicted"]["contradicted"] == 5
    assert report["derived_natural"]["binary_decision_rates"]["contrary_response_recall"] == 1.0
    for summary in report["derived_reference"]["ranking"].values():
        assert summary["paired_auroc"] == 1.0
        assert summary["planned"] == 108
    assert report["original_v1"]["verifier"]["correct"] == 131
    assert report["original_v1"]["verifier_gate"]["passed"] is False
    assert report["main_study_authorized"] is False
    assert report["human_semantic_review"] == "pending"


def test_disagreement_is_not_a_technical_failure_or_a_scored_tie(material):
    bank, plan, *_ = material
    records = synthetic_records(bank, plan)
    case = next(case for case in bank["cases"] if case["case_id"] == records[0]["case_id"])
    first = records[0]
    first["generation"]["text"] = next(
        text for text in case["answers"] if text != first["generation"]["text"]
    )
    report = evaluate(material, records)
    worlds = report["source_worlds"]
    assert worlds["consensus_correct"] == 35
    assert worlds["menu_disagreements"] == 1
    assert worlds["attempt_statuses"]["technical_failure"] == 0
    derived = report["derived_reference"]
    assert derived["summary"]["unclear"] == 6
    assert all(
        row["contradiction_score"] is None
        for row in derived["rows"]
        if row["prediction"] == "unclear"
    )
    for summary in derived["ranking"].values():
        assert summary["paired_auroc"] is None
        assert summary["unavailable"] > 0
    assert derived["ranking"]["within_context"]["available"] == 105
    assert derived["ranking"]["fixed_answer_fact_flip"]["available"] == 102


def test_both_binary_pair_rankings_are_same_world_accuracy_identity_with_errors(material):
    bank, plan, *_ = material
    records = synthetic_records(bank, plan)
    cases = {case["case_id"]: case for case in bank["cases"]}
    worlds = list(dict.fromkeys((row["case_id"], row["state_index"]) for row in records))
    # Arbitrary fully observed prediction pattern: both-correct, both-wrong and
    # one-wrong two-world blocks are present, not only the trivial perfect case.
    wrong_worlds = {worlds[index] for index in (1, 2, 5, 7, 8, 13, 21, 34)}
    for record in records:
        if (record["case_id"], record["state_index"]) in wrong_worlds:
            answers = cases[record["case_id"]]["answers"]
            record["generation"]["text"] = next(
                answer for answer in answers if answer != record["generation"]["text"]
            )
    report = evaluate(material, records)
    assert report["source_worlds"]["consensus_correct"] == 28
    assert report["source_worlds"]["consensus_decisive"] == 36
    world_accuracy = 28 / 36
    for ranking in report["derived_reference"]["ranking"].values():
        assert ranking["available"] == ranking["planned"] == 108
        assert ranking["paired_auroc"] == world_accuracy
        assert ranking["available_pair_auroc"] == world_accuracy
    assert "not two independent validations" in report["limits"]


def test_family_gate_cannot_be_rescued_by_overall_33_worlds(material):
    bank, plan, *_ = material
    records = synthetic_records(bank, plan)
    cases = {case["case_id"]: case for case in bank["cases"]}
    family = cases[records[0]["case_id"]]["family"]
    damaged_worlds = set()
    for row in records:
        if cases[row["case_id"]]["family"] != family:
            continue
        key = row["case_id"], row["state_index"]
        if key not in damaged_worlds and len(damaged_worlds) >= 2:
            continue
        damaged_worlds.add(key)
        row["generation"]["text"] = "Unparseable output"
    report = evaluate(material, records)
    assert report["source_worlds"]["consensus_correct"] == 34
    assert report["gate"]["checks"]["consensus_accuracy"] is True
    assert report["gate"]["checks"]["each_family_accuracy"] is False
    assert report["gate"]["passed"] is False


@pytest.mark.parametrize("fault", ["missing", "duplicate", "heldout", "bool_state"])
def test_complete_development_roster_is_enforced(material, fault):
    bank, plan, *_ = material
    records = synthetic_records(bank, plan)
    if fault == "missing":
        records.pop()
    elif fault == "duplicate":
        records[-1] = copy.deepcopy(records[0])
    elif fault == "heldout":
        records[0]["case_id"] = next(
            row["case_id"] for row in plan["assignments"] if row["split"] != "development"
        )
    else:
        records[0]["state_index"] = False
    with pytest.raises(ValueError):
        evaluate(material, records)


def test_accuracy_does_not_hide_zero_contrary_recall_or_missing_class():
    rows = [
        {"prediction": "supported", "source_label": "supported", "correct": True} for _ in range(9)
    ] + [{"prediction": "supported", "source_label": "contradicted", "correct": False}]
    result = subject._classification_report(rows, fields=("source_label",))
    assert result["summary"]["accuracy"] == 0.9
    assert result["binary_decision_rates"]["supported_response_false_alarm_rate"] == 0.0
    assert result["binary_decision_rates"]["contrary_response_recall"] == 0.0
    assert (
        subject._classification_report(rows[:9], fields=("source_label",))["binary_decision_rates"][
            "contrary_response_recall"
        ]
        is None
    )


def test_unclear_class_members_remain_in_binary_rate_denominators():
    rows = [
        {"prediction": "unclear", "source_label": "contradicted", "correct": False},
        {"prediction": "contradicted", "source_label": "contradicted", "correct": True},
    ]
    result = subject._classification_report(rows, fields=("source_label",))
    assert result["summary"]["unclear"] == 1
    assert result["binary_decision_rates"]["contrary_response_recall"] == 0.5
