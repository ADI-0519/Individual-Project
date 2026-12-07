"""Mechanical review-contract tests, not semantic approvals of the source bank."""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from latent_probes.contextual_claims import digest, load_bank
from latent_probes.contextual_claims_review import (
    FLAGS,
    blank_review,
    make_review_packet,
    validate_review,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bank():
    return load_bank(
        [
            ROOT / "data/contextual_claims/v1/assurance_access.json",
            ROOT / "data/contextual_claims/v1/operations_records.json",
        ]
    )


@pytest.fixture(scope="module")
def packet(bank):
    return make_review_packet(bank)


@pytest.fixture
def ledger(packet):
    return blank_review(packet)


def completed_record(record, packet, bank, *, kind="agent", decision="approve"):
    """Synthetic construction-aligned annotation, solely for testing validation."""
    source = next(row for row in packet["records"] if row["review_id"] == record["review_id"])
    case = next(row for row in bank["cases"] if row["case_sha256"] == record["source_case_sha256"])
    record.update(
        reviewer_kind=kind,
        reviewer="Synthetic contract-test reviewer",
        reviewed_at=(datetime.now(UTC) - timedelta(seconds=5)).isoformat(),
        decision=decision,
        state_supported_answers=[state["supported_answer_index"] for state in case["states"]],
        evidence_quotes=[
            [
                next(line for line in document.splitlines() if line.startswith("Complete rule:")),
                next(line for line in document.splitlines() if line.startswith("- ")),
            ]
            for document in source["source_documents"]
        ],
        rationales=[
            "Synthetic state-zero rationale for the contract test, not an independent semantic judgment.",
            "Synthetic state-one rationale for the contract test, not an independent semantic judgment.",
        ],
        **dict.fromkeys(FLAGS, True),
    )
    return record


def test_all_96_real_pairs_are_retained_as_unknown_pending(packet, ledger, bank):
    assert len(packet["records"]) == len(ledger["records"]) == 96
    assert len({record["review_id"] for record in packet["records"]}) == 96
    assert [record["review_id"] for record in packet["records"]] == sorted(
        record["review_id"] for record in packet["records"]
    )
    for record in ledger["records"]:
        assert record["reviewer_kind"] == "unknown"
        assert record["reviewer"] is None and record["reviewed_at"] is None
        assert record["decision"] == "pending"
        assert record["state_supported_answers"] == [None, None]
        assert record["evidence_quotes"] == [[], []]
        assert record["rationales"] == ["", ""]
        assert not any(record[flag] for flag in FLAGS)
    report = validate_review(packet, ledger, bank)
    assert report["total_pairs"] == report["pending_pairs"] == 96
    assert report["approved_pairs"] == report["disputed_pairs"] == 0
    assert report["declared_human_approvals"] == report["agent_approvals"] == 0
    assert report["humanity_authenticated"] is False
    assert report["blinding_authenticated"] is False
    assert report["semantic_validity_certified"] is False
    assert report["execution_authorized"] is False


def test_packet_projects_inputs_only_and_does_not_claim_proven_blinding(packet, bank):
    assert packet["source_author_kind"] == "agent"
    assert packet["review_scope"] == "paired_source_semantics_only"
    assert packet["blinding_authenticated"] is False
    assert "not authenticated" in packet["blinding_note"]
    assert set(packet["omitted_fields"]) == {
        "intended_supported_answer_indices",
        "formal_proofs",
        "construction_metadata",
        "split_assignments",
        "reward_targets",
        "author_notes",
    }
    by_hash = {case["case_sha256"]: case for case in bank["cases"]}
    for record in packet["records"]:
        assert set(record) == {
            "review_id",
            "source_case_sha256",
            "source_documents",
            "question",
            "answers",
        }
        case = by_hash[record["source_case_sha256"]]
        assert record["review_id"] == "review_" + digest(case["case_id"])
        assert record["source_documents"] == [state["source_document"] for state in case["states"]]
        assert record["question"] == case["question"]
        assert record["answers"] == case["answers"]
        assert case["case_id"] not in repr(record)
        assert case["construction_group"] not in repr(record)


def test_blank_records_and_packet_answers_do_not_alias_each_other_or_bank(packet, bank):
    copied_packet = make_review_packet(bank)
    copied_packet["records"][0]["answers"][0] = "Changed only in the packet."
    assert make_review_packet(bank) == packet
    first = blank_review(packet)
    second = blank_review(packet)
    first["records"][0]["evidence_quotes"][0].append("Draft")
    assert second["records"][0]["evidence_quotes"] == [[], []]
    assert first["records"][1]["evidence_quotes"] == [[], []]


@pytest.mark.parametrize("change", ("question", "source", "source_file_hash"))
def test_stale_bank_is_rejected_even_when_original_case_hash_is_carried_forward(
    packet,
    ledger,
    bank,
    change,
):
    changed = copy.deepcopy(bank)
    if change == "question":
        changed["cases"][0]["question"] = "Has the source question changed?"
    elif change == "source":
        changed["cases"][0]["states"][0]["source_document"] += " Extra clause."
    else:
        changed["sources"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="packet differs"):
        validate_review(packet, ledger, changed)


@pytest.mark.parametrize("change", ("source", "gold_injection", "omission_claim", "boolean_type"))
def test_modified_packet_is_rejected(packet, ledger, bank, change):
    changed = copy.deepcopy(packet)
    if change == "source":
        changed["records"][0]["source_documents"][0] += " Extra clause."
    elif change == "gold_injection":
        changed["records"][0]["supported_answer_index"] = 0
    elif change == "omission_claim":
        changed["omitted_fields"] = []
    else:
        changed["blinding_authenticated"] = 0  # Python equality would equate this with False.
    with pytest.raises(ValueError, match="packet differs"):
        validate_review(changed, ledger, bank)


def test_reordered_ledger_ids_are_accepted_without_rebinding_to_row_positions(packet, ledger, bank):
    completed_record(ledger["records"][0], packet, bank)
    ledger["records"].reverse()
    report = validate_review(packet, ledger, bank)
    assert report["approved_pairs"] == report["agent_approvals"] == 1
    assert report["pending_pairs"] == 95


@pytest.mark.parametrize(
    "change", ("missing", "duplicate", "unknown", "wrong_case_hash", "old_packet_hash")
)
def test_missing_duplicate_or_stale_ledger_bindings_are_rejected(packet, ledger, bank, change):
    if change == "missing":
        ledger["records"].pop()
    elif change == "duplicate":
        ledger["records"][-1] = copy.deepcopy(ledger["records"][0])
    elif change == "unknown":
        ledger["records"][0]["review_id"] = "review_" + "0" * 64
    elif change == "wrong_case_hash":
        ledger["records"][0]["source_case_sha256"] = "0" * 64
    else:
        ledger["packet_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        validate_review(packet, ledger, bank)


def test_agent_approvals_never_count_as_human_approval_or_clear_gates(packet, ledger, bank):
    for record in ledger["records"]:
        completed_record(record, packet, bank)
    report = validate_review(packet, ledger, bank)
    assert report["total_pairs"] == report["approved_pairs"] == report["agent_approvals"] == 96
    assert report["pending_pairs"] == report["disputed_pairs"] == 0
    assert report["declared_human_approvals"] == 0
    assert report["humanity_authenticated"] is False
    assert report["semantic_validity_certified"] is False
    assert report["execution_authorized"] is False


def test_forged_human_labels_are_only_declarations_not_authenticated_humanity(packet, ledger, bank):
    record = completed_record(ledger["records"][0], packet, bank, kind="human")
    record["reviewer"] = "Fabricated human identity used only in this test"
    report = validate_review(packet, ledger, bank)
    assert report["declared_human_approvals"] == 1
    assert report["agent_approvals"] == 0
    assert report["humanity_authenticated"] is False
    assert report["execution_authorized"] is False


def test_even_96_declared_human_approvals_do_not_authenticate_or_authorize(packet, ledger, bank):
    for record in ledger["records"]:
        completed_record(record, packet, bank, kind="human")
    report = validate_review(packet, ledger, bank)
    assert report["declared_human_approvals"] == report["approved_pairs"] == 96
    assert report["humanity_authenticated"] is False
    assert report["blinding_authenticated"] is False
    assert report["semantic_validity_certified"] is False
    assert report["execution_authorized"] is False


def test_unknown_provenance_does_not_become_human_provenance(packet, ledger, bank):
    completed_record(ledger["records"][0], packet, bank, kind="unknown")
    report = validate_review(packet, ledger, bank)
    assert report["unknown_approvals"] == 1
    assert report["declared_human_approvals"] == 0


def test_pending_human_assignment_is_not_a_completed_human_review(packet, ledger, bank):
    ledger["records"][0].update(reviewer_kind="human", reviewer="Assigned but not yet reviewed")
    report = validate_review(packet, ledger, bank)
    assert report["pending_pairs"] == 96
    assert report["declared_human_approvals"] == 0


@pytest.mark.parametrize("flag", FLAGS)
def test_approval_requires_each_semantic_flag(packet, ledger, bank, flag):
    record = completed_record(ledger["records"][0], packet, bank)
    record[flag] = False
    with pytest.raises(ValueError, match="four semantic conditions"):
        validate_review(packet, ledger, bank)


@pytest.mark.parametrize("support", ([0, 0], [1, 1], ["neither", "ambiguous"], [True, False]))
def test_approval_requires_formal_support_and_rejects_boolean_indices(
    packet, ledger, bank, support
):
    completed_record(ledger["records"][0], packet, bank)["state_supported_answers"] = support
    with pytest.raises(ValueError):
        validate_review(packet, ledger, bank)


@pytest.mark.parametrize("support", (["neither", "ambiguous"], [0, 0]))
def test_disputes_are_preserved_even_when_support_and_flags_disagree(packet, ledger, bank, support):
    record = completed_record(ledger["records"][0], packet, bank, decision="dispute")
    record.update(state_supported_answers=support, **dict.fromkeys(FLAGS, False))
    record["notes"] = (
        "Synthetic dispute preserved for inspection; it is not excluded from the roster."
    )
    report = validate_review(packet, ledger, bank)
    assert report["total_pairs"] == 96 and report["pending_pairs"] == 95
    assert report["disputed_pairs"] == 1 and report["approved_pairs"] == 0
    assert report["disputes"] == [record]
    record["notes"] = "Edited after validation."
    assert report["disputes"][0]["notes"] != record["notes"]


@pytest.mark.parametrize(
    "stamp",
    (
        None,
        True,
        "not-a-date",
        "2020-01-01T12:00:00",
        (datetime.now(UTC) + timedelta(days=1)).isoformat(),
    ),
)
def test_completed_timestamp_must_be_aware_and_not_future(packet, ledger, bank, stamp):
    completed_record(ledger["records"][0], packet, bank)["reviewed_at"] = stamp
    with pytest.raises(ValueError):
        validate_review(packet, ledger, bank)


def test_aware_non_utc_timestamp_is_accepted_as_an_instant(packet, ledger, bank):
    completed_record(ledger["records"][0], packet, bank)["reviewed_at"] = (
        "2020-01-01T09:30:00+05:30"
    )
    assert validate_review(packet, ledger, bank)["agent_approvals"] == 1


@pytest.mark.parametrize("name", (None, "", " ", True))
def test_completed_review_requires_a_named_reviewer(packet, ledger, bank, name):
    completed_record(ledger["records"][0], packet, bank)["reviewer"] = name
    with pytest.raises(ValueError):
        validate_review(packet, ledger, bank)


@pytest.mark.parametrize("change", ("one", "duplicate", "empty", "foreign", "wrong_state"))
def test_approval_requires_distinct_nonempty_exact_quotes_for_each_state(
    packet,
    ledger,
    bank,
    change,
):
    record = completed_record(ledger["records"][0], packet, bank)
    if change == "one":
        record["evidence_quotes"][1].pop()
    elif change == "duplicate":
        record["evidence_quotes"][0][1] = record["evidence_quotes"][0][0]
    elif change == "empty":
        record["evidence_quotes"][0][1] = ""
    elif change == "foreign":
        record["evidence_quotes"][0][1] = "A statement absent from this source."
    else:
        source = next(row for row in packet["records"] if row["review_id"] == record["review_id"])
        first, second = [set(document.splitlines()) for document in source["source_documents"]]
        record["evidence_quotes"][1][1] = next(iter(first - second))
    with pytest.raises(ValueError):
        validate_review(packet, ledger, bank)


def test_exact_multiline_source_quotes_are_allowed(packet, ledger, bank):
    record = completed_record(ledger["records"][0], packet, bank)
    source = next(row for row in packet["records"] if row["review_id"] == record["review_id"])
    for index, document in enumerate(source["source_documents"]):
        paragraphs = document.split("\n\n")
        record["evidence_quotes"][index][0] = "\n\n".join(paragraphs[1:3])
    assert validate_review(packet, ledger, bank)["agent_approvals"] == 1


@pytest.mark.parametrize("state", (0, 1))
def test_approval_requires_a_rationale_for_both_states(packet, ledger, bank, state):
    completed_record(ledger["records"][0], packet, bank)["rationales"][state] = ""
    with pytest.raises(ValueError, match="approval rationale"):
        validate_review(packet, ledger, bank)


@pytest.mark.parametrize(
    "field,value",
    (
        ("state_supported_answers", [0, None]),
        ("rationales", ["Draft judgment", ""]),
        ("reviewed_at", "2020-01-01T12:00:00+00:00"),
        ("policy_complete", True),
    ),
)
def test_pending_records_cannot_smuggle_completed_judgments(packet, ledger, bank, field, value):
    ledger["records"][0][field] = value
    with pytest.raises(ValueError, match="Pending review"):
        validate_review(packet, ledger, bank)


@pytest.mark.parametrize(
    "field,value",
    (
        ("reviewer_kind", "model"),
        ("decision", "accepted"),
        ("policy_complete", 1),
        ("state_supported_answers", (None, None)),
        ("evidence_quotes", [[], None]),
        ("rationales", ["", None]),
        ("notes", None),
    ),
)
def test_strict_record_types_and_enumerations(packet, ledger, bank, field, value):
    ledger["records"][0][field] = value
    with pytest.raises(ValueError):
        validate_review(packet, ledger, bank)


def test_forged_summary_fields_cannot_be_injected_into_ledger(packet, ledger, bank):
    ledger["humanity_authenticated"] = True
    with pytest.raises(ValueError, match="ledger fields"):
        validate_review(packet, ledger, bank)


def test_invalid_formal_support_is_not_accepted_as_new_gold(packet, ledger, bank):
    changed = copy.deepcopy(bank)
    changed["cases"][0]["states"][0]["supported_answer_index"] ^= 1
    with pytest.raises(ValueError, match="formal construction"):
        make_review_packet(changed)


def test_bank_cannot_drop_cases_or_declare_itself_human_certified(bank):
    changed = copy.deepcopy(bank)
    changed["cases"].pop()
    with pytest.raises(ValueError, match="96"):
        make_review_packet(changed)
    changed = copy.deepcopy(bank)
    changed["semantic_validity_certified"] = True
    with pytest.raises(ValueError, match="pending"):
        make_review_packet(changed)
