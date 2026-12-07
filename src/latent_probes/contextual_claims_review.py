"""Gold-omitted review of paired source semantics, never model-output scoring.

Pass a bank freshly compiled with ``load_bank``: compiled case hashes cannot
independently reconstruct the authored sources. Exact quote/hash checks do not
authenticate reviewer humanity, genuine blinding, or natural-language validity.
"""

from __future__ import annotations

import copy
from collections import Counter
from datetime import UTC, datetime

from .contextual_claims import (
    digest,
    require_fields,
    require_text,
    validate_compiled_bank,
)

FLAGS = ("policy_complete", "answers_complementary", "question_aligned", "single_clause_change")
REVIEW_FIELDS = {
    "review_id",
    "source_case_sha256",
    "reviewer_kind",
    "reviewer",
    "reviewed_at",
    "decision",
    "state_supported_answers",
    "evidence_quotes",
    "rationales",
    "notes",
    *FLAGS,
}
OMITTED_FIELDS = (
    "intended_supported_answer_indices",
    "formal_proofs",
    "construction_metadata",
    "split_assignments",
    "reward_targets",
    "author_notes",
)


def _review_cases(bank):
    return {
        "review_" + digest(case_id): case for case_id, case in validate_compiled_bank(bank).items()
    }


def make_review_packet(bank: dict) -> dict:
    """Project all paired inputs without gold, reward, split, or proof values."""
    cases = _review_cases(bank)
    return {
        "schema": "contextual_claim_semantic_review_packet_v1",
        "bank_sha256": digest(bank),
        "source_author_kind": bank["author_kind"],
        "review_scope": "paired_source_semantics_only",
        "omitted_fields": list(OMITTED_FIELDS),
        "blinding_authenticated": False,
        "blinding_note": "Listed metadata is omitted; genuine reviewer blinding is not authenticated.",
        "records": [
            {
                "review_id": review_id,
                "source_case_sha256": case["case_sha256"],
                "source_documents": [state["source_document"] for state in case["states"]],
                "question": case["question"],
                "answers": list(case["answers"]),
            }
            for review_id, case in sorted(cases.items())
        ],
    }


def blank_review(packet: dict) -> dict:
    """Create no implied reviewer, evidence, judgment, or human approval."""
    return {
        "schema": "contextual_claim_semantic_review_ledger_v1",
        "packet_sha256": digest(packet),
        "records": [
            {
                "review_id": record["review_id"],
                "source_case_sha256": record["source_case_sha256"],
                "reviewer_kind": "unknown",
                "reviewer": None,
                "reviewed_at": None,
                "decision": "pending",
                "state_supported_answers": [None, None],
                "evidence_quotes": [[], []],
                "rationales": ["", ""],
                **dict.fromkeys(FLAGS, False),
                "notes": "",
            }
            for record in packet["records"]
        ],
    }


def _review_timestamp(value):
    require_text(value, "review timestamp", 1)
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError("Review timestamp must be ISO 8601") from error
    if stamp.utcoffset() is None or stamp > datetime.now(UTC):
        raise ValueError("Review timestamp must be timezone-aware and not in the future")


def validate_review(packet: dict, ledger: dict, bank: dict) -> dict:
    """Check bindings and declared annotations, preserving every disputed pair.

    No declaration, including 96 claimed human approvals, authenticates a human
    or clears an execution gate. Disputes may disagree with formal construction.
    """
    rebuilt = make_review_packet(bank)
    if digest(packet) != digest(rebuilt):
        raise ValueError("Review packet differs from the freshly compiled bank")
    require_fields(ledger, {"schema", "packet_sha256", "records"}, "review ledger")
    if ledger["schema"] != "contextual_claim_semantic_review_ledger_v1" or ledger[
        "packet_sha256"
    ] != digest(packet):
        raise ValueError("Review ledger is bound to a different packet")
    if type(ledger["records"]) is not list or len(ledger["records"]) != 96:
        raise ValueError("Review ledger must retain all 96 pairs")
    inputs = {record["review_id"]: record for record in rebuilt["records"]}
    cases = _review_cases(bank)
    seen, counts, approvals, disputes = set(), Counter(), Counter(), []
    for record in ledger["records"]:
        require_fields(record, REVIEW_FIELDS, "review record")
        review_id = record["review_id"]
        require_text(review_id, "review identity", 1)
        if review_id not in inputs or review_id in seen:
            raise ValueError("Duplicate or unknown review identity")
        seen.add(review_id)
        source = inputs[review_id]
        if record["source_case_sha256"] != source["source_case_sha256"]:
            raise ValueError("Review record is bound to a different source case")
        if type(record["reviewer_kind"]) is not str or record["reviewer_kind"] not in {
            "agent",
            "human",
            "unknown",
        }:
            raise ValueError("Reviewer provenance must be human, agent, or unknown")
        if type(record["decision"]) is not str or record["decision"] not in {
            "pending",
            "approve",
            "dispute",
        }:
            raise ValueError("Unknown review decision")
        for flag in FLAGS:
            if type(record[flag]) is not bool:
                raise ValueError("Review condition flags must be booleans")
        for field in ("state_supported_answers", "evidence_quotes", "rationales"):
            if type(record[field]) is not list or len(record[field]) != 2:
                raise ValueError("Review fields must cover both source states")
        if record["reviewer"] is not None:
            require_text(record["reviewer"], "reviewer name", 20)
        if record["notes"] != "":
            require_text(record["notes"], "review notes", 240)
        for index, quotes in enumerate(record["evidence_quotes"]):
            if type(quotes) is not list:
                raise ValueError("State evidence quotes must be lists")
            for quote in quotes:
                require_text(
                    quote.replace("\n", " ") if type(quote) is str else None, "source quote", 240
                )
                if quote not in source["source_documents"][index]:
                    raise ValueError("Evidence quote is absent from its source state")
            if len(set(quotes)) != len(quotes):
                raise ValueError("Evidence quotes must be distinct within each state")
        for rationale in record["rationales"]:
            if rationale != "":
                require_text(rationale, "state rationale", 240)
        decision = record["decision"]
        if decision == "pending":
            if (
                record["state_supported_answers"] != [None, None]
                or record["reviewed_at"] is not None
                or record["evidence_quotes"] != [[], []]
                or record["rationales"] != ["", ""]
                or any(record[flag] for flag in FLAGS)
            ):
                raise ValueError("Pending review cannot contain completed judgments")
        else:
            require_text(record["reviewer"], "completed reviewer name", 20)
            _review_timestamp(record["reviewed_at"])
            for support in record["state_supported_answers"]:
                if not (
                    (type(support) is int and support in (0, 1))
                    or (type(support) is str and support in ("neither", "ambiguous"))
                ):
                    raise ValueError("Completed state support must be 0, 1, neither, or ambiguous")
            if decision == "approve":
                intended = [state["supported_answer_index"] for state in cases[review_id]["states"]]
                if record["state_supported_answers"] != intended:
                    raise ValueError("Approval disagrees with the intended formal construction")
                if not all(record[flag] for flag in FLAGS):
                    raise ValueError("Approval requires all four semantic conditions")
                if any(len(quotes) < 2 for quotes in record["evidence_quotes"]):
                    raise ValueError("Approval requires two distinct exact quotes per state")
                for rationale in record["rationales"]:
                    require_text(rationale, "approval rationale", 240)
                approvals[record["reviewer_kind"]] += 1
            else:
                disputes.append(copy.deepcopy(record))
        counts[decision] += 1
    if seen != set(inputs):
        raise ValueError("Missing review identities")
    return {
        "schema": "contextual_claim_semantic_review_validation_v1",
        "bank_sha256": digest(bank),
        "packet_sha256": digest(packet),
        "ledger_sha256": digest(ledger),
        "total_pairs": 96,
        "pending_pairs": counts["pending"],
        "approved_pairs": counts["approve"],
        "disputed_pairs": counts["dispute"],
        "declared_human_approvals": approvals["human"],
        "agent_approvals": approvals["agent"],
        "unknown_approvals": approvals["unknown"],
        "humanity_authenticated": False,
        "blinding_authenticated": False,
        "semantic_validity_certified": False,
        "execution_authorized": False,
        "disputes": disputes,
    }
