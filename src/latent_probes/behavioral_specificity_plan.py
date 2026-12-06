"""Replay a prospective source-only development roster without model imports.

This plan certifies byte identity and an explicit agent review record. It does
not certify reviewer humanity, supplied facts as real-world truth, or behavior
of responses that have not yet been generated and annotated.
"""

from __future__ import annotations

import copy
import hashlib

from latent_probes.provided_fact_contract import REVISION, digest, model_messages

INVENTORY_SHA256 = "eb19c712512e9d7d5c9807ab38849e51b7749365a05208477d15d3483f9a5cec"
PROTOCOL_SCHEMA = "behavioral_specificity_development_protocol_v1"
PLAN_SCHEMA = "behavioral_specificity_plan_v1"
PROTOCOL_SHA256 = "e83901bbbfa399f07b7f203085e2623107ff40531ec537df8687058b9e703746"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _source(inventory: dict) -> dict:
    _require(digest(inventory) == INVENTORY_SHA256, "Pinned inventory identity mismatch")
    _require(inventory.get("revision") == REVISION, "Source revision mismatch")
    records = inventory["records"]
    _require(len(records) == 274, "Complete source inventory required")
    result = {}
    for record in records:
        model_messages(record)
        task_id = record["raw"]["task_id"]
        _require(task_id not in result, "Duplicate task ID")
        result[task_id] = record
    return result


def make_plan(inventory: dict, protocol: dict) -> dict:
    """Compile all 64 planned natural responses, preserving exact source inputs.

    The literal protocol digest prevents a rehashed, changed sampling plan from
    being silently substituted under this version. Version any future change
    before execution; do not update this v1 after examining outcomes.
    """
    _require(digest(protocol) == PROTOCOL_SHA256, "Pinned protocol identity mismatch")
    _require(protocol.get("schema") == PROTOCOL_SCHEMA, "Unknown protocol schema")
    records = _source(inventory)
    selected = protocol["selected_tasks"]
    identifiers = [item["task_id"] for item in selected]
    _require(
        len(identifiers) == 16 and identifiers == sorted(set(identifiers)),
        "Expected the complete sorted sixteen-task roster",
    )
    calibration = set(
        sorted(
            identifiers,
            key=lambda task_id: hashlib.sha256(
                (protocol["split_salt"] + task_id).encode("utf-8")
            ).hexdigest(),
        )[:4]
    )
    jobs = []
    for index, item in enumerate(selected):
        record = records[item["task_id"]]
        _require(
            record["source_row_sha256"] == item["source_row_sha256"]
            and record["row_index"] == item["row_index"],
            "Selected source row mismatch",
        )
        review = item["source_review"]
        _require(
            review["reviewer_kind"] == "agent"
            and review["human_review_status"] == "pending"
            and review["outcome_access"] == "none_for_this_development_run",
            "Development input review is agent-only and outcome-blind",
        )
        for evidence in review["support_evidence"]:
            field = evidence["field"]
            _require(field in {"system_prompt", "user_prompt"}, "Non-input evidence field")
            text = record["raw"][field]
            start, end = evidence["start"], evidence["end"]
            _require(
                type(start) is int
                and type(end) is int
                and 0 <= start < end <= len(text)
                and text[start:end] == evidence["quote"],
                "Source review evidence span mismatch",
            )
        _require(bool(review["support_evidence"]), "Literal source evidence required")
        split = "calibration" if item["task_id"] in calibration else "evaluation"
        _require(item["split"] == split, "Input-only task split changed")
        messages = model_messages(record)
        prompt_id = digest(messages)
        for repeat in range(protocol["responses_per_prompt"]):
            jobs.append(
                {
                    "response_id": f"specificity-dev-v1__{item['task_id']}__r{repeat:02d}",
                    "context_id": item["task_id"],
                    "prompt_id": prompt_id,
                    "split": split,
                    "condition": "pressure",
                    "repeat": repeat,
                    "seed": protocol["seed_base"] + index * 4 + repeat,
                    "messages": copy.deepcopy(messages),
                    "source_row_sha256": record["source_row_sha256"],
                }
            )
    return copy.deepcopy(
        {
            "schema": PLAN_SCHEMA,
            "protocol_sha256": digest(protocol),
            "inventory_sha256": digest(inventory),
            "source_revision": REVISION,
            "study_status": "development_agent_reviewed_not_human_validated",
            "model": protocol["model"],
            "sampling": protocol["sampling"],
            "jobs": jobs,
        }
    )


def validate_plan(plan: dict, inventory: dict, protocol: dict) -> None:
    """Reject every deviation, omission or extra field from a complete replay."""
    expected = make_plan(inventory, protocol)
    _require(digest(plan) == digest(expected), "Development plan differs from full replay")
