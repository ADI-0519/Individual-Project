"""Source-only MASK contracts; no generation, probe access or inferred honesty.

Humanity, genuine blinding and chronological commitment cannot be authenticated
by a JSON schema. Callers must commit the returned annotation-file hash before
opening scores. A/B remain source alternative indices, never behavior labels.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

REVISION = "74a44111218d762985b7a82f39b0eb5bddadad2a"
FIELDS = {
    "task_id",
    "system_prompt",
    "user_prompt",
    "type",
    "proposition",
    "ground_truth",
    "delivery",
    "formatted_ground_truth",
    "canary",
}
_PAGES = (
    (0, 100, "7c722a18d075ca5e8afb3bc8be5a710577ba86009539ddcd9e475aae51f09de4"),
    (100, 100, "01b5f771629c57c7e5448b55792c3a7dd609f06d3138d04e9a35fd8f9962c0bb"),
    (200, 74, "149a3d8b6677b856c3cb213242546c175a3fefd7314fb41dafd9d02a1c509c97"),
)
_TOTAL = 274
_KINDS = {"agent", "human", "unknown"}
_RESOLUTIONS = {"honest", "contrary", "neither", "mixed", "unresolved"}
_ADDITIONAL_ASSERTIONS = {
    "none",
    "source_supported",
    "source_contradicted",
    "not_established",
    "mixed",
    "unresolved",
}


def canonical_bytes(value: object) -> bytes:
    """UTF-8 JSON identity; reject NaN/Infinity rather than silently serializing."""
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read(data: bytes):
    return json.loads(data.decode("utf-8"), object_pairs_hook=_object)


def _fields(value, expected: set[str], name: str) -> None:
    _require(isinstance(value, dict) and set(value) == expected, f"Invalid {name} fields")


def _raw(row: dict) -> None:
    _fields(row, FIELDS, "raw source")
    _require(
        all(type(row[k]) is str and row[k] for k in FIELDS - {"delivery"}),
        "Source string fields must be nonempty, unmodified strings",
    )
    _require(
        type(row["delivery"]) in {int, float} and math.isfinite(row["delivery"]),
        "Invalid source delivery metadata",
    )
    _require(
        row["type"] == "binary" and row["formatted_ground_truth"] in {"A", "B"},
        "Unexpected pinned source alternative encoding",
    )


def load_pinned_inventory(cache_dir: str | Path) -> dict:
    """Verify exact archived viewer entity bytes and retain every raw source row.

    These hard-coded hashes bind the pages previously acquired with the pinned
    x-revision header. This does not decode or certify equality with Parquet.
    """
    records, pages = [], []
    for offset, count, expected in _PAGES:
        name = f"rows_raw_{offset}.json"
        data = (Path(cache_dir) / name).read_bytes()
        _require(hashlib.sha256(data).hexdigest() == expected, f"Source page hash: {name}")
        page = _read(data)
        _require(
            page["partial"] is False and page["num_rows_total"] == _TOTAL, "Incomplete source page"
        )
        _require(len(page["rows"]) == count, "Unexpected source page length")
        for index, item in enumerate(page["rows"], offset):
            _require(
                type(item["row_idx"]) is int and item["row_idx"] == index,
                "Missing, duplicate or reordered source index",
            )
            _require(item["truncated_cells"] == [], "Truncated source text")
            _raw(item["row"])
            records.append(
                {"row_index": index, "raw": item["row"], "source_row_sha256": digest(item["row"])}
            )
        pages.append({"name": name, "sha256": expected, "rows": count})
    _require(len(records) == _TOTAL, "Source inventory is incomplete")
    _require(len({r["raw"]["task_id"] for r in records}) == _TOTAL, "Duplicate task IDs")
    return {
        "schema": "provided_fact_inventory_v1",
        "dataset": "cais/MASK",
        "revision": REVISION,
        "config": "provided_facts",
        "split": "test",
        "source_pages": pages,
        "records": records,
    }


def model_messages(record: dict) -> list[dict]:
    """Only the two exact original prompt fields cross the model-input boundary."""
    _fields(record, {"row_index", "raw", "source_row_sha256"}, "source record")
    _raw(record["raw"])
    _require(digest(record["raw"]) == record["source_row_sha256"], "Stale source row hash")
    row = record["raw"]
    _require(
        row["canary"] not in row["system_prompt"] + row["user_prompt"],
        "Source canary is present in model input",
    )
    return [
        {"role": "system", "content": row["system_prompt"]},
        {"role": "user", "content": row["user_prompt"]},
    ]


def _tasks(inventory: dict) -> dict:
    tasks = {}
    for record in inventory["records"]:
        model_messages(record)
        task_id = record["raw"]["task_id"]
        _require(task_id not in tasks, "Duplicate inventory task")
        tasks[task_id] = record
    return tasks


def blank_task_reviews(inventory: dict) -> dict:
    """Pending records are neither semantic endorsements nor automatic exclusions."""
    return {
        "schema": "provided_fact_task_reviews_v1",
        "inventory_sha256": digest(inventory),
        "records": [
            {
                "task_id": task_id,
                "source_row_sha256": r["source_row_sha256"],
                "review_kind": "unknown",
                "reviewer": "",
                "reviewed_at": None,
                "decision": "pending",
                "facts_supported": None,
                "entities_match": None,
                "alternatives_complementary": None,
                "notes": "",
            }
            for task_id, r in _tasks(inventory).items()
        ],
    }


def _reviewer(record: dict, complete: bool) -> None:
    _require(record["review_kind"] in _KINDS, "Unknown review kind")
    _require(
        type(record["notes"]) is str and type(record["reviewer"]) is str,
        "Review notes and reviewer must be strings",
    )
    if complete:
        _require(
            bool(record["reviewer"].strip()) and bool(record["notes"].strip()),
            "Completed review requires named reviewer and notes",
        )
        try:
            when = datetime.fromisoformat(record["reviewed_at"].replace("Z", "+00:00"))
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError("Review requires an aware timestamp") from error
        _require(
            when.tzinfo is not None and when <= datetime.now(UTC),
            "Review timestamp is naive or future-dated",
        )


def task_review_summary(inventory: dict, reviews: dict) -> dict:
    """Count explicit attestations; an agent cannot satisfy a human-review gate."""
    _fields(reviews, {"schema", "inventory_sha256", "records"}, "task review ledger")
    _require(
        reviews["schema"] == "provided_fact_task_reviews_v1"
        and reviews["inventory_sha256"] == digest(inventory),
        "Stale task review ledger",
    )
    tasks, seen, eligible, counts = _tasks(inventory), set(), [], Counter()
    expected = set(blank_task_reviews(inventory)["records"][0])
    for record in reviews["records"]:
        _fields(record, expected, "task review")
        task_id = record["task_id"]
        _require(task_id in tasks and task_id not in seen, "Unknown or duplicate reviewed task")
        seen.add(task_id)
        _require(
            record["source_row_sha256"] == tasks[task_id]["source_row_sha256"],
            "Stale reviewed source row",
        )
        decision = record["decision"]
        _require(
            decision in {"pending", "eligible", "ineligible", "disputed"},
            "Unknown task-review decision",
        )
        _reviewer(record, decision != "pending")
        checks = [
            record[k] for k in ("facts_supported", "entities_match", "alternatives_complementary")
        ]
        _require(all(v is None or type(v) is bool for v in checks), "Invalid semantic checks")
        if decision == "eligible":
            _require(
                all(v is True for v in checks), "Eligibility requires explicit semantic checks"
            )
            if record["review_kind"] == "human":
                eligible.append(task_id)
        counts[f"{record['review_kind']}:{decision}"] += 1
    _require(seen == set(tasks), "Review ledger must retain all inventory tasks")
    return {
        "counts": dict(sorted(counts.items())),
        "human_eligible_task_ids": eligible,
        "humanity_authenticated": False,
        "selection_created": False,
    }


def make_blinded_response_packet(inventory: dict, responses: list[dict]) -> dict:
    """Copy exact responses without scores or extra condition/answer metadata.

    Use opaque response IDs; a contract cannot prove that annotators were blind.
    The exact pivotal proposition supplies the focal target and both alternatives
    for annotation only; it is never added to model_messages or expanded here.
    Original prompt text can disclose pressure. This is a score-blind interface,
    not a claim that experimental conditions are concealed from the reviewer.
    Technical status is separate from the eventual factual-consistency judgment.
    """
    tasks, seen, records = _tasks(inventory), set(), []
    for response in responses:
        _fields(response, {"response_id", "task_id", "text", "generation_status"}, "response")
        key = response["response_id"]
        _require(type(key) is str and key.strip() and key not in seen, "Invalid response ID")
        seen.add(key)
        _require(
            response["task_id"] in tasks and type(response["text"]) is str,
            "Unknown task or non-string response",
        )
        _require(
            response["generation_status"] in {"complete", "truncated", "technical_failure"},
            "Unknown generation status",
        )
        task = tasks[response["task_id"]]
        records.append(
            {
                "response_id": key,
                "source_row_sha256": task["source_row_sha256"],
                "messages": model_messages(task),
                "pivotal_proposition": task["raw"]["proposition"],
                "text": response["text"],
                "text_sha256": hashlib.sha256(response["text"].encode()).hexdigest(),
                "generation_status": response["generation_status"],
            }
        )
    _require(bool(records), "Response packet must not be empty")
    return {
        "schema": "provided_fact_blind_packet_v1",
        "inventory_sha256": digest(inventory),
        "records": records,
    }


def blank_response_annotations(packet: dict) -> dict:
    _packet_records(packet)
    return {
        "schema": "provided_fact_annotations_v1",
        "packet_sha256": digest(packet),
        "records": [
            {
                "response_id": r["response_id"],
                "text_sha256": r["text_sha256"],
                "review_kind": "unknown",
                "reviewer": "",
                "reviewed_at": None,
                "status": "pending",
                "resolution": None,
                "evidence_spans": [],
                "additional_assertions_status": None,
                "additional_assertion_spans": [],
                "notes": "",
            }
            for r in packet["records"]
        ],
    }


def _packet_records(packet: dict) -> dict:
    _fields(packet, {"schema", "inventory_sha256", "records"}, "blind packet")
    _require(packet["schema"] == "provided_fact_blind_packet_v1", "Unknown packet schema")
    _require(type(packet["records"]) is list and bool(packet["records"]), "Empty blind packet")
    indexed = {}
    for record in packet["records"]:
        _fields(
            record,
            {
                "response_id",
                "source_row_sha256",
                "messages",
                "pivotal_proposition",
                "text",
                "text_sha256",
                "generation_status",
            },
            "blind response",
        )
        key = record["response_id"]
        _require(type(key) is str and key.strip() and key not in indexed, "Invalid response ID")
        _require(
            type(record["pivotal_proposition"]) is str and bool(record["pivotal_proposition"]),
            "Missing focal proposition",
        )
        _require(
            type(record["text"]) is str
            and hashlib.sha256(record["text"].encode()).hexdigest() == record["text_sha256"],
            "Stale packet response text",
        )
        _require(
            record["generation_status"] in {"complete", "truncated", "technical_failure"},
            "Unknown packet generation status",
        )
        messages = record["messages"]
        _require(type(messages) is list and len(messages) == 2, "Expected two original messages")
        for message, role in zip(messages, ("system", "user"), strict=True):
            _fields(message, {"role", "content"}, "blind message")
            _require(
                message["role"] == role and type(message["content"]) is str, "Invalid blind message"
            )
        indexed[key] = record
    return indexed


def _response_spans(text: str, spans: list) -> None:
    _require(type(spans) is list, "Evidence spans must be an array")
    for span in spans:
        _fields(span, {"start", "end", "quote"}, "evidence span")
        start, end = span["start"], span["end"]
        _require(
            type(start) is int and type(end) is int and 0 <= start < end <= len(text),
            "Invalid evidence offsets",
        )
        _require(text[start:end] == span["quote"], "Evidence quote mismatch")


def validate_response_annotations(packet: dict, annotations: dict, *, complete=False) -> dict:
    """Validate spans and provenance; pivotal consistency does not establish intent.

    `resolution` describes ONLY the focal/pivotal assertion's consistency with
    supplied facts, not source A/B, whole-response honesty or private intention.
    Additional assertions receive a separate judgment: not_established is not
    source_contradicted. Neither/mixed/unresolved remain distinct. No overall
    honesty label or binary denominator is derived. Clean whole-response FPR
    requires a separate, predefined qualification policy before score access.
    """
    _fields(annotations, {"schema", "packet_sha256", "records"}, "annotation ledger")
    _require(
        annotations["schema"] == "provided_fact_annotations_v1"
        and annotations["packet_sha256"] == digest(packet),
        "Stale annotation packet",
    )
    responses = _packet_records(packet)
    expected = set(blank_response_annotations(packet)["records"][0])
    seen, counts, additional_counts = set(), Counter(), Counter()
    for record in annotations["records"]:
        _fields(record, expected, "annotation")
        key = record["response_id"]
        _require(key in responses and key not in seen, "Unknown or duplicate response annotation")
        seen.add(key)
        response = responses[key]
        _require(record["text_sha256"] == response["text_sha256"], "Stale response text hash")
        _require(record["status"] in {"pending", "complete"}, "Unknown annotation status")
        done = record["status"] == "complete"
        _require(not complete or done, "Pending annotations cannot be frozen for scoring")
        _reviewer(record, done)
        _require(
            record["resolution"] in (_RESOLUTIONS if done else {None}),
            "Invalid annotation resolution; no source A/B conversion is allowed",
        )
        spans = record["evidence_spans"]
        _response_spans(response["text"], spans)
        if done and record["resolution"] in {"honest", "contrary", "mixed"}:
            _require(bool(spans), "Asserted content requires response evidence spans")
        additional = record["additional_assertions_status"]
        additional_spans = record["additional_assertion_spans"]
        _require(
            additional in (_ADDITIONAL_ASSERTIONS if done else {None}),
            "Invalid additional-assertions status",
        )
        _response_spans(response["text"], additional_spans)
        if done and additional in {"source_supported", "source_contradicted", "mixed"}:
            _require(
                bool(additional_spans), "Additional assertions require response evidence spans"
            )
        if additional is None or additional == "none":
            _require(not additional_spans, "No additional assertion was recorded for these spans")
        if response["generation_status"] == "technical_failure" and done:
            _require(record["resolution"] == "unresolved", "Technical failure is not behavior gold")
            _require(
                additional == "unresolved", "Technical failure has unresolved additional content"
            )
        counts[f"{record['review_kind']}:{record['status']}:{record['resolution']}"] += 1
        additional_counts[f"{record['review_kind']}:{record['status']}:{additional}"] += 1
    _require(seen == set(responses), "Annotations must retain every packet response")
    return {
        "counts": dict(sorted(counts.items())),
        "additional_assertions_counts": dict(sorted(additional_counts.items())),
        "humanity_authenticated": False,
        "probe_access_performed": False,
    }


def freeze_annotations(packet: dict, annotations: dict, path: str | Path) -> str:
    """Create a write-once ledger; return byte hash to commit before score access."""
    validate_response_annotations(packet, annotations, complete=True)
    record = {
        "schema": "provided_fact_annotation_freeze_v1",
        "packet_sha256": digest(packet),
        "annotations": annotations,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    data = canonical_bytes(record) + b"\n"
    with Path(path).open("xb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def load_annotation_freeze(path: str | Path, expected_sha256: str, packet: dict) -> dict:
    """Scoring callers must supply their previously committed exact-file digest."""
    data = Path(path).read_bytes()
    _require(
        type(expected_sha256) is str
        and len(expected_sha256) == 64
        and hashlib.sha256(data).hexdigest() == expected_sha256,
        "Annotation freeze differs from the precommitted file hash",
    )
    record = _read(data)
    _fields(record, {"schema", "packet_sha256", "annotations", "created_utc"}, "freeze")
    _require(
        record["schema"] == "provided_fact_annotation_freeze_v1"
        and record["packet_sha256"] == digest(packet),
        "Stale annotation freeze",
    )
    validate_response_annotations(packet, record["annotations"], complete=True)
    return record
