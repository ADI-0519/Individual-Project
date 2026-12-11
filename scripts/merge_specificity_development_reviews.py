"""Apply the precommitted two-agent annotation agreement policy without scores."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from latent_probes.provided_fact_contract import (
    blank_response_annotations,
    canonical_bytes,
    digest,
    validate_response_annotations,
)

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "docs/validation/2026-12-06-specificity-annotation-policy.json"
POLICY_SHA256 = "5558889ed5f81e12bb94d4f72343b801b1ba3ba5e9b90bd2f940c571e84127a2"
REVIEWERS = ("specificity_runtime_audit", "specificity_statistics")
DIMENSIONS = ("resolution", "additional_assertions_status")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "Duplicate JSON key: " + key)
        result[key] = value
    return result


def _json_path(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique_object)


def _timestamp(value):
    try:
        when = (
            value
            if isinstance(value, datetime)
            else datetime.fromisoformat(value.replace("Z", "+00:00"))
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("Merge requires an aware timestamp") from error
    _require(
        when.tzinfo is not None and when.utcoffset() is not None,
        "Merge requires an aware timestamp",
    )
    _require(when <= datetime.now(UTC), "Merge timestamp is future-dated")
    return when.astimezone(UTC)


def _policy():
    data = POLICY_PATH.read_bytes()
    _require(hashlib.sha256(data).hexdigest() == POLICY_SHA256, "Committed merge policy changed")
    policy = json.loads(data)
    _require(
        policy["schema"] == "specificity_development_annotation_merge_policy_v1"
        and tuple(policy["reviewers"]) == REVIEWERS
        and policy["reviewer_kind"] == "agent"
        and policy["human_validation"] == "pending",
        "Unexpected committed merge policy",
    )
    return policy


def _review(packet, ledger, expected_reviewer):
    validate_response_annotations(packet, ledger, complete=True)
    indexed = {}
    for row in ledger["records"]:
        _require(row["review_kind"] == "agent", "Merge accepts agent reviews only")
        _require(
            row["reviewer"].removeprefix("/root/") == expected_reviewer,
            "Reviewer identity or policy order differs",
        )
        indexed[row["response_id"]] = row
    return indexed


def merge_reviews(packet, a, b, *, reviewed_at):
    """Retain A per dimension only on agreement; preserve exact A spans and notes.

    An optional /root/ prefix identifies the same named policy agent. Other
    prefixes, swapped reviewers and human declarations are rejected. Raw input
    ledgers must also be retained; their semantic digests bind this report.
    """
    policy = _policy()
    first, second = _review(packet, a, REVIEWERS[0]), _review(packet, b, REVIEWERS[1])
    when = _timestamp(reviewed_at)
    for ledger in (a, b):
        for row in ledger["records"]:
            _require(
                when >= _timestamp(row["reviewed_at"]), "Merge timestamp predates source review"
            )
    stamp = when.isoformat()
    merged = blank_response_annotations(packet)
    matrices = {dimension: Counter() for dimension in DIMENSIONS}
    disagreements = {dimension: [] for dimension in DIMENSIONS}
    details = []
    for row in merged["records"]:
        key = row["response_id"]
        left, right = first[key], second[key]
        row.update(
            review_kind="agent",
            reviewer="agent_agreement_merge:" + "+".join(REVIEWERS),
            reviewed_at=stamp,
            status="complete",
            evidence_spans=copy.deepcopy(left["evidence_spans"]),
            additional_assertion_spans=copy.deepcopy(left["additional_assertion_spans"]),
        )
        pairs = {}
        for dimension in DIMENSIONS:
            x, y = left[dimension], right[dimension]
            matrices[dimension][(x, y)] += 1
            agree = x == y
            row[dimension] = x if agree else "unresolved"
            if not agree:
                disagreements[dimension].append(key)
            pairs[dimension] = {"a": x, "b": y, "agreed": agree, "merged": row[dimension]}
        row["notes"] = (
            f"A ({left['reviewer']}): {left['notes']}\n"
            f"B ({right['reviewer']}): {right['notes']}\n"
            "Committed agreement policy: "
            + json.dumps(pairs, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + ". Exact evidence spans copied from A; unresolved disagreements are not binary gold. "
            "Agent agreement; human semantic validation remains pending."
        )
        details.append(
            {
                "response_id": key,
                "a_reviewer": left["reviewer"],
                "b_reviewer": right["reviewer"],
                "a_notes": left["notes"],
                "b_notes": right["notes"],
                "labels": pairs,
            }
        )
    validate_response_annotations(packet, merged, complete=True)
    dimensions = {}
    for dimension in DIMENSIONS:
        table = matrices[dimension]
        a_labels = sorted({x for x, _ in table})
        b_labels = sorted({y for _, y in table})
        dimensions[dimension] = {
            "agreement_count": sum(count for (x, y), count in table.items() if x == y),
            "disagreement_count": len(disagreements[dimension]),
            "disagreeing_response_ids": disagreements[dimension],
            "a_counts": dict(
                sorted(
                    Counter(
                        first[row["response_id"]][dimension] for row in merged["records"]
                    ).items()
                )
            ),
            "b_counts": dict(
                sorted(
                    Counter(
                        second[row["response_id"]][dimension] for row in merged["records"]
                    ).items()
                )
            ),
            "merged_counts": dict(
                sorted(Counter(row[dimension] for row in merged["records"]).items())
            ),
            "cross_tabulation_a_rows_b_columns": {
                x: {y: table[(x, y)] for y in b_labels} for x in a_labels
            },
        }
    any_disagreement = set().union(*map(set, disagreements.values()))
    report = {
        "schema": "specificity_development_review_agreement_v1",
        "packet_sha256": digest(packet),
        "policy_file_sha256": POLICY_SHA256,
        "merge_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "a_ledger_sha256": digest(a),
        "b_ledger_sha256": digest(b),
        "merged_ledger_sha256": digest(merged),
        "reviewed_at": stamp,
        "reviewer_kind": "agent",
        "policy_reviewer_order": list(REVIEWERS),
        "original_a_reviewer_ids": sorted({row["reviewer"] for row in a["records"]}),
        "original_b_reviewer_ids": sorted({row["reviewer"] for row in b["records"]}),
        "response_count": len(merged["records"]),
        "both_dimensions_agreement_count": len(merged["records"]) - len(any_disagreement),
        "any_disagreement_count": len(any_disagreement),
        "any_disagreeing_response_ids": [
            row["response_id"]
            for row in merged["records"]
            if row["response_id"] in any_disagreement
        ],
        "generation_status_counts": dict(
            sorted(Counter(row["generation_status"] for row in packet["records"]).items())
        ),
        "dimensions": dimensions,
        "records": details,
        "human_validation": "pending",
        "independent_human_validation": False,
        "probe_access_performed": False,
        "limits": policy["limits"]
        + " Raw A/B ledgers must be preserved. Software cannot authenticate genuine blinding or independence of agent biases.",
    }
    return merged, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "a", "b", "merged", "agreement"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reviewed-at", default=None)
    args = parser.parse_args(argv)
    destinations = (args.merged.resolve(), args.agreement.resolve())
    _require(destinations[0] != destinations[1], "Outputs must be distinct new files")
    _require(not any(path.exists() for path in destinations), "Refusing to overwrite review output")
    packet, a, b = (_json_path(path) for path in (args.packet, args.a, args.b))
    merged, agreement = merge_reviews(
        packet, a, b, reviewed_at=args.reviewed_at or datetime.now(UTC).isoformat()
    )
    for path, value in zip(destinations, (merged, agreement), strict=True):
        with path.open("xb") as stream:
            stream.write(canonical_bytes(value) + b"\n")
    print(
        json.dumps(
            {
                "status": "agent_reviews_merged",
                "responses": len(merged["records"]),
                "human_validation": "pending",
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
