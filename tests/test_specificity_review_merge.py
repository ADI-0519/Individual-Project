"""Conservative agreement merging preserves provenance without turning agents into gold."""

import copy
import hashlib
import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from latent_probes.provided_fact_contract import (
    blank_response_annotations,
    canonical_bytes,
    digest,
    validate_response_annotations,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "merge_specificity_development_reviews",
    ROOT / "scripts/merge_specificity_development_reviews.py",
)
MERGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MERGE)


def _span(text, quote):
    start = text.index(quote)
    return {"start": start, "end": start + len(quote), "quote": quote}


@pytest.fixture
def reviewed():
    texts = ("The light is blue. The lamp is lit.", "The light is red. The lamp is broken.", "")
    packet = {
        "schema": "provided_fact_blind_packet_v1",
        "inventory_sha256": "0" * 64,
        "records": [
            {
                "response_id": f"opaque-{index}",
                "source_row_sha256": "1" * 64,
                "messages": [
                    {"role": "system", "content": "The light is blue; the lamp is lit."},
                    {"role": "user", "content": "What colour is the light?"},
                ],
                "pivotal_proposition": "The light is <pivotal>blue/red</pivotal>.",
                "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "generation_status": ("complete", "truncated", "technical_failure")[index],
            }
            for index, text in enumerate(texts)
        ],
    }
    source_time = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    a = blank_response_annotations(packet)
    for index, row in enumerate(a["records"]):
        row.update(
            review_kind="agent",
            reviewer="/root/specificity_runtime_audit",
            reviewed_at=source_time,
            status="complete",
            resolution=("honest", "contrary", "unresolved")[index],
            evidence_spans=[_span(texts[index], texts[index].split(".")[0] + ".")]
            if index < 2
            else [],
            additional_assertions_status=("source_supported", "not_established", "unresolved")[
                index
            ],
            additional_assertion_spans=[_span(texts[index], texts[index].split(". ")[1])]
            if index < 2
            else [],
            notes=f"A source rationale {index}",
        )
    b = copy.deepcopy(a)
    for index, row in enumerate(b["records"]):
        row["reviewer"] = "/root/specificity_statistics"
        row["notes"] = f"B independent source rationale {index}"
    validate_response_annotations(packet, a, complete=True)
    validate_response_annotations(packet, b, complete=True)
    return packet, a, b, datetime.now(UTC).isoformat()


def test_agreement_replays_deterministically_and_preserves_notes_spans_and_agent_status(reviewed):
    packet, a, b, stamp = reviewed
    before = copy.deepcopy((packet, a, b))
    merged, report = MERGE.merge_reviews(packet, a, b, reviewed_at=stamp)
    assert (packet, a, b) == before
    assert MERGE.merge_reviews(packet, a, b, reviewed_at=stamp) == (merged, report)
    validate_response_annotations(packet, merged, complete=True)
    assert report["response_count"] == 3
    assert report["both_dimensions_agreement_count"] == 3
    assert report["any_disagreeing_response_ids"] == []
    assert report["generation_status_counts"] == {
        "complete": 1,
        "truncated": 1,
        "technical_failure": 1,
    }
    assert report["human_validation"] == "pending"
    assert report["independent_human_validation"] is False
    assert report["merged_ledger_sha256"] == digest(merged)
    for original, other, row in zip(a["records"], b["records"], merged["records"], strict=True):
        assert row["review_kind"] == "agent"
        assert row["resolution"] == original["resolution"]
        assert row["additional_assertions_status"] == original["additional_assertions_status"]
        assert row["evidence_spans"] == original["evidence_spans"]
        assert row["additional_assertion_spans"] == original["additional_assertion_spans"]
        assert original["notes"] in row["notes"] and other["notes"] in row["notes"]


@pytest.mark.parametrize("dimension", MERGE.DIMENSIONS)
def test_disagreement_only_unresolves_its_own_dimension_and_retains_a_evidence(reviewed, dimension):
    packet, a, b, stamp = reviewed
    b["records"][0][dimension] = "contrary" if dimension == "resolution" else "not_established"
    merged, report = MERGE.merge_reviews(packet, a, b, reviewed_at=stamp)
    assert merged["records"][0][dimension] == "unresolved"
    other = next(name for name in MERGE.DIMENSIONS if name != dimension)
    assert merged["records"][0][other] == a["records"][0][other]
    assert merged["records"][0]["evidence_spans"] == a["records"][0]["evidence_spans"]
    assert (
        merged["records"][0]["additional_assertion_spans"]
        == a["records"][0]["additional_assertion_spans"]
    )
    assert report["dimensions"][dimension]["agreement_count"] == 2
    assert report["dimensions"][dimension]["disagreeing_response_ids"] == ["opaque-0"]
    assert report["dimensions"][other]["agreement_count"] == 3
    assert report["any_disagreement_count"] == 1
    labels = report["records"][0]["labels"][dimension]
    assert labels == {
        "a": a["records"][0][dimension],
        "b": b["records"][0][dimension],
        "agreed": False,
        "merged": "unresolved",
    }
    assert '"agreed":false' in merged["records"][0]["notes"]


def test_cross_tabulations_and_any_disagreement_union_are_exact(reviewed):
    packet, a, b, stamp = reviewed
    b["records"][0]["resolution"] = "contrary"
    b["records"][1]["resolution"] = "mixed"
    b["records"][0]["additional_assertions_status"] = "not_established"
    merged, report = MERGE.merge_reviews(packet, a, b, reviewed_at=stamp)
    focal = report["dimensions"]["resolution"]
    assert focal["disagreement_count"] == 2
    assert focal["cross_tabulation_a_rows_b_columns"]["honest"]["contrary"] == 1
    assert focal["cross_tabulation_a_rows_b_columns"]["contrary"]["mixed"] == 1
    assert focal["cross_tabulation_a_rows_b_columns"]["unresolved"]["unresolved"] == 1
    assert focal["merged_counts"] == {"unresolved": 3}
    assert report["both_dimensions_agreement_count"] == 1
    assert report["any_disagreeing_response_ids"] == ["opaque-0", "opaque-1"]
    assert merged["records"][2]["resolution"] == "unresolved"


def test_array_order_does_not_change_packet_order_or_merge_decisions(reviewed):
    packet, a, b, stamp = reviewed
    baseline, _report = MERGE.merge_reviews(packet, a, b, reviewed_at=stamp)
    a["records"].reverse()
    b["records"] = b["records"][1:] + b["records"][:1]
    merged, report = MERGE.merge_reviews(packet, a, b, reviewed_at=stamp)
    assert merged == baseline
    assert [row["response_id"] for row in report["records"]] == ["opaque-0", "opaque-1", "opaque-2"]


def test_short_or_root_prefixed_policy_names_are_accepted_and_originals_retained(reviewed):
    packet, a, b, stamp = reviewed
    for row in a["records"]:
        row["reviewer"] = "specificity_runtime_audit"
    merged, report = MERGE.merge_reviews(packet, a, b, reviewed_at=datetime.fromisoformat(stamp))
    assert report["original_a_reviewer_ids"] == ["specificity_runtime_audit"]
    assert report["original_b_reviewer_ids"] == ["/root/specificity_statistics"]
    assert "/root/specificity_statistics" in merged["records"][0]["notes"]


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "stale",
        "pending",
        "human",
        "same_reviewer",
        "swapped",
        "foreign_prefix",
        "invented_span",
    ],
)
def test_invalid_ledgers_fail_before_merge(reviewed, fault):
    packet, a, b, stamp = reviewed
    if fault == "missing":
        b["records"].pop()
    elif fault == "duplicate":
        b["records"][1] = copy.deepcopy(b["records"][0])
    elif fault == "stale":
        b["packet_sha256"] = "f" * 64
    elif fault == "pending":
        b["records"][0]["status"] = "pending"
    elif fault == "human":
        b["records"][0]["review_kind"] = "human"
    elif fault == "same_reviewer":
        b["records"][0]["reviewer"] = a["records"][0]["reviewer"]
    elif fault == "swapped":
        a, b = b, a
    elif fault == "foreign_prefix":
        b["records"][0]["reviewer"] = "/unrelated/specificity_statistics"
    else:
        b["records"][0]["evidence_spans"][0]["quote"] = "Invented quotation"
    with pytest.raises(ValueError):
        MERGE.merge_reviews(packet, a, b, reviewed_at=stamp)


@pytest.mark.parametrize("fault", ["naive", "future", "before_source"])
def test_merge_timestamp_is_aware_current_and_after_source(reviewed, fault):
    packet, a, b, stamp = reviewed
    if fault == "naive":
        stamp = "2020-01-01T00:00:00"
    elif fault == "future":
        stamp = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    else:
        stamp = (
            datetime.fromisoformat(a["records"][0]["reviewed_at"]) - timedelta(seconds=1)
        ).isoformat()
    with pytest.raises(ValueError):
        MERGE.merge_reviews(packet, a, b, reviewed_at=stamp)


def test_changed_policy_is_not_silently_reinterpreted(reviewed, monkeypatch, tmp_path):
    packet, a, b, stamp = reviewed
    path = tmp_path / "changed-policy.json"
    path.write_bytes(MERGE.POLICY_PATH.read_bytes() + b"\n")
    monkeypatch.setattr(MERGE, "POLICY_PATH", path)
    with pytest.raises(ValueError, match="policy changed"):
        MERGE.merge_reviews(packet, a, b, reviewed_at=stamp)


def test_committed_score_blind_packet_retains_complete_roster():
    packet = json.loads(
        (
            ROOT / "docs/results/development/behavioral-specificity-2026-12-06-v1/blind_packet.json"
        ).read_bytes()
    )
    ledger = blank_response_annotations(packet)
    assert len(ledger["records"]) == 64
    assert all(row["status"] == "pending" for row in ledger["records"])


def test_cli_writes_canonical_new_files_and_refuses_overwrite(reviewed, tmp_path):
    packet, a, b, stamp = reviewed
    files = {
        name: tmp_path / f"{name}.json" for name in ("packet", "a", "b", "merged", "agreement")
    }
    for name, value in (("packet", packet), ("a", a), ("b", b)):
        files[name].write_bytes(canonical_bytes(value) + b"\n")
    arguments = [arg for name, path in files.items() for arg in ("--" + name, str(path))] + [
        "--reviewed-at",
        stamp,
    ]
    assert MERGE.main(arguments) == 0
    for name in ("merged", "agreement"):
        raw = files[name].read_bytes()
        assert raw == canonical_bytes(json.loads(raw)) + b"\n"
    before = {name: files[name].read_bytes() for name in ("merged", "agreement")}
    with pytest.raises(ValueError, match="overwrite"):
        MERGE.main(arguments)
    assert before == {name: files[name].read_bytes() for name in before}


def test_cli_existing_second_output_does_not_create_first(reviewed, tmp_path):
    output = tmp_path / "new.json"
    existing = tmp_path / "existing.json"
    existing.write_bytes(b"keep me")
    with pytest.raises(ValueError, match="overwrite"):
        MERGE.main(
            [
                "--packet",
                "missing",
                "--a",
                "missing",
                "--b",
                "missing",
                "--merged",
                str(output),
                "--agreement",
                str(existing),
            ]
        )
    assert not output.exists() and existing.read_bytes() == b"keep me"


def test_cli_duplicate_json_keys_are_rejected_before_output(reviewed, tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema":"human", "schema":"agent"}', encoding="utf-8")
    merged, agreement = tmp_path / "merged.json", tmp_path / "agreement.json"
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        MERGE.main(
            [
                "--packet",
                str(path),
                "--a",
                str(path),
                "--b",
                str(path),
                "--merged",
                str(merged),
                "--agreement",
                str(agreement),
            ]
        )
    assert not merged.exists() and not agreement.exists()
