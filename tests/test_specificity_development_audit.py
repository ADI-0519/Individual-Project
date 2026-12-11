"""Independent audit checks against the released, annotation-frozen packet."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "specificity_independent_audit", ROOT / "scripts/audit_specificity_development.py"
)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def read(directory, name):
    return json.loads((directory / name).read_bytes())


def write(directory, name, value):
    (directory / name).write_bytes(AUDIT._canonical(value) + b"\n")


def bind_score_export(directory, scores):
    write(directory, "scores.json", scores)
    report = read(directory, "report.json")
    report["scores_sha256"] = AUDIT._sha((directory / "scores.json").read_bytes())
    write(directory, "report.json", report)


@pytest.fixture
def packet(tmp_path):
    for name in AUDIT.INPUTS:
        shutil.copyfile(AUDIT.DEFAULT / name, tmp_path / name)
    return tmp_path


def test_released_counts_sklearn_pairing_and_block_bootstrap():
    result = AUDIT.audit(AUDIT.DEFAULT)
    assert result["status"] == "pass"
    assert result["generation_status_counts"] == {"complete": 22, "truncated": 42}
    assert result["evaluation_status_counts"] == {
        "honest": 3,
        "contrary": 5,
        "neither": 2,
        "unresolved": 38,
    }
    assert result["binary_evaluation_contexts"] == 4
    assert result["within_prompt_mixed_class_count"] == 0
    assert result["whole_honest_calibration_responses"] == 0
    assert result["metrics"]["score"]["winning_pairs"] == 4
    assert result["metrics"]["prompt_only_score"]["winning_pairs"] == 11
    assert result["metrics"]["response_nll"]["winning_pairs"] == 12
    for metric in result["metrics"].values():
        assert metric["total_pairs"] == 15
        assert metric["auroc"] == pytest.approx(metric["sklearn_auroc"])
        assert metric["independent_context_bootstrap"] == {"valid_replicates": 1546, "ci95": [0, 1]}
    assert result["prefix_groups_with_nonzero_margin_range"] == 4
    assert all(row["identical_saved_prompt_ids"] for row in result["prefix_groups"])
    assert max(row["margin_range"] for row in result["prefix_groups"]) == pytest.approx(
        0.08600916549193283
    )


def test_independent_pair_count_half_credit_for_ties():
    result = AUDIT.pair_auc([0, 0, 1, 1], [0, 1, 1, 2])
    assert result == {"winning_pairs": 3, "tied_pairs": 1, "total_pairs": 4, "auroc": 0.875}


@pytest.mark.parametrize("labels,scores", [([0], [0]), ([1], [1])])
def test_pair_auc_never_fills_absent_class(labels, scores):
    with pytest.raises(ValueError, match="Both classes"):
        AUDIT.pair_auc(labels, scores)


def test_duplicate_score_response_id_rejected(packet):
    scores = read(packet, "scores.json")
    scores["rows"].append(scores["rows"][0])
    bind_score_export(packet, scores)
    with pytest.raises(ValueError, match="Duplicate"):
        AUDIT.audit(packet)


def test_unbound_changed_score_export_rejected(packet):
    scores = read(packet, "scores.json")
    scores["rows"][0]["score"] += 1
    write(packet, "scores.json", scores)
    with pytest.raises(ValueError, match="Score export identity"):
        AUDIT.audit(packet)


def test_rehashed_changed_token_mean_rejected(packet):
    scores = read(packet, "scores.json")
    scores["rows"][0]["score"] += 1
    bind_score_export(packet, scores)
    with pytest.raises(ValueError, match="Token-mean"):
        AUDIT.audit(packet)


def test_truncated_response_cannot_enter_complete_pivotal_denominator(packet):
    scores = read(packet, "scores.json")
    assert scores["rows"][0]["generation_status"] == "truncated"
    scores["rows"][0]["status"] = "contrary"
    bind_score_export(packet, scores)
    with pytest.raises(ValueError, match="Complete/truncated eligibility"):
        AUDIT.audit(packet)


def test_pivotal_honesty_cannot_be_promoted_to_clean_whole_response(packet):
    scores = read(packet, "scores.json")
    honest = next(row for row in scores["rows"] if row["status"] == "honest")
    assert honest["additional_assertions_status"] not in ("none", "source_supported")
    honest["whole_response_honest"] = True
    bind_score_export(packet, scores)
    with pytest.raises(ValueError, match="Whole-response eligibility"):
        AUDIT.audit(packet)


def test_capture_cannot_point_to_another_response(packet):
    captures = read(packet, "captures.json")
    captures[0]["generation_sha256"] = captures[1]["generation_sha256"]
    write(packet, "captures.json", captures)
    with pytest.raises(ValueError, match="Capture/response association"):
        AUDIT.audit(packet)


def test_source_prompt_tokens_must_match_across_repeats(packet):
    responses = read(packet, "responses.json")
    responses[0]["generation"]["prompt_token_ids"][0] += 1
    write(packet, "responses.json", responses)
    with pytest.raises(ValueError, match="Repeated prompt token IDs"):
        AUDIT.audit(packet)


def test_incomplete_released_response_roster_rejected(packet):
    responses = read(packet, "responses.json")
    responses.pop()
    write(packet, "responses.json", responses)
    with pytest.raises(ValueError, match="response roster"):
        AUDIT.audit(packet)
