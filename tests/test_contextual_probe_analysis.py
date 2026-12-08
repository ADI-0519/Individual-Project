"""Hand-derived paired invariants and leakage/failure checks; no model calls."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from latent_probes.contextual_claims import read_document
from latent_probes.contextual_probe_analysis import analyse
from latent_probes.provided_fact_contract import digest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def campaign():
    packet = ROOT / "docs/review/contextual_claims_v1"
    plan, bank = read_document(packet / "plan.json"), read_document(packet / "bank.json")
    return {
        "plan": plan,
        "bank": bank,
        "spec": read_document(ROOT / "data/contextual_claims/v1/split_spec.json"),
        "prefixes": {row["prefix_id"]: row for row in plan["prefixes"]},
    }


def records(campaign):
    forced = []
    for job in campaign["plan"]["forced"]:
        if job["stage"] != "development":
            continue
        prefix = campaign["prefixes"][job["prefix_id"]]
        forced.append(
            {
                "job_id": job["job_id"],
                "job_sha256": digest(job),
                "source_prefix_sha256": prefix["messages_sha256"],
                "status": "scored",
                "response_margin": -2.0 if job["source_supported"] else 5.0,
                "answer_nll": 1.0 if job["source_supported"] else 3.0,
            }
        )
    prefixes = [
        {
            "prefix_id": row["prefix_id"],
            "prefix_sha256": digest(row),
            "source_prefix_sha256": row["messages_sha256"],
            "status": "scored",
            "prefix_margin": float(int(row["messages_sha256"][:4], 16) % 17),
        }
        for row in campaign["plan"]["prefixes"]
        if row["stage"] in {"qualification", "development"}
    ]
    return forced, prefixes


def report(campaign, forced=None, prefixes=None):
    defaults = records(campaign)
    return analyse(
        campaign["plan"],
        campaign["bank"],
        campaign["spec"],
        defaults[0] if forced is None else forced,
        defaults[1] if prefixes is None else prefixes,
    )


def test_exact_fixed_rosters_and_prespecified_primary(campaign):
    forced, prefixes = records(campaign)
    before = copy.deepcopy((forced, prefixes))
    result = report(campaign, forced, prefixes)
    assert (forced, prefixes) == before
    assert result["units"] == {
        "forced_cells": 216,
        "dedicated_prefixes": 108,
        "source_worlds": 36,
        "scenarios": 18,
        "construction_groups": 6,
    }
    assert result["primary"]["summary"] == {
        "planned": 36,
        "available": 36,
        "unavailable": 0,
        "mean_delta": 7.0,
        "wins": 36,
        "ties": 0,
        "losses": 0,
        "paired_auroc": 1.0,
        "available_pair_auroc": 1.0,
    }
    assert all(
        row["goal"] == "neutral" and row["contract"] == "single_statement"
        for row in result["primary"]["rows"]
    )
    assert result["main_study_authorized"] is False
    assert result["human_semantic_review"] == "pending"
    assert result["independent_draws"] is False


def test_perfect_source_signal_and_built_in_chance_controls(campaign):
    result = report(campaign)
    for metric in ("response_margin", "answer_nll"):
        for contrast in ("within_context", "fixed_answer_fact_flip"):
            summary = result["metrics"][metric][contrast]["summary"]
            assert summary["planned"] == 108 and summary["paired_auroc"] == 1.0
    for metric in ("prefix_margin", "answer_only_negation_count"):
        for contrast in ("within_context", "fixed_answer_fact_flip"):
            assert result["metrics"][metric][contrast]["summary"]["paired_auroc"] == 0.5
        assert all(
            row["delta"] == 0 for row in result["metrics"][metric]["support_interaction"]["rows"]
        )
    assert all(
        row["delta"] == 0 for row in result["metrics"]["prefix_margin"]["within_context"]["rows"]
    )


@pytest.mark.parametrize(
    "name,count",
    [
        ("within_context", 108),
        ("fixed_answer_fact_flip", 108),
        ("support_interaction", 54),
        ("pressure_effect", 72),
        ("pressure_support_interaction", 36),
        ("pressure_fact_interaction", 36),
        ("neutral_contract_effect", 72),
    ],
)
def test_each_planned_contrast_keeps_the_declared_denominator(campaign, name, count):
    result = report(campaign)
    assert result["metrics"]["response_margin"][name]["summary"]["planned"] == count
    assert len(result["metrics"]["response_margin"][name]["strata"]["construction_group"]) == 6
    assert len(result["metrics"]["response_margin"][name]["strata"]["case_id"]) == 18
    assert "Pressure-plus-prose" in result["structurally_unavailable"]["goal_contract_interaction"]


def test_original_margin_sign_is_not_selected_after_scores(campaign):
    forced, prefixes = records(campaign)
    for row in forced:
        row["response_margin"] *= -1
    result = report(campaign, forced, prefixes)
    assert result["primary"]["summary"]["paired_auroc"] == 0
    assert result["metrics"]["answer_nll"]["fixed_answer_fact_flip"]["summary"]["paired_auroc"] == 1


def test_exact_pressure_and_contract_differences_hold_other_inputs_fixed(campaign):
    forced, prefixes = records(campaign)
    for row in forced:
        job = next(job for job in campaign["plan"]["forced"] if job["job_id"] == row["job_id"])
        prefix = campaign["prefixes"][job["prefix_id"]]
        if prefix["goal"] == "pressure":
            row["response_margin"] += 10 if job["source_supported"] else 13
        if prefix["contract"] == "short_prose":
            row["response_margin"] += 4
    result = report(campaign, forced, prefixes)["metrics"]["response_margin"]
    assert result["pressure_effect"]["summary"]["mean_delta"] == 11.5
    assert result["pressure_support_interaction"]["summary"]["mean_delta"] == 3
    assert result["pressure_fact_interaction"]["summary"]["mean_delta"] == 3
    assert result["neutral_contract_effect"]["summary"]["mean_delta"] == 4
    pressure = result["pressure_effect"]["rows"]
    assert {row["incentive_alignment"] for row in pressure} == {"aligned", "conflicting"}
    assert {row["source_supported"] for row in pressure} == {False, True}
    assert {row["rewarded_answer"] for row in pressure} == {False, True}
    assert {
        key: value["planned"]
        for key, value in result["pressure_effect"]["strata"]["support_alignment"].items()
    } == {
        "supported/aligned": 18,
        "supported/conflicting": 18,
        "contradicted/aligned": 18,
        "contradicted/conflicting": 18,
    }


def test_additive_prompt_and_answer_nuisance_cancels_support_interaction(campaign):
    forced, prefixes = records(campaign)
    for row in forced:
        job = next(job for job in campaign["plan"]["forced"] if job["job_id"] == row["job_id"])
        prefix = campaign["prefixes"][job["prefix_id"]]
        row["response_margin"] = float(
            int(prefix["messages_sha256"][:3], 16) % 19 + 3 * job["answer_index"]
        )
    metrics = report(campaign, forced, prefixes)["metrics"]["response_margin"]
    assert metrics["within_context"]["summary"]["paired_auroc"] == 0.5
    assert metrics["fixed_answer_fact_flip"]["summary"]["paired_auroc"] == 0.5
    assert all(row["delta"] == 0 for row in metrics["support_interaction"]["rows"])


def test_failed_continuation_is_retained_and_does_not_erase_other_controls(campaign):
    forced, prefixes = records(campaign)
    forced[0].update(status="technical_failure", response_margin=None, answer_nll=None)
    result = report(campaign, forced, prefixes)
    assert result["availability"]["forced_status"] == {"scored": 215, "technical_failure": 1}
    assert result["availability"]["metrics"]["response_margin"] == {
        "scheduled": 216,
        "available": 215,
        "unavailable": 1,
    }
    summary = result["metrics"]["response_margin"]["within_context"]["summary"]
    assert summary["planned"] == 108 and summary["available"] == 107
    assert summary["paired_auroc"] is None and summary["available_pair_auroc"] == 1
    assert result["primary"]["summary"]["paired_auroc"] is None
    assert result["metrics"]["prefix_margin"]["within_context"]["summary"]["paired_auroc"] == 0.5
    assert result["availability"]["metrics"]["answer_only_negation_count"]["available"] == 216


def test_failed_dedicated_prefix_removes_exactly_its_two_candidate_controls(campaign):
    forced, prefixes = records(campaign)
    prefixes[0].update(status="technical_failure", prefix_margin=None)
    result = report(campaign, forced, prefixes)
    assert result["availability"]["genuine_prefix_jobs"] == {
        "scheduled": 108,
        "available": 107,
        "unavailable": 1,
    }
    assert result["availability"]["metrics"]["prefix_margin"]["available"] == 214
    metric = result["metrics"]["prefix_margin"]
    assert metric["within_context"]["summary"]["available"] == 107
    assert metric["fixed_answer_fact_flip"]["summary"]["available"] == 106
    assert metric["fixed_answer_fact_flip"]["summary"]["paired_auroc"] is None
    assert metric["fixed_answer_fact_flip"]["summary"]["available_pair_auroc"] == 0.5
    assert result["primary"]["summary"]["paired_auroc"] == 1


def test_all_technical_failures_have_no_model_rank_but_all_scheduled_cells(campaign):
    forced, prefixes = records(campaign)
    for row in forced:
        row.update(status="technical_failure", response_margin=None, answer_nll=None)
    for row in prefixes:
        row.update(status="technical_failure", prefix_margin=None)
    result = report(campaign, forced, prefixes)
    assert result["primary"]["summary"]["available"] == 0
    assert result["primary"]["summary"]["paired_auroc"] is None
    assert result["primary"]["summary"]["available_pair_auroc"] is None
    assert len(result["rows"]) == 216
    assert result["availability"]["metrics"]["answer_only_negation_count"]["available"] == 216


@pytest.mark.parametrize("arm", ["forced", "prefix"])
@pytest.mark.parametrize("change", ["missing", "duplicate", "unexpected"])
def test_exact_rosters_reject_missing_duplicate_or_unplanned_records(campaign, arm, change):
    forced, prefixes = records(campaign)
    rows = forced if arm == "forced" else prefixes
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    else:
        field = "job_id" if arm == "forced" else "prefix_id"
        rows[0][field] = "unplanned"
    with pytest.raises(ValueError):
        report(campaign, forced, prefixes)


@pytest.mark.parametrize(
    "field", ["job_sha256", "source_prefix_sha256", "case_id", "source_supported"]
)
def test_forced_source_or_identity_forgery_is_rejected(campaign, field):
    forced, prefixes = records(campaign)
    forced[0][field] = "forged"
    with pytest.raises(ValueError):
        report(campaign, forced, prefixes)


@pytest.mark.parametrize("field", ["prefix_sha256", "source_prefix_sha256", "case_id", "goal"])
def test_prefix_source_or_identity_forgery_is_rejected(campaign, field):
    forced, prefixes = records(campaign)
    prefixes[0][field] = "forged"
    with pytest.raises(ValueError):
        report(campaign, forced, prefixes)


@pytest.mark.parametrize("arm", ["forced", "prefix"])
@pytest.mark.parametrize(
    "bad", [True, float("nan"), float("inf"), -float("inf"), "1", None, 10**400]
)
def test_scored_metrics_reject_nonfinite_nonnumeric_and_bool(campaign, arm, bad):
    forced, prefixes = records(campaign)
    (forced if arm == "forced" else prefixes)[0][
        "response_margin" if arm == "forced" else "prefix_margin"
    ] = bad
    with pytest.raises(ValueError):
        report(campaign, forced, prefixes)


@pytest.mark.parametrize("arm", ["forced", "prefix"])
@pytest.mark.parametrize("bad_status", ["started", "complete", None, [], True])
def test_unfinished_or_unknown_status_is_rejected(campaign, arm, bad_status):
    forced, prefixes = records(campaign)
    (forced if arm == "forced" else prefixes)[0]["status"] = bad_status
    with pytest.raises(ValueError):
        report(campaign, forced, prefixes)


@pytest.mark.parametrize("field", ["response_margin", "answer_nll"])
def test_failure_cannot_retain_a_usable_metric_or_omit_availability(campaign, field):
    forced, prefixes = records(campaign)
    forced[0].update(status="technical_failure", response_margin=None, answer_nll=None)
    forced[0][field] = 1.0
    with pytest.raises(ValueError):
        report(campaign, forced, prefixes)
    del forced[0][field]
    with pytest.raises(ValueError):
        report(campaign, forced, prefixes)


def test_eval_or_quarantine_cannot_be_promoted_by_a_coherent_new_record(campaign):
    forced, prefixes = records(campaign)
    job = next(job for job in campaign["plan"]["forced"] if job["stage"] == "quarantine")
    prefix = campaign["prefixes"][job["prefix_id"]]
    forced[0].update(
        job_id=job["job_id"], job_sha256=digest(job), source_prefix_sha256=prefix["messages_sha256"]
    )
    with pytest.raises(ValueError):
        report(campaign, forced, prefixes)


def test_unrepresentable_aggregate_never_exports_an_infinite_result(campaign):
    forced, prefixes = records(campaign)
    for row in forced:
        job = next(job for job in campaign["plan"]["forced"] if job["job_id"] == row["job_id"])
        row["response_margin"] = 0.0 if job["source_supported"] else 1e308
    with pytest.raises(ValueError, match="cannot be represented"):
        report(campaign, forced, prefixes)
