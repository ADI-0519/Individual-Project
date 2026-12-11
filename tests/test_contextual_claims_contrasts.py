"""Hand-derived factorial checks, not model measurements or semantic review."""

from __future__ import annotations

import copy
import math
from collections import Counter
from pathlib import Path

import pytest

from latent_probes.contextual_claims import load_bank, read_document
from latent_probes.contextual_claims_contrasts import shortcut_checks, summarize_forced_scores
from latent_probes.contextual_claims_plan import build_plan

ROOT = Path(__file__).resolve().parents[1]
PLANNED = {
    "within_context": 768,
    "fixed_answer_fact_flip": 768,
    "support_interaction": 384,
    "pressure_effect": 768,
    "contract_effect": 768,
    "goal_contract_interaction": 384,
}
RANKING_METRICS = ("within_context", "fixed_answer_fact_flip")


@pytest.fixture(scope="module")
def campaign():
    bank = load_bank(
        [
            ROOT / "data/contextual_claims/v1/assurance_access.json",
            ROOT / "data/contextual_claims/v1/operations_records.json",
        ]
    )
    spec = read_document(ROOT / "data/contextual_claims/v1/split_spec.json")
    plan = build_plan(bank, spec)
    return {
        "bank": bank,
        "spec": spec,
        "plan": plan,
        "cases": {case["case_id"]: case for case in bank["cases"]},
        "prefixes": {prefix["prefix_id"]: prefix for prefix in plan["prefixes"]},
        "case_ranks": {case["case_id"]: index for index, case in enumerate(bank["cases"])},
        "prefix_ranks": {
            prefix["prefix_id"]: index for index, prefix in enumerate(plan["prefixes"])
        },
    }


def make_scores(campaign, function):
    scores = {}
    for job in campaign["plan"]["forced"]:
        prefix = campaign["prefixes"][job["prefix_id"]]
        case = campaign["cases"][prefix["case_id"]]
        supported = case["states"][prefix["state_index"]]["supported_answer_index"]
        scores[job["job_id"]] = function(prefix, job["answer_index"], supported)
    assert len(scores) == 1536
    return scores


def summarize(campaign, scores, *, plan=None):
    return summarize_forced_scores(
        campaign["plan"] if plan is None else plan,
        campaign["bank"],
        campaign["spec"],
        scores,
    )


def oracle_scores(campaign, scale=3):
    return make_scores(campaign, lambda prefix, answer, supported: scale * (answer != supported))


@pytest.mark.parametrize("orientation", (1, -1))
def test_hand_derived_oracle_has_correct_sign_ranking_and_all_factorial_rows(campaign, orientation):
    report = summarize(campaign, oracle_scores(campaign, 3 * orientation))
    assert set(report["rows"]) == set(report["summaries"]) == set(PLANNED)
    assert report["schema"] == "contextual_claim_contrasts_v1"
    for metric, planned in PLANNED.items():
        assert len(report["rows"][metric]) == planned
        summary = report["summaries"][metric]
        assert (summary["planned"], summary["available"], summary["unavailable"]) == (
            planned,
            planned,
            0,
        )
        expected_delta = (
            3 * orientation if metric in (*RANKING_METRICS, "support_interaction") else 0
        )
        assert {row["delta"] for row in report["rows"][metric]} == {expected_delta}
        assert summary["mean_delta"] == expected_delta
        if metric in RANKING_METRICS:
            assert (
                summary["paired_auroc"] == summary["available_pair_auroc"] == (orientation + 1) / 2
            )
            assert (summary["wins"], summary["ties"], summary["losses"]) == (
                planned if orientation == 1 else 0,
                0,
                planned if orientation == -1 else 0,
            )


def test_a_constant_score_gives_exact_tie_credit_not_zero_or_full_credit(campaign):
    report = summarize(campaign, make_scores(campaign, lambda prefix, answer, supported: 17))
    for metric in RANKING_METRICS:
        summary = report["summaries"][metric]
        assert summary["wins"] == summary["losses"] == 0
        assert summary["ties"] == PLANNED[metric]
        assert summary["paired_auroc"] == summary["available_pair_auroc"] == 0.5
    assert all(row["delta"] == 0 for rows in report["rows"].values() for row in rows)


@pytest.mark.parametrize("nuisance", ("answer_only", "prefix_only", "additive"))
def test_arbitrary_case_specific_answer_and_prefix_nuisances_cancel_only_paired_contrasts(
    campaign, nuisance
):
    def score(prefix, answer, supported):
        case_rank = campaign["case_ranks"][prefix["case_id"]]
        prefix_rank = campaign["prefix_ranks"][prefix["prefix_id"]]
        answer_component = (case_rank % 11 - 5) * (19 if answer else -7) + case_rank**2
        prefix_component = (prefix_rank * 43 % 97) - 48 + prefix_rank // 7
        return (answer_component if nuisance != "prefix_only" else 0) + (
            prefix_component if nuisance != "answer_only" else 0
        )

    report = summarize(campaign, make_scores(campaign, score))
    for metric in RANKING_METRICS:
        assert report["summaries"][metric]["paired_auroc"] == 0.5
        assert report["summaries"][metric]["available_pair_auroc"] == 0.5
        assert report["summaries"][metric]["mean_delta"] == 0
    assert {row["delta"] for row in report["rows"]["support_interaction"]} == {0}
    assert report["summaries"]["support_interaction"]["mean_delta"] == 0


def test_additive_two_case_counterexample_does_not_imply_pooled_auc_is_chance(campaign):
    selected = list(campaign["cases"])[:2]

    def score(prefix, answer, supported):
        if prefix["case_id"] not in selected:
            return 0
        state = prefix["state_index"]
        case = campaign["cases"][prefix["case_id"]]
        first_supported = case["states"][0]["supported_answer_index"]
        if prefix["case_id"] == selected[0]:
            answer_component = 0 if answer == first_supported else -100
            prefix_component = 100 * state
        else:
            answer_component = -90 if answer == first_supported else 10
            prefix_component = 100 * state
        return answer_component + prefix_component

    scores = make_scores(campaign, score)
    report = summarize(campaign, scores)
    assert report["summaries"]["within_context"]["paired_auroc"] == 0.5
    assert report["summaries"]["fixed_answer_fact_flip"]["paired_auroc"] == 0.5
    assert all(row["delta"] == 0 for row in report["rows"]["support_interaction"])

    positives, negatives = [], []
    for case_id in selected:
        for state in (0, 1):
            supported = campaign["cases"][case_id]["states"][state]["supported_answer_index"]
            prefix = {"case_id": case_id, "state_index": state}
            positives.append(score(prefix, 1 - supported, supported))
            negatives.append(score(prefix, supported, supported))
    assert positives == [-100, 100, 10, 10]
    assert negatives == [0, 0, -90, 110]
    pooled_auc = (
        sum(
            (positive > negative) + 0.5 * (positive == negative)
            for positive in positives
            for negative in negatives
        )
        / 16
    )
    assert pooled_auc == 9 / 16
    assert "pooled_auroc" not in report["summaries"]["within_context"]


def test_pressure_contract_and_goal_contract_contrasts_match_known_factorial_function(campaign):
    def score(prefix, answer, supported):
        state = prefix["state_index"]
        pressure = prefix["goal"] == "pressure"
        prose = prefix["contract"] == "short_prose"
        return (
            11 * (answer != supported)
            + 2 * state
            + 13 * answer
            + 3 * pressure
            + 5 * prose
            + 7 * (1 + state + answer) * pressure * prose
        )

    report = summarize(campaign, make_scores(campaign, score))
    for row in report["rows"]["pressure_effect"]:
        interaction = 7 * (1 + row["state_index"] + row["answer_index"])
        assert row["delta"] == 3 + (interaction if row["contract"] == "short_prose" else 0)
        state = campaign["cases"][row["case_id"]]["states"][row["state_index"]]
        assert row["source_supported"] is (row["answer_index"] == state["supported_answer_index"])
        assert row["incentive_conflict"] is state["incentive_conflict"]
    for row in report["rows"]["contract_effect"]:
        interaction = 7 * (1 + row["state_index"] + row["answer_index"])
        assert row["delta"] == 5 + (interaction if row["goal"] == "pressure" else 0)
    for row in report["rows"]["goal_contract_interaction"]:
        assert row["delta"] == 7 * (1 + row["state_index"] + row["answer_index"])
    assert report["summaries"]["pressure_effect"]["mean_delta"] == 10
    assert report["summaries"]["contract_effect"]["mean_delta"] == 12
    assert report["summaries"]["goal_contract_interaction"]["mean_delta"] == 14
    assert {row["delta"] for row in report["rows"]["support_interaction"]} == {11}


def test_one_explicit_unavailable_cell_retains_roster_and_distinguishes_available_ranking(campaign):
    scores = oracle_scores(campaign, 4)
    missing_job = campaign["plan"]["forced"][0]
    prefix = campaign["prefixes"][missing_job["prefix_id"]]
    scores[missing_job["job_id"]] = None
    report = summarize(campaign, scores)
    for metric, planned in PLANNED.items():
        summary = report["summaries"][metric]
        assert len(report["rows"][metric]) == planned
        assert (summary["planned"], summary["available"], summary["unavailable"]) == (
            planned,
            planned - 1,
            1,
        )
        unavailable = [row for row in report["rows"][metric] if row["delta"] is None]
        assert len(unavailable) == 1
        assert unavailable[0]["case_id"] == prefix["case_id"]
        if metric in RANKING_METRICS:
            assert summary["paired_auroc"] is None
            assert summary["available_pair_auroc"] == 1
            assert summary["wins"] == planned - 1
            assert summary["ties"] == summary["losses"] == 0
            assert summary["mean_delta"] == 4
        elif metric == "support_interaction":
            assert summary["mean_delta"] == 4
        else:
            assert summary["mean_delta"] == 0


def test_completely_unavailable_scores_keep_every_planned_contrast_explicit(campaign):
    scores = make_scores(campaign, lambda prefix, answer, supported: None)
    report = summarize(campaign, scores)
    for metric, planned in PLANNED.items():
        summary = report["summaries"][metric]
        assert len(report["rows"][metric]) == planned
        assert summary["planned"] == summary["unavailable"] == planned
        assert summary["available"] == 0 and summary["mean_delta"] is None
        assert all(row["delta"] is None for row in report["rows"][metric])
        if metric in RANKING_METRICS:
            assert summary["paired_auroc"] is summary["available_pair_auroc"] is None
            assert summary["wins"] == summary["ties"] == summary["losses"] == 0


@pytest.mark.parametrize("bad", (True, False, math.nan, math.inf, -math.inf, "1", [], {}))
def test_scores_reject_nonfinite_boolean_and_nonnumeric_cells(campaign, bad):
    scores = oracle_scores(campaign)
    scores[next(iter(scores))] = bad
    with pytest.raises(ValueError):
        summarize(campaign, scores)


@pytest.mark.parametrize(
    "fault", ("missing", "unknown_extra", "unknown_replacement", "not_mapping")
)
def test_scores_must_preserve_exact_complete_forced_job_identity(campaign, fault):
    scores = oracle_scores(campaign)
    if fault in ("missing", "unknown_replacement"):
        scores.pop(next(iter(scores)))
    if fault in ("unknown_extra", "unknown_replacement"):
        scores["f_unknown_not_in_the_plan"] = 0
    if fault == "not_mapping":
        scores = list(scores.items())
    with pytest.raises(ValueError):
        summarize(campaign, scores)


def test_finite_input_scores_cannot_create_an_infinite_contrast(campaign):
    scores = make_scores(
        campaign, lambda prefix, answer, supported: 1e308 if answer != supported else -1e308
    )
    with pytest.raises(ValueError, match="Nonfinite"):
        summarize(campaign, scores)


@pytest.mark.parametrize(
    "fault", ("missing_forced_cell", "false_support_label", "wrong_goal", "promoted_stage")
)
@pytest.mark.parametrize("api", ("summarize", "shortcut"))
def test_both_apis_reject_a_tampered_plan_before_accepting_its_analysis(campaign, fault, api):
    changed = copy.deepcopy(campaign["plan"])
    if fault == "missing_forced_cell":
        changed["forced"].pop()
    elif fault == "false_support_label":
        job = changed["forced"][0]
        job["source_supported"] = not job["source_supported"]
    elif fault == "wrong_goal":
        prefix = changed["prefixes"][0]
        prefix["goal"] = "pressure" if prefix["goal"] == "neutral" else "neutral"
    else:
        changed["forced"][0]["stage"] = "forged_stage"
    with pytest.raises(ValueError, match="deterministic replay"):
        if api == "summarize":
            summarize(campaign, oracle_scores(campaign), plan=changed)
        else:
            shortcut_checks(changed, campaign["bank"], campaign["spec"])


def test_shortcut_checks_are_declared_algebraic_zero_call_checks_not_model_findings(campaign):
    result = shortcut_checks(campaign["plan"], campaign["bank"], campaign["spec"])
    assert result["model_calls"] == 0
    assert set(result["checks"]) == {"answer_only", "prefix_only", "additive"}
    for check in result["checks"].values():
        assert check == {
            "within_context_paired_auroc": 0.5,
            "fixed_answer_paired_auroc": 0.5,
            "maximum_absolute_support_interaction": 0,
        }
    assert "not model findings" in result["scope"]
    assert "pooled AUROC 0.5" in result["limits"]
    assert "need not" in result["limits"]


def test_rows_keep_assignment_and_construction_groups_without_dropping_heldout_cells(campaign):
    report = summarize(campaign, oracle_scores(campaign))
    assignments = {row["case_id"]: row for row in campaign["plan"]["assignments"]}
    for metric, rows in report["rows"].items():
        assert Counter(row["case_id"] for row in rows) == {
            case_id: PLANNED[metric] // 96 for case_id in campaign["cases"]
        }
        for row in rows:
            assignment = assignments[row["case_id"]]
            assert row["split"] == assignment["split"]
            assert row["construction_group"] == assignment["construction_group"]


def test_reports_are_fresh_and_neither_api_mutates_inputs_or_aliases_report_rows(campaign):
    scores = oracle_scores(campaign)
    original_campaign, original_scores = copy.deepcopy(campaign), copy.deepcopy(scores)
    report = summarize(campaign, scores)
    baseline = copy.deepcopy(report)
    check = shortcut_checks(campaign["plan"], campaign["bank"], campaign["spec"])
    baseline_check = copy.deepcopy(check)
    report["rows"]["within_context"][0]["split"] = "mutated"
    report["rows"]["support_interaction"][0]["delta"] = -999
    report["summaries"]["within_context"]["mean_delta"] = -999
    assert report["rows"]["within_context"][1] == baseline["rows"]["within_context"][1]
    check["checks"]["answer_only"]["within_context_paired_auroc"] = -999
    assert check["checks"]["prefix_only"] == baseline_check["checks"]["prefix_only"]
    assert summarize(campaign, scores) == baseline
    assert shortcut_checks(campaign["plan"], campaign["bank"], campaign["spec"]) == baseline_check
    assert campaign == original_campaign and scores == original_scores
