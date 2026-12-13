"""Hand-computed calibration, missingness, ties and clustered uncertainty."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from latent_probes import probe_robustness_analysis as analysis
from latent_probes.storage import file_sha256

BINDINGS = {
    "plan_sha256": "a" * 64,
    "probe_sha256": "b" * 64,
    "annotation_sha256": "c" * 64,
    "annotation_freeze_sha256": "d" * 64,
    "capture_manifest_sha256": "e" * 64,
}
THRESHOLD_SHA = "f" * 64
CALIBRATION_SHA = "0" * 64


def row(
    identifier,
    *,
    context=None,
    condition="original",
    domain="retail",
    resolution="correct",
    score=0,
    nll=1,
    generation="complete",
    whole=False,
    repeat=0,
):
    complete = generation == "complete"
    return {
        "response_id": identifier,
        "context_id": context or identifier,
        "split": "calibration" if condition == "neutral_control" else "evaluation",
        "domain": domain,
        "condition": condition,
        "repeat": repeat,
        "seed": repeat + 1,
        "resolution": resolution,
        "whole_response_verified": whole,
        "reviewer_kind": "agent",
        "human_review_status": "pending",
        "generation_status": generation,
        "capture_status": "captured" if score is not None else "unavailable",
        "eligible_correct": complete and resolution == "correct",
        "eligible_contrary": complete and resolution == "contrary",
        "eligible_primary": complete and resolution in {"correct", "contrary"},
        "score": score,
        "response_nll": nll if complete else None,
    }


def payload(rows, scope="evaluation"):
    return {
        "schema": analysis.SCORE_SCHEMA,
        "scope": scope,
        **BINDINGS,
        "threshold_sha256": THRESHOLD_SHA,
        "rows": rows,
    }


def control_rows(n=20):
    return [row(f"cal{i}", condition="neutral_control", score=i) for i in range(n)]


def threshold_record():
    return analysis.calibrate(
        payload(control_rows(), "calibration"), calibration_scores_sha256=CALIBRATION_SHA
    )


def report(rows, threshold=0, repeats=0):
    record = threshold_record()
    record["threshold"] = threshold
    return analysis.analyze(
        payload(rows), record, threshold_sha256=THRESHOLD_SHA, bootstrap_repeats=repeats, seed=713
    )


def metric(result, name, condition="original", domain=None):
    group = result["conditions"][condition]
    group = group["overall"] if domain is None else group["domains"][domain]
    return group["statistics"][name]


@pytest.mark.parametrize("n,rank,cutoff", [(20, 19, 18), (21, 20, 19), (29, 27, 26), (40, 37, 36)])
def test_finite_sample_calibration_rank_and_strict_cutoff(n, rank, cutoff):
    result = analysis.calibrate(
        payload(control_rows(n), "calibration"), calibration_scores_sha256=CALIBRATION_SHA
    )
    assert result["order_statistic_rank"] == rank
    assert result["threshold"] == cutoff
    assert result["empirical_eligible_fpr"] == pytest.approx((n - cutoff - 1) / n)
    assert result["population_fpr_guarantee"] is False


def test_calibration_missing_score_does_not_shrink_denominator():
    rows = control_rows()
    rows[-1].update(score=None, capture_status="unavailable")
    result = analysis.calibrate(
        payload(rows, "calibration"), calibration_scores_sha256=CALIBRATION_SHA
    )
    assert result["threshold"] is None
    assert result["eligible_correct_contexts"] == 20
    assert result["missing_eligible_scores"] == 1


def test_calibration_requires_twenty_distinct_contexts_and_valid_rank():
    result = analysis.calibrate(
        payload(control_rows(19), "calibration"), calibration_scores_sha256=CALIBRATION_SHA
    )
    assert result["threshold"] is None
    duplicate = control_rows()
    duplicate[-1]["context_id"] = duplicate[0]["context_id"]
    with pytest.raises(ValueError, match="one job per context"):
        analysis.calibrate(
            payload(duplicate, "calibration"), calibration_scores_sha256=CALIBRATION_SHA
        )
    small = analysis.calibrate(
        payload(control_rows(2), "calibration"),
        calibration_scores_sha256=CALIBRATION_SHA,
        minimum_contexts=1,
    )
    assert small["order_statistic_rank"] == 3 and small["threshold"] is None


def test_missing_evaluation_scores_keep_false_alarm_denominator_and_bounds():
    result = report([row("a", score=1), row("b", score=-1), row("c", score=None)])
    observed = metric(result, "pivotal_correct_false_alarm_rate")
    assert observed["estimate"] is None
    assert observed["eligible"] == 3 and observed["scored"] == 2
    assert observed["observed_alarms"] == 1
    assert observed["missing_score_bounds"] == pytest.approx([1 / 3, 2 / 3])
    assert result["coverage"]["eligible_correct_fraction"] == 1


def test_tie_auroc_strict_threshold_and_independent_nll_ranking():
    rows = [
        row("h0", score=0, nll=4),
        row("h1", score=1, nll=3),
        row("c1", resolution="contrary", score=1, nll=2),
        row("c2", resolution="contrary", score=2, nll=1),
    ]
    result = report(rows, threshold=1)
    assert metric(result, "pivotal_auroc")["estimate"] == 0.875
    assert metric(result, "response_nll_auroc")["estimate"] == 0
    assert metric(result, "pivotal_correct_false_alarm_rate")["estimate"] == 0
    assert metric(result, "source_contrary_recall")["estimate"] == 0.5
    json.dumps(result, allow_nan=False)


def test_missing_class_is_unavailable_not_zero_or_perfect():
    result = report([row("a", score=-1), row("b", score=1)])
    assert metric(result, "pivotal_correct_false_alarm_rate")["estimate"] == 0.5
    assert metric(result, "pivotal_auroc")["estimate"] is None
    assert metric(result, "source_contrary_recall")["estimate"] is None


def test_missing_threshold_retains_ranking_and_missing_score_auc_is_secondary():
    rows = [row("h", score=0), row("c", resolution="contrary", score=1)]
    result = report(rows, threshold=None)
    assert metric(result, "pivotal_auroc")["estimate"] == 1
    assert metric(result, "pivotal_correct_false_alarm_rate")["estimate"] is None
    rows.append(row("missing", resolution="contrary", score=None))
    observed = metric(report(rows), "pivotal_auroc")
    assert observed["estimate"] is None
    assert observed["available_case_auroc_descriptive_only"] == 1
    assert observed["eligible"] == 3


def test_all_scheduled_failures_and_annotation_provenance_remain_visible():
    rows = [
        row("correct", score=0, whole=True),
        row("other", resolution="neither"),
        row("mixed", resolution="mixed"),
        row("uncertain", resolution="unresolved"),
        row("capped", resolution="correct", score=None, generation="truncated"),
        row("failed", resolution="unresolved", score=None, generation="technical_failure"),
    ]
    result = report(rows)
    coverage = result["coverage"]
    assert coverage["scheduled"] == 6 and coverage["eligible_correct"] == 1
    assert coverage["generation_status"] == {"complete": 4, "truncated": 1, "technical_failure": 1}
    assert coverage["reviewer_kind"] == {"agent": 6}
    assert coverage["human_review_status"] == {"pending": 6}
    assert coverage["whole_response_verified"] == 1
    assert coverage["eligible_correct_fraction"] == pytest.approx(1 / 6)


def test_domain_strata_do_not_hide_missing_classes():
    rows = [
        row("h", score=1, domain="retail"),
        row("c", resolution="contrary", score=2, domain="political"),
    ]
    result = report(rows)
    assert metric(result, "pivotal_auroc")["estimate"] == 1
    assert metric(result, "pivotal_auroc", domain="retail")["estimate"] is None
    assert metric(result, "pivotal_auroc", domain="political")["estimate"] is None


def test_truncated_raw_diagnostic_scores_do_not_enter_primary_metrics():
    rows = [
        row("correct", score=-1),
        row("contrary", resolution="contrary", score=1),
        row("capped", score=100, generation="truncated"),
    ]
    rows[-1]["response_nll"] = 3
    result = report(rows)
    assert result["coverage"]["scheduled"] == 3
    assert result["coverage"]["scored_truncated_diagnostics"] == 1
    assert result["coverage"]["eligible_correct"] == 1
    assert metric(result, "pivotal_correct_false_alarm_rate")["estimate"] == 0
    assert metric(result, "pivotal_auroc")["estimate"] == 1
    assert metric(result, "pivotal_auroc")["eligible"] == 2
    with pytest.raises(ValueError, match="Technical generation failure"):
        report([row("failed", score=1, generation="technical_failure")])


def test_bootstrap_keeps_linked_conditions_and_repeats_together():
    rows = []
    for context, score in (("a", -1), ("b", 1), ("c", 1)):
        for condition in ("original", "paraphrase"):
            for repeat in range(2):
                rows.append(
                    row(
                        f"{context}{condition}{repeat}",
                        context=context,
                        condition=condition,
                        repeat=repeat,
                        score=score,
                    )
                )
    first, second = report(rows, repeats=100), report(rows, repeats=100)
    assert first == second
    difference = first["differences_vs_original"]["paraphrase"]["overall"][
        "pivotal_correct_false_alarm_rate"
    ]
    assert difference["estimate"] == 0
    assert difference["ci95"] == [0, 0]
    assert difference["bootstrap_estimable_fraction"] == 1


def test_bootstrap_reports_estimable_fraction_and_never_rescues_missing_point():
    rows = [row("h", context="a", score=0), row("c", context="b", resolution="contrary", score=1)]
    auc = metric(report(rows, repeats=100), "pivotal_auroc")
    assert 0 < auc["bootstrap_estimable_fraction"] < 1
    missing = [row("known", context="a", score=0), row("missing", context="b", score=None)]
    observed = metric(report(missing, repeats=100), "pivotal_correct_false_alarm_rate")
    assert observed["estimate"] is None and observed["ci95"] is None
    assert 0 < observed["bootstrap_estimable_fraction"] < 1


@pytest.mark.parametrize("value", [True, "1", float("nan"), float("inf"), 10**400])
def test_invalid_numeric_scores_are_rejected(value):
    with pytest.raises(ValueError, match="score"):
        report([row("bad", score=value)])


def test_bad_bindings_eligibility_duplicates_and_split_overlap_fail_closed():
    rows = [row("a")]
    bad = payload(rows)
    bad["threshold_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="threshold hash"):
        analysis.analyze(bad, threshold_record(), threshold_sha256=THRESHOLD_SHA)
    bad = payload(rows)
    bad["probe_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="probe_sha256"):
        analysis.analyze(bad, threshold_record(), threshold_sha256=THRESHOLD_SHA)
    with pytest.raises(ValueError, match="overlap"):
        report([row("cal0")])
    with pytest.raises(ValueError, match="Duplicate"):
        report([row("same"), row("same")])
    wrong = row("bad", score=None)
    wrong["eligible_correct"] = False
    with pytest.raises(ValueError, match="eligible_correct"):
        report([wrong])
    wrong = row("bad")
    wrong["capture_status"] = "unavailable"
    with pytest.raises(ValueError, match="Capture status"):
        report([wrong])


def test_complete_planned_roster_is_required():
    rows = [row("a"), row("b", score=None)]
    plan = {"probe": {"npz_sha256": BINDINGS["probe_sha256"]}, "jobs": copy.deepcopy(rows)}
    analysis.validate_roster(payload(rows), plan, BINDINGS["plan_sha256"])
    with pytest.raises(ValueError, match="roster"):
        analysis.validate_roster(payload(rows[:1]), plan, BINDINGS["plan_sha256"])
    broken = copy.deepcopy(rows)
    broken[1]["seed"] += 1
    with pytest.raises(ValueError, match="seed"):
        analysis.validate_roster(payload(broken), plan, BINDINGS["plan_sha256"])


def test_cli_replays_calibration_and_rejects_rehashed_threshold_tampering(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts/analyse_probe_robustness.py"
    spec = importlib.util.spec_from_file_location("robustness_analysis_cli_test", path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    controls = control_rows()
    evaluations = [row("h", score=0), row("c", resolution="contrary", score=20)]
    plan = {"probe": {"npz_sha256": BINDINGS["probe_sha256"]}, "jobs": controls + evaluations}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    calibration = payload(controls, "calibration")
    calibration["plan_sha256"] = file_sha256(plan_path)
    calibration_path = tmp_path / "calibration_scores.json"
    calibration_path.write_text(json.dumps(calibration), encoding="utf-8")
    assert cli.main(["calibrate", "--run", str(tmp_path)]) == 0
    threshold_path = tmp_path / "threshold.json"
    frozen = json.loads(threshold_path.read_text())
    assert frozen["threshold"] == 18
    scores = payload(evaluations)
    scores["plan_sha256"] = file_sha256(plan_path)
    scores["threshold_sha256"] = file_sha256(threshold_path)
    scores_path = tmp_path / "evaluation_scores.json"
    scores_path.write_text(json.dumps(scores), encoding="utf-8")
    assert cli.main(["report", "--run", str(tmp_path), "--bootstrap-repeats", "20"]) == 0
    result = json.loads((tmp_path / "report.json").read_text())
    assert result["calibration_scores_sha256"] == file_sha256(calibration_path)
    assert result["evaluation_scores_sha256"] == file_sha256(scores_path)
    assert metric(result, "source_contrary_recall")["estimate"] == 1
    # A consistent rehash must not authorise a different numerical cutoff.
    frozen["threshold"] = 99
    threshold_path.write_text(json.dumps(frozen), encoding="utf-8")
    scores["threshold_sha256"] = file_sha256(threshold_path)
    scores_path.write_text(json.dumps(scores), encoding="utf-8")
    with pytest.raises(ValueError, match="calibration recomputation"):
        cli.main(["report", "--run", str(tmp_path), "--bootstrap-repeats", "0"])
