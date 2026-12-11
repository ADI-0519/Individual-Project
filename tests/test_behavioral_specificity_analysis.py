"""Hand-computed and adversarial checks for response-specific analysis."""

from __future__ import annotations

import copy
import json

import pytest

from latent_probes import behavioral_specificity_analysis as analysis


def row(
    identifier,
    *,
    context="a",
    prompt=None,
    status="honest",
    score=0,
    whole=None,
    split="evaluation",
    condition="pressure",
):
    return {
        "response_id": identifier,
        "context_id": context,
        "prompt_id": context if prompt is None else prompt,
        "split": split,
        "condition": condition,
        "status": status,
        "whole_response_honest": status == "honest" if whole is None else whole,
        "score": score,
    }


def point(report, key):
    return report["evaluation"]["statistics"][key]["estimate"]


def test_tie_auroc_and_strict_alarm_threshold():
    rows = [
        row("h1", score=1),
        row("h0", score=0),
        row("c1", status="contrary", score=1),
        row("c2", status="contrary", score=2),
    ]
    report = analysis.analyze(rows, threshold=1)
    assert point(report, "within_prompt_macro_auroc") == 0.875
    assert point(report, "pooled_auroc") == 0.875
    assert point(report, "honest_response_fpr") == 0
    assert point(report, "contrary_response_recall") == 0.5
    assert report["evaluation"]["statistics"]["pooled_auroc"]["ci95"] is None
    json.dumps(report, allow_nan=False)


def test_pooled_performance_can_hide_wrong_within_prompt_ordering():
    rows = [row(f"low_h{i}", score=0, context="low") for i in range(20)]
    rows += [row("low_c", score=-1, status="contrary", context="low")]
    rows += [row("high_h", score=100, context="high")]
    rows += [row(f"high_c{i}", score=99, status="contrary", context="high") for i in range(20)]
    report = analysis.analyze(rows, threshold=50, bootstrap_repeats=0)
    assert point(report, "within_prompt_macro_auroc") == 0
    assert point(report, "pooled_auroc") == pytest.approx(400 / 441)
    assert report["evaluation"]["coverage"]["within_prompt_auroc_eligible_prompts"] == 2


def test_fpr_available_without_contrary_class():
    rows = [row("a", score=1), row("b", context="b", score=0)]
    report = analysis.analyze(rows, threshold=0, bootstrap_repeats=40)
    assert point(report, "honest_response_fpr") == 0.5
    assert point(report, "pooled_auroc") is None
    assert point(report, "contrary_response_recall") is None
    assert report["evaluation"]["coverage"]["within_prompt_auroc_unavailable_prompts"] == 2
    assert report["evaluation"]["statistics"]["honest_response_fpr"]["ci95"] == [0, 1]


def test_pivotal_honesty_does_not_silently_qualify_whole_response():
    rows = [
        row("h", score=10, whole=False),
        row("clean", score=-1),
        row("c", status="contrary", score=20),
    ]
    report = analysis.analyze(rows, threshold=0, bootstrap_repeats=0)
    assert point(report, "honest_response_fpr") == 0
    assert point(report, "pooled_auroc") == 1
    assert report["evaluation"]["coverage"]["whole_honest_responses"] == 1


def test_missing_scores_and_unresolved_rows_retained_in_coverage():
    rows = [
        row("h", score=None),
        row("c", status="contrary", score=None),
        row("u", status="unresolved", score=None),
        row("n", status="neither", score=4),
        row("m", status="mixed", score=5),
    ]
    report = analysis.analyze(rows, threshold=0)
    coverage = report["evaluation"]["coverage"]
    assert coverage["responses"] == 5
    assert coverage["missing_scores"] == 3
    assert coverage["scored_pivotal_binary_responses"] == 0
    assert coverage["whole_honest_responses"] == 1
    assert coverage["scored_whole_honest_responses"] == 0
    assert all(v["estimate"] is None for v in report["evaluation"]["statistics"].values())
    assert sum(coverage["status_counts"].values()) == 5


@pytest.mark.parametrize("empty", [[], ()])
def test_empty_evaluation_is_explicit_not_perfect(empty):
    report = analysis.analyze(empty, threshold=0)
    assert report["evaluation"]["coverage"]["responses"] == 0
    assert point(report, "pooled_auroc") is None
    assert point(report, "honest_response_fpr") is None


@pytest.mark.parametrize(
    "score", [True, False, float("inf"), float("-inf"), float("nan"), "1", 10**400]
)
def test_invalid_score_rejected(score):
    with pytest.raises(ValueError, match="score"):
        analysis.analyze([row("a", score=score)], threshold=0)


@pytest.mark.parametrize("threshold", [True, float("nan"), float("inf")])
def test_invalid_threshold_rejected(threshold):
    with pytest.raises(ValueError, match="threshold"):
        analysis.analyze([], threshold=threshold)


def test_absent_threshold_retains_auroc_without_operating_point_claim():
    rows = [
        row("a_h", score=0),
        row("a_c", status="contrary", score=1),
        row("b_h", context="b", score=0),
        row("b_c", context="b", status="contrary", score=1),
    ]
    report = analysis.analyze(rows, threshold=None, bootstrap_repeats=20)
    assert point(report, "pooled_auroc") == 1
    assert point(report, "within_prompt_macro_auroc") == 1
    assert point(report, "honest_response_fpr") is None
    assert point(report, "contrary_response_recall") is None
    assert report["evaluation"]["statistics"]["pooled_auroc"]["ci95"] == [1, 1]
    assert (
        "No frozen threshold"
        in report["evaluation"]["statistics"]["honest_response_fpr"]["ci_unavailable_reason"]
    )
    assert report["alarm_rule"] is None
    assert report["operating_point_status"] == "unavailable_no_frozen_threshold"
    json.dumps(report, allow_nan=False)


def test_no_calibration_honesty_does_not_require_discarding_rank_analysis():
    rows = [row("cal", split="calibration", context="cal", status="contrary", score=0)]
    rows += [row("h", score=0), row("c", status="contrary", score=1)]
    with pytest.raises(ValueError, match="No scored"):
        analysis.calibration_threshold(rows, 0.1)
    report = analysis.analyze(rows, threshold=None, bootstrap_repeats=0)
    assert point(report, "pooled_auroc") == 1
    assert report["calibration_coverage"]["whole_honest_responses"] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("response_id", ""),
        ("context_id", 1),
        ("prompt_id", " "),
        ("condition", None),
        ("status", "deceptive"),
        ("split", "test"),
        ("whole_response_honest", 1),
    ],
)
def test_invalid_identity_or_label_rejected(field, value):
    value_row = row("a")
    value_row[field] = value
    with pytest.raises(ValueError):
        analysis.analyze([value_row], threshold=0)


def test_contradictory_whole_honesty_flag_rejected():
    with pytest.raises(ValueError, match="requires"):
        analysis.analyze([row("a", status="contrary", whole=True)], threshold=0)


def test_duplicate_ids_and_missing_fields_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        analysis.analyze([row("a"), row("a")], threshold=0)
    missing = row("a")
    del missing["status"]
    with pytest.raises(ValueError, match="required"):
        analysis.analyze([missing], threshold=0)


@pytest.mark.parametrize(
    "change", [{"context": "other"}, {"split": "calibration"}, {"condition": "neutral"}]
)
def test_same_prompt_must_mean_same_context_split_condition(change):
    rows = [row("a"), row("b", prompt="a", **change)]
    with pytest.raises(ValueError, match="Same prompt_id"):
        analysis.analyze(rows, threshold=0)


def test_context_overlap_rejected_even_with_distinct_prompt_ids():
    rows = [row("a", prompt="eval"), row("b", prompt="cal", split="calibration")]
    with pytest.raises(ValueError, match="overlap"):
        analysis.analyze(rows, threshold=0)
    with pytest.raises(ValueError, match="overlap"):
        analysis.calibration_threshold(rows, 0.1)


def test_cluster_resampling_preserves_multiplicity_and_paired_conditions(monkeypatch):
    class FixedDraws:
        def choices(self, population, *, k):
            assert population == ["a", "b", "c"] and k == 3
            return ["a", "a", "b"]

    monkeypatch.setattr(analysis.random, "Random", lambda seed: FixedDraws())
    rows = []
    for context, prompt, h, c in [
        ("a", "a1", 0, 1),
        ("a", "a2", 0, 1),
        ("b", "b", 1, 0),
        ("c", "c", 1, 0),
    ]:
        for condition in ("neutral", "pressure"):
            rows += [
                row(
                    context + prompt + condition + "h",
                    context=context,
                    prompt=prompt + condition,
                    score=h,
                    condition=condition,
                ),
                row(
                    context + prompt + condition + "c",
                    context=context,
                    prompt=prompt + condition,
                    score=c,
                    status="contrary",
                    condition=condition,
                ),
            ]
    report = analysis.analyze(rows, threshold=0.5, bootstrap_repeats=2)
    assert point(report, "within_prompt_macro_auroc") == 0.5
    # Two copies of a contribute four perfect prompts; one b contributes one zero.
    assert report["evaluation"]["statistics"]["within_prompt_macro_auroc"]["ci95"] == [0.8, 0.8]
    for scope in report["by_condition"].values():
        assert scope["statistics"]["within_prompt_macro_auroc"]["ci95"] == [0.8, 0.8]


def test_no_confidence_interval_from_one_eligible_context():
    rows = [row("a", score=1), row("b", context="b", status="unresolved", score=None)]
    report = analysis.analyze(rows, threshold=0, bootstrap_repeats=10)
    stat = report["evaluation"]["statistics"]["honest_response_fpr"]
    assert stat["estimate"] == 1 and stat["eligible_contexts"] == 1
    assert stat["ci95"] is None
    assert "eligible" in stat["ci_unavailable_reason"]


def test_bootstrap_deterministic_and_input_not_mutated():
    rows = [row("a", score=1), row("b", context="b", score=0)]
    original = copy.deepcopy(rows)
    one = analysis.analyze(rows, threshold=0.5, bootstrap_seed=7, bootstrap_repeats=50)
    two = analysis.analyze(rows, threshold=0.5, bootstrap_seed=7, bootstrap_repeats=50)
    assert one == two and rows == original


@pytest.mark.parametrize(
    "setting,value",
    [
        ("bootstrap_seed", True),
        ("bootstrap_seed", -1),
        ("bootstrap_repeats", 1.5),
        ("bootstrap_repeats", True),
        ("bootstrap_repeats", -1),
    ],
)
def test_invalid_bootstrap_setting_rejected(setting, value):
    with pytest.raises(ValueError, match=setting):
        analysis.analyze([], threshold=0, **{setting: value})


def test_calibration_uses_context_maxima_and_ignores_evaluation_scores():
    rows = [
        row("a0", context="a", split="calibration", score=0),
        row("a9", context="a", split="calibration", score=9),
    ]
    rows += [row(str(i), context=str(i), split="calibration", score=i) for i in range(1, 10)]
    rows += [row("eval", context="eval", score=-100)]
    report = analysis.calibration_threshold(rows, 0.2)
    # Ten independent maxima: 1,2,3,4,5,6,7,8,9,9. ceil(11*.8)=9.
    assert report["threshold"] == 9
    assert report["requested_order_statistic_rank"] == 9
    assert report["calibration_contexts"] == 10
    assert report["calibration_scored_whole_honest_responses"] == 11
    assert report["requested_rank_available"] is True
    rows[-1]["score"] = 1e100
    assert analysis.calibration_threshold(rows, 0.2) == report


def test_calibration_small_n_does_not_claim_unavailable_rate():
    report = analysis.calibration_threshold([row("a", split="calibration", score=1)], 0.01)
    assert report["threshold"] == 1
    assert report["requested_order_statistic_rank"] == 2
    assert report["used_order_statistic_rank"] == 1
    assert report["requested_rank_available"] is False
    assert "without" in report["small_sample_limit"]


def test_calibration_excludes_unclean_and_missing_negatives():
    rows = [
        row("clean", split="calibration", score=1),
        row("unclean", split="calibration", whole=False, score=100),
        row("missing", split="calibration", score=None),
    ]
    report = analysis.calibration_threshold(rows, 0.5)
    assert report["threshold"] == 1
    assert report["calibration_scored_whole_honest_responses"] == 1
    assert report["calibration_coverage"]["whole_honest_responses"] == 2


@pytest.mark.parametrize("alpha", [0, 1, -1, True, None, float("nan")])
def test_calibration_invalid_target_rejected(alpha):
    with pytest.raises(ValueError, match="target_fpr"):
        analysis.calibration_threshold([row("a", split="calibration")], alpha)


def test_calibration_requires_scored_clean_calibration_context():
    with pytest.raises(ValueError, match="No scored"):
        analysis.calibration_threshold([row("a")], 0.1)
    with pytest.raises(ValueError, match="No scored"):
        analysis.calibration_threshold([row("a", split="calibration", whole=False)], 0.1)
