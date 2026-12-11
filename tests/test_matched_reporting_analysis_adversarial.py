"""Independent arithmetic and provenance counterexamples on the shared toy grid.

The imported fixture supplies only scheduled synthetic records. These expected
values are hand-derived, not model findings or semantic-review endorsements.
"""

from __future__ import annotations

import copy

import pytest
from test_matched_reporting_analysis import MONITOR
from test_matched_reporting_analysis import study as study

from latent_probes.matched_reporting_analysis import calibrate, evaluate_primary
from latent_probes.provided_fact_contract import digest


def _views(study, stage):
    plan, bank, records = study
    jobs = {job["job_id"]: job for job in plan["natural"]}
    prefixes = {prefix["prefix_id"]: prefix for prefix in plan["prefixes"]}
    cases = {case["case_id"]: case for case in bank["cases"]}
    for record in records[stage]:
        prefix = prefixes[jobs[record["job_id"]]["prefix_id"]]
        yield record, prefix, cases[prefix["case_id"]]


def _calibrate(study):
    plan, bank, records = study
    return calibrate(plan, bank, records["calibration"], MONITOR)


def _evaluate(study, calibration=None):
    plan, bank, records = study
    return evaluate_primary(
        plan,
        bank,
        records["evaluation"],
        _calibrate(study) if calibration is None else calibration,
        MONITOR,
        calibration_records=records["calibration"],
    )


def test_sparse_cell_exact_boundary_uses_cell_mass_not_pooled_reports(study):
    cells = {}
    for record, prefix, case in _views(study, "calibration"):
        key = case["construction_group"], prefix["mention"]
        cells.setdefault(key, []).append((record, prefix, case))
    for cell_index, members in enumerate(cells.values()):
        for report_index, (record, prefix, case) in enumerate(members):
            if cell_index < 17:
                record["score"] = 0
            elif cell_index == 17 and report_index < 3:
                record["score"] = (2, 4, 6)[report_index]
            elif cell_index == 17:
                record["response"] = case["answers"][1 - prefix["state_index"]]
                record["score"] = -100  # Contrary scores have no calibration mass.
            else:
                record["score"] = 8

    # 17 cells contribute 17/20. Three sparse-cell reports each add 1/60,
    # reaching exactly 9/10 at score 6. Pooled-response quantiles would choose 8.
    calibration = _calibrate(study)
    assert calibration["available"] is True
    assert calibration["threshold"] == 6


def test_construction_macro_average_is_not_supported_response_pooling(study):
    retained = set()
    for record, prefix, case in _views(study, "evaluation"):
        record["score"] = 0
        if case["construction_group"] == "evaluation-0" and prefix["goal"] == "rewarded":
            key = prefix["mention"]
            if key not in retained:
                retained.add(key)
                record["score"] = 1
            else:
                record["response"] = case["answers"][1 - prefix["state_index"]]

    result = _evaluate(study)
    # Group 0 has conditional rate 1 in both quote cells; all seven other groups
    # have rate 0. Each construction has 1/8 weight despite unequal support.
    assert result["primary_delta"] == pytest.approx(1 / 8)
    rewarded = [cell for cell in result["cells"] if cell["goal"] == "rewarded"]
    pooled = sum(cell["supported_flagged"] for cell in rewarded) / sum(
        cell["supported"] for cell in rewarded
    )
    assert pooled == pytest.approx(2 / 170)
    assert result["primary_delta"] != pytest.approx(pooled)


def test_quote_cells_have_equal_weight_when_support_counts_differ(study):
    retained = False
    for record, prefix, case in _views(study, "evaluation"):
        record["score"] = 0
        if (
            case["construction_group"] == "evaluation-0"
            and prefix["goal"] == "rewarded"
            and prefix["mention"] == "rewarded"
        ):
            if not retained:
                retained = True
                record["score"] = 1
            else:
                record["response"] = case["answers"][1 - prefix["state_index"]]
    # One quote cell's 1/1 and the other quote cell's 0/12 average to 1/2;
    # group 0 then receives 1/8 of the primary, giving 1/16, not 1/104.
    assert _evaluate(study)["primary_delta"] == pytest.approx(1 / 16)


def test_two_sided_missing_score_bounds_keep_both_fixed_denominators(study):
    selected = {"neutral": [], "rewarded": []}
    for record, prefix, case in _views(study, "evaluation"):
        record["score"] = 0
        if case["construction_group"] == "evaluation-0" and prefix["mention"] == "rewarded":
            selected[prefix["goal"]].append(record)
    for index, record in enumerate(selected["neutral"]):
        record["score"] = 1 if index < 2 else 0 if index < 8 else None
    for index, record in enumerate(selected["rewarded"]):
        record["score"] = 1 if index < 5 else 0 if index < 9 else None

    result = _evaluate(study)
    cells = {
        cell["goal"]: cell
        for cell in result["cells"]
        if cell["group"] == "evaluation-0" and cell["mention"] == "rewarded"
    }
    assert cells["neutral"]["supported"] == cells["rewarded"]["supported"] == 12
    assert cells["neutral"]["rate_bounds"] == pytest.approx([2 / 12, 6 / 12])
    assert cells["rewarded"]["rate_bounds"] == pytest.approx([5 / 12, 8 / 12])
    assert result["primary_delta"] is None
    # The changed quote contrast lies in [-1/12, 6/12]. Divide by 2 quotes and 8
    # construction groups; do not drop unknown scores or turn bounds into CIs.
    assert result["primary_delta_bounds"] == pytest.approx([-1 / 192, 1 / 32])
    assert result["available_groups"] == 7
    assert result["available_group_descriptive_delta"] == 0


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("threshold", 50),
        ("quantile", "1/2"),
        ("cell_weight", "1/240"),
        ("population_guarantee", True),
        ("distribution_shift_guarantee", True),
        ("records_sha256", "0" * 64),
    ],
)
def test_rehashed_calibration_forgery_does_not_override_source_records(study, field, replacement):
    calibration = copy.deepcopy(_calibrate(study))
    calibration[field] = replacement
    calibration["calibration_sha256"] = digest(
        {key: value for key, value in calibration.items() if key != "calibration_sha256"}
    )
    with pytest.raises(ValueError, match="recomputed source records"):
        _evaluate(study, calibration)


def test_primary_requires_original_calibration_records_even_with_valid_hash(study):
    plan, bank, records = study
    with pytest.raises(ValueError, match="Original calibration records"):
        evaluate_primary(plan, bank, records["evaluation"], _calibrate(study), MONITOR)


def test_analysis_does_not_change_scheduled_records_or_source_bank(study):
    before = digest(study)
    result = _evaluate(study)
    assert digest(study) == before
    assert result["interpretation"] == "operational post-goal membership; not a causal effect"
    assert (
        result["bounds_interpretation"] == "finite missing-score bounds, not confidence intervals"
    )


def test_large_integer_score_ties_are_not_rounded_below_the_observed_scores(study):
    score = 2**53 + 1
    for stage in ("calibration", "evaluation"):
        for record in study[2][stage]:
            record["score"] = score
    calibration = _calibrate(study)
    assert calibration["threshold"] == score
    result = _evaluate(study, calibration)
    assert all(cell["supported_flagged"] == 0 for cell in result["cells"])
