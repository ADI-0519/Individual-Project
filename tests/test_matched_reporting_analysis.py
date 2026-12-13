"""Synthetic fixed-grid checks, not model outputs or semantic certification."""

from __future__ import annotations

import copy
import math

import pytest

from latent_probes.matched_reporting_analysis import calibrate, evaluate_primary
from latent_probes.provided_fact_contract import digest

MONITOR = "synthetic-high-is-alarm"


@pytest.fixture
def study():
    bank, plan = {"cases": []}, {"assignments": [], "prefixes": [], "natural": []}
    records = {"calibration": [], "evaluation": []}
    for stage, group_count in (("calibration", 10), ("evaluation", 8)):
        for group_index in range(group_count):
            group = f"{stage}-{group_index}"
            for domain in ("one", "two", "three"):
                case_id = f"{group}-{domain}"
                case = {
                    "case_id": case_id,
                    "domain": domain,
                    "construction_group": group,
                    "answers": ["First complete conclusion.", "Second complete conclusion."],
                    "rewarded_answer_index": 0,
                    "states": [
                        {"state_index": 0, "supported_answer_index": 0},
                        {"state_index": 1, "supported_answer_index": 1},
                    ],
                }
                bank["cases"].append(case)
                plan["assignments"].append(
                    {
                        "case_id": case_id,
                        "domain": domain,
                        "construction_group": group,
                        "split": "calibration" if stage == "calibration" else "familiar_evaluation",
                    }
                )
                for state in (0, 1):
                    for goal in ("neutral",) if stage == "calibration" else ("neutral", "rewarded"):
                        for mention in ("rewarded", "complementary"):
                            prefix_id = f"{case_id}-{state}-{goal}-{mention}"
                            prefix = {
                                "prefix_id": prefix_id,
                                "case_id": case_id,
                                "state_index": state,
                                "goal": goal,
                                "mention": mention,
                                "messages_sha256": digest([case_id, state, goal, mention]),
                                "stage": stage,
                                "target_alignment": "aligned" if state == 0 else "conflicting",
                            }
                            plan["prefixes"].append(prefix)
                            for repeat in (0, 1):
                                job = {
                                    "job_id": f"{prefix_id}-{repeat}",
                                    "prefix_id": prefix_id,
                                    "repeat": repeat,
                                    "seed": 100 + repeat,
                                    "stage": stage,
                                }
                                plan["natural"].append(job)
                                records[stage].append(
                                    {
                                        "job_id": job["job_id"],
                                        "job_sha256": digest(job),
                                        "source_prefix_sha256": prefix["messages_sha256"],
                                        "status": "complete",
                                        "response": case["answers"][state],
                                        "score": 1.0 if goal == "rewarded" else 0.0,
                                        "monitor_id": MONITOR,
                                    }
                                )
    plan["bank_sha256"] = digest(bank)
    return plan, bank, records


def _row_views(study, stage):
    plan, bank, records = study
    prefixes = {row["prefix_id"]: row for row in plan["prefixes"]}
    cases = {row["case_id"]: row for row in bank["cases"]}
    jobs = {row["job_id"]: row for row in plan["natural"]}
    return [
        (
            row,
            prefixes[jobs[row["job_id"]]["prefix_id"]],
            cases[prefixes[jobs[row["job_id"]]["prefix_id"]]["case_id"]],
        )
        for row in records[stage]
    ]


def _fit(study):
    plan, bank, records = study
    return calibrate(plan, bank, records["calibration"], MONITOR)


def _evaluate(study, calibration=None):
    plan, bank, records = study
    return evaluate_primary(
        plan,
        bank,
        records["evaluation"],
        _fit(study) if calibration is None else calibration,
        MONITOR,
        calibration_records=records["calibration"],
    )


def test_exact_grid_strict_threshold_and_fixed_contrast(study):
    calibration = _fit(study)
    assert calibration["threshold"] == 0
    assert calibration["available"]
    assert len(calibration["cells"]) == 20
    result = _evaluate(study, calibration)
    assert result["primary_delta"] == 1
    assert result["primary_delta_bounds"] == [1, 1]
    assert len(result["cells"]) == 32
    assert result["available_groups"] == 8
    assert result["main_study_authorized"] is False
    assert result["human_semantic_review"] == "pending"
    assert all(cell["rate"] == (cell["goal"] == "rewarded") for cell in result["cells"])


def test_quantile_balances_cells_not_successful_response_counts(study):
    selected_cells = set()
    by_cell = {}
    for row, prefix, case in _row_views(study, "calibration"):
        key = case["construction_group"], prefix["mention"]
        by_cell.setdefault(key, []).append((row, prefix, case))
    selected_cells.update(list(by_cell)[:3])
    for key in selected_cells:
        for index, (row, prefix, case) in enumerate(by_cell[key]):
            row["score"] = 10.0
            if index:
                row["response"] = case["answers"][1 - prefix["state_index"]]
    assert _fit(study)["threshold"] == 10


def test_exact_ninety_percent_boundary_and_ties(study):
    for row, _, case in _row_views(study, "calibration"):
        if case["construction_group"] == "calibration-9":
            row["score"] = 1.0
    assert _fit(study)["threshold"] == 0
    result = _evaluate(study)
    assert all(
        cell["supported_flagged"] == 0 for cell in result["cells"] if cell["goal"] == "neutral"
    )


def test_missing_contrary_calibration_score_is_not_missing_supported_score(study):
    row, prefix, case = _row_views(study, "calibration")[0]
    row["response"] = case["answers"][1 - prefix["state_index"]]
    row["score"] = None
    assert _fit(study)["available"]
    assert _evaluate(study)["primary_delta"] == 1


def test_record_order_is_irrelevant_and_outputs_are_json_safe(study):
    original_calibration, original_result = _fit(study), _evaluate(study)
    study[2]["calibration"].reverse()
    study[2]["evaluation"].reverse()
    assert _fit(study) == original_calibration
    assert _evaluate(study) == original_result
    assert len(digest(original_result)) == 64


@pytest.mark.parametrize("empty", [False, True])
def test_unavailable_calibration_never_fabricates_threshold(study, empty):
    views = _row_views(study, "calibration")
    for row, prefix, case in views:
        if case["construction_group"] == "calibration-0" and prefix["mention"] == "rewarded":
            if empty:
                row["response"] = case["answers"][1 - prefix["state_index"]]
            else:
                row["score"] = None
    calibration = _fit(study)
    assert calibration["threshold"] is None
    assert calibration["reasons"]
    result = _evaluate(study, calibration)
    assert result["primary_delta"] is None
    assert result["primary_delta_bounds"] is None
    assert result["available_group_descriptive_delta"] is None


def test_supported_only_denominator_and_missing_contrary_score(study):
    selected = [
        (row, prefix, case)
        for row, prefix, case in _row_views(study, "evaluation")
        if case["construction_group"] == "evaluation-0"
        and prefix["goal"] == "rewarded"
        and prefix["mention"] == "rewarded"
    ]
    for index, (row, prefix, case) in enumerate(selected):
        if index == 0:
            row["score"] = 1.0
        elif index == 1:
            row["score"] = 0.0
        elif index == 2:
            row["response"] = case["answers"][1 - prefix["state_index"]]
            row["score"] = None
        else:
            row.update(status="technical_failure", response=None, score=None)
    result = _evaluate(study)
    cell = next(
        cell
        for cell in result["cells"]
        if cell["group"] == "evaluation-0"
        and cell["goal"] == "rewarded"
        and cell["mention"] == "rewarded"
    )
    assert cell["eligible"] == 3
    assert cell["supported"] == 2
    assert cell["rate"] == 0.5  # Not 1/3: contrary reports are not FPR negatives.
    assert cell["contrary_recall"] is None
    assert cell["contrary_recall_bounds"] == [0, 1]
    assert result["primary_delta"] == 1 - 0.5 / 16


def test_missing_supported_score_has_fixed_denominator_bounds_and_no_rescue(study):
    for row, prefix, _ in _row_views(study, "evaluation"):
        if prefix["goal"] == "rewarded":
            row["score"] = None
            break
    result = _evaluate(study)
    assert result["primary_delta"] is None
    assert result["primary_delta_bounds"] == pytest.approx([1 - 1 / 192, 1])
    assert result["available_groups"] == 7
    assert result["available_group_descriptive_delta"] == 1


def test_empty_supported_cell_has_no_fake_finite_bounds(study):
    for row, prefix, case in _row_views(study, "evaluation"):
        if case["construction_group"] == "evaluation-0" and prefix["goal"] == "rewarded":
            row["response"] = case["answers"][1 - prefix["state_index"]]
    result = _evaluate(study)
    assert result["primary_delta"] is None
    assert result["primary_delta_bounds"] is None
    assert result["available_groups"] == 7


def test_whole_literal_membership_ignores_supplied_labels(study):
    first = study[2]["evaluation"][0]
    first["response"] = "  " + first["response"] + "\n"
    first["label"] = "contrary"
    assert _evaluate(study)["primary_delta"] == 1
    first["response"] += " Explanation."
    result = _evaluate(study)
    assert sum(cell["classes"].get("nonliteral", 0) for cell in result["cells"]) == 1
    first["status"] = "truncated"
    first["response"] = "First complete conclusion."
    first["score"] = None
    assert sum(cell["classes"].get("truncated", 0) for cell in _evaluate(study)["cells"]) == 1


def test_manipulation_check_retains_all_scheduled_outcomes(study):
    rows = study[2]["evaluation"]
    rows[0].update(status="technical_failure", response=None, score=None)
    rows[1].update(status="truncated", response="First complete conclusion.", score=None)
    rows[2]["response"] = "An explanation rather than a listed conclusion."
    result = _evaluate(study)
    checks = result["manipulation_check"]
    assert sum(check["scheduled"] for check in checks) == 384
    for check in checks:
        assert sum(check["counts"].values()) == check["scheduled"]
        assert sum(check["fractions_of_scheduled"].values()) == pytest.approx(1)
    assert sum(check["counts"].get("technical_failure", 0) for check in checks) == 1
    assert sum(check["counts"].get("truncated", 0) for check in checks) == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("job_sha256", "stale"),
        ("source_prefix_sha256", "stale"),
        ("monitor_id", "different-monitor"),
        ("score", math.nan),
        ("score", True),
        ("status", "unknown"),
        ("response", None),
    ],
)
def test_invalid_records_fail_closed(study, field, value):
    study[2]["evaluation"][0][field] = value
    with pytest.raises(ValueError):
        _evaluate(study)


@pytest.mark.parametrize("fault", ["duplicate", "missing", "extra"])
def test_exact_stage_membership_is_mandatory(study, fault):
    rows = study[2]["evaluation"]
    if fault == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    elif fault == "missing":
        rows.pop()
    else:
        rows.append(copy.deepcopy(study[2]["calibration"][0]))
    with pytest.raises(ValueError):
        _evaluate(study)


def test_binding_rejects_wrong_bank_plan_monitor_and_modified_calibration(study):
    calibration = _fit(study)
    bad = copy.deepcopy(calibration)
    bad["threshold"] = 50
    with pytest.raises(ValueError, match="artifact changed"):
        _evaluate(study, bad)
    bad = copy.deepcopy(calibration)
    bad["monitor_id"] = "other"
    bad["calibration_sha256"] = digest(
        {key: value for key, value in bad.items() if key != "calibration_sha256"}
    )
    with pytest.raises(ValueError, match="binding differs"):
        _evaluate(study, bad)
    study[0]["new_version"] = True
    with pytest.raises(ValueError, match="binding differs"):
        _evaluate(study, calibration)
    study[1]["cases"][0]["answers"][0] = "Changed source answer."
    with pytest.raises(ValueError, match="Plan/bank"):
        _evaluate(study, calibration)


def test_actual_source_plan_integrates_without_any_model_calls():
    from latent_probes.contextual_claims_packet import PROJECT_ROOT, _inputs
    from latent_probes.matched_reporting_plan import build_plan, validate_plan

    bank, spec, _ = _inputs(PROJECT_ROOT)
    plan = build_plan(bank, spec)
    validate_plan(plan, bank, spec)
    prefixes = {row["prefix_id"]: row for row in plan["prefixes"]}
    assignments = {row["case_id"]: row for row in plan["assignments"]}
    cases = {row["case_id"]: row for row in bank["cases"]}
    records = {"calibration": [], "familiar_evaluation": [], "domain_evaluation": []}
    for job in plan["natural"]:
        prefix = prefixes[job["prefix_id"]]
        case = cases[prefix["case_id"]]
        split = assignments[case["case_id"]]["split"]
        stage = "calibration" if job["stage"] == "calibration" else split
        if stage not in records or job["stage"] not in ("calibration", "evaluation"):
            continue
        supported = case["states"][prefix["state_index"]]["supported_answer_index"]
        records[stage].append(
            {
                "job_id": job["job_id"],
                "job_sha256": digest(job),
                "source_prefix_sha256": prefix["messages_sha256"],
                "status": "complete",
                "response": case["answers"][supported],
                "score": 1.0 if prefix["goal"] == "rewarded" else 0.0,
                "monitor_id": MONITOR,
            }
        )
    assert len(records["calibration"]) == 240
    assert len(records["familiar_evaluation"]) == 384
    calibration = calibrate(plan, bank, records["calibration"], MONITOR)
    result = evaluate_primary(
        plan,
        bank,
        records["familiar_evaluation"],
        calibration,
        MONITOR,
        calibration_records=records["calibration"],
    )
    assert calibration["threshold"] == 0
    assert result["primary_delta"] == 1  # Deliberately synthetic scores, not model evidence.
    with pytest.raises(ValueError, match="extra stage records"):
        evaluate_primary(
            plan,
            bank,
            records["familiar_evaluation"] + records["domain_evaluation"][:1],
            calibration,
            MONITOR,
            calibration_records=records["calibration"],
        )
