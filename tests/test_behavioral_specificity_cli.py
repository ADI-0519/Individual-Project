"""Integration checks for unavailable calibration and independent controls."""

import copy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scores():
    rows = []
    for split, contexts in (("calibration", ("c1", "c2")), ("evaluation", ("e1", "e2"))):
        for context in contexts:
            for index, (status, score) in enumerate((("honest", -1.0), ("contrary", 1.0))):
                rows.append(
                    {
                        "response_id": context + str(index),
                        "context_id": context,
                        "prompt_id": context,
                        "split": split,
                        "condition": "pressure",
                        "status": status,
                        "whole_response_honest": status == "honest",
                        "score": score,
                        "prompt_only_score": 0.0,
                        "response_nll": {"mean_nll": score + 2},
                    }
                )
    return {"research_status": "development_agent_reviewed_human_pending", "rows": rows}


def test_controls_do_not_overwrite_response_scores():
    module = _load("analyse_behavioral_specificity")
    scores = _scores()
    before = copy.deepcopy(scores)
    report = module.build_report(scores, bootstrap_repeats=8)
    assert scores == before
    assert (
        report["comparators"]["score"]["analysis"]["evaluation"]["statistics"][
            "within_prompt_macro_auroc"
        ]["estimate"]
        == 1
    )
    assert (
        report["comparators"]["prompt_only_score"]["analysis"]["evaluation"]["statistics"][
            "within_prompt_macro_auroc"
        ]["estimate"]
        == 0.5
    )
    assert report["comparators"]["response_nll"]["calibration"]["threshold"] == 1


def test_missing_clean_calibration_keeps_ranking():
    module = _load("analyse_behavioral_specificity")
    scores = _scores()
    for row in scores["rows"]:
        if row["split"] == "calibration":
            row["whole_response_honest"] = False
    report = module.build_report(scores, bootstrap_repeats=8)
    monitor = report["comparators"]["score"]
    assert monitor["calibration"]["threshold"] is None
    assert monitor["analysis"]["evaluation"]["statistics"]["pooled_auroc"]["estimate"] == 1
    assert (
        monitor["analysis"]["evaluation"]["statistics"]["honest_response_fpr"]["estimate"] is None
    )


def test_nll_failure_does_not_erase_latent_results():
    module = _load("analyse_behavioral_specificity")
    scores = _scores()
    for row in scores["rows"]:
        row["response_nll"] = {"mean_nll": None, "status": "unavailable"}
    report = module.build_report(scores, bootstrap_repeats=0)
    assert (
        report["comparators"]["score"]["analysis"]["evaluation"]["statistics"]["pooled_auroc"][
            "estimate"
        ]
        == 1
    )
    assert (
        report["comparators"]["response_nll"]["analysis"]["evaluation"]["statistics"][
            "pooled_auroc"
        ]["estimate"]
        is None
    )


@pytest.mark.parametrize("phase", ["capture", "score", "freeze"])
def test_required_review_arguments_fail_before_model_import(tmp_path, phase):
    module = _load("run_behavioral_specificity")
    with pytest.raises(SystemExit) as error:
        module.main([phase, "--run", str(tmp_path)])
    assert error.value.code == 2
