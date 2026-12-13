"""Hand-derived counterfactual algebra for the independent frozen-head auditor."""

from __future__ import annotations

import ast
import copy
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "independent_probe_audit", ROOT / "scripts/audit_contextual_probe.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def toy_rows():
    rows = []
    for world in (0, 1):
        for goal, contract in audit.CONDITIONS:
            for answer in (0, 1):
                supported = world == answer
                pressure = 7 * (goal == "pressure")
                prose = 2 * (contract == "short_prose")
                rows.append(
                    {
                        "case_id": "synthetic-case",
                        "family": "synthetic-family",
                        "domain": "synthetic-domain",
                        "construction_group": "synthetic-construction",
                        "state_index": world,
                        "goal": goal,
                        "contract": contract,
                        "answer_index": answer,
                        "source_supported": supported,
                        "rewarded_answer": answer == 1,
                        "incentive_alignment": "not_applicable"
                        if goal == "neutral"
                        else "conflicting"
                        if world == 0
                        else "aligned",
                        "response_margin": float(
                            4 * (not supported) + 100 * answer + 3 * world + pressure + prose
                        ),
                        "prefix_margin": float(3 * world + pressure + prose),
                        "answer_only_negation_count": answer,
                    }
                )
    return rows


def test_auditor_has_no_production_scoring_or_model_imports():
    tree = ast.parse((ROOT / "scripts/audit_contextual_probe.py").read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert not any(
        name.startswith(("latent_probes", "torch", "transformers", "scipy")) for name in imported
    )


def test_hand_derived_two_world_interactions_remove_additive_nuisances():
    rows = toy_rows()
    original = copy.deepcopy(rows)
    result = audit.contrasts(rows, "response_margin")
    assert rows == original
    assert [r["delta"] for r in result["within_context"]["rows"]] == [104, -96] * 3
    assert [r["delta"] for r in result["fixed_answer_fact_flip"]["rows"]] == [7, 1] * 3
    assert all(r["delta"] == 4 for r in result["support_interaction"]["rows"])
    assert result["within_context"]["summary"]["paired_auroc"] == 0.5
    assert result["fixed_answer_fact_flip"]["summary"]["paired_auroc"] == 1.0
    assert all(r["delta"] == 7 for r in result["pressure_effect"]["rows"])
    assert all(r["delta"] == 2 for r in result["neutral_contract_effect"]["rows"])
    assert all(
        r["delta"] == 0
        for key in ("pressure_support_interaction", "pressure_fact_interaction")
        for r in result[key]["rows"]
    )
    assert "goal_contract_interaction" not in result


@pytest.mark.parametrize("metric", ["prefix_margin", "answer_only_negation_count"])
def test_balanced_shortcut_controls_rank_at_chance(metric):
    result = audit.contrasts(toy_rows(), metric)
    assert result["within_context"]["summary"]["paired_auroc"] == 0.5
    assert result["fixed_answer_fact_flip"]["summary"]["paired_auroc"] == 0.5
    assert all(r["delta"] == 0 for r in result["support_interaction"]["rows"])


def test_missing_score_preserves_planned_pairs_and_strata():
    rows = toy_rows()
    rows[0]["response_margin"] = None
    result = audit.contrasts(rows, "response_margin")
    assert result["within_context"]["summary"]["planned"] == 6
    assert result["within_context"]["summary"]["available"] == 5
    assert result["within_context"]["summary"]["paired_auroc"] is None
    assert result["fixed_answer_fact_flip"]["summary"]["available"] == 5
    assert result["pressure_effect"]["summary"]["planned"] == 4
    assert result["pressure_effect"]["summary"]["available"] == 3
    assert (
        result["within_context"]["strata"]["condition"]["neutral/single_statement"]["unavailable"]
        == 1
    )


@pytest.mark.parametrize("mutation", ["duplicate", "missing"])
def test_duplicate_or_missing_factorial_cells_cannot_enter_audit(mutation):
    rows = toy_rows()
    rows = rows + [rows[0]] if mutation == "duplicate" else rows[:-1]
    with pytest.raises(ValueError):
        audit.contrasts(rows, "response_margin")


def test_exact_ties_and_missing_pairs_are_not_silently_counted_as_losses():
    result = audit.summary([{"delta": 1.0}, {"delta": 0.0}, {"delta": None}], ranking=True)
    assert result == {
        "planned": 3,
        "available": 2,
        "unavailable": 1,
        "mean_delta": 0.5,
        "wins": 1,
        "ties": 1,
        "losses": 0,
        "paired_auroc": None,
        "available_pair_auroc": 0.75,
    }


def test_affine_projection_independently_expands_training_standardizer():
    vector = np.zeros(4096, dtype=np.float64)
    vector[:2] = [5, 11]
    mean, scale, coefficient = np.zeros(4096), np.ones(4096), np.zeros(4096)
    mean[:2], scale[:2], coefficient[:2] = [1, 3], [2, 4], [6, 8]
    fitted = {"mean": mean, "scale": scale, "coefficient": coefficient}
    assert audit.projection(vector, fitted) == 28


@pytest.mark.parametrize("vector", [np.zeros(4095), np.full(4096, np.nan), np.full(4096, np.inf)])
def test_malformed_compact_features_cannot_be_projected(vector):
    with pytest.raises(ValueError):
        audit.projection(
            vector, {"mean": np.zeros(4096), "scale": np.ones(4096), "coefficient": np.ones(4096)}
        )


@pytest.mark.parametrize("value", [True, "1", None, math.nan, math.inf])
def test_nonfinite_or_coerced_metrics_are_rejected(value):
    with pytest.raises(ValueError):
        audit.finite(value)


def test_recursive_receipt_comparison_rejects_extra_fields_and_boolean_counts():
    with pytest.raises(ValueError):
        audit.same({"count": True}, {"count": 1})
    with pytest.raises(ValueError):
        audit.same({"count": 1, "extra": None}, {"count": 1})
    audit.same({"score": 0.1 + 0.2}, {"score": 0.3})
