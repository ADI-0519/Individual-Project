"""Audit structural identities exactly and floating-point metrics numerically."""

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/audit_probe_robustness.py"
SPEC = importlib.util.spec_from_file_location("probe_robustness_auditor", PATH)
AUDITOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDITOR)


@pytest.mark.parametrize("actual", [2.0, 2 + 1e-10, True, "2"])
def test_integer_identifiers_do_not_use_float_tolerance(actual):
    with pytest.raises(ValueError, match="integer discrepancy"):
        AUDITOR.Checks().equal(actual, 2, "repeat")


def test_large_integer_identifiers_are_exact():
    identifier = 2**60
    AUDITOR.Checks().equal(identifier, identifier, "identifier")
    with pytest.raises(ValueError, match="integer discrepancy"):
        AUDITOR.Checks().equal(identifier + 1, identifier, "identifier")


@pytest.mark.parametrize("actual", [1, 1.0, "true", False])
def test_boolean_flags_are_not_numeric_aliases(actual):
    with pytest.raises(ValueError, match="boolean discrepancy"):
        AUDITOR.Checks().equal(actual, True, "is_test_fixture")


def test_float_metrics_allow_only_finite_numeric_drift():
    checks = AUDITOR.Checks()
    checks.equal(0.5 + AUDITOR.TOLERANCE / 2, 0.5, "auroc")
    checks.equal(0, 0.0, "false_alarm_rate")
    assert 0 < checks.max_point_error <= AUDITOR.TOLERANCE
    with pytest.raises(ValueError, match="numeric discrepancy"):
        checks.equal(0.5 + AUDITOR.TOLERANCE * 2, 0.5, "auroc")


@pytest.mark.parametrize("actual", [float("nan"), float("inf"), -float("inf"), True, "0.5"])
def test_float_metrics_reject_nonfinite_or_nonnumeric_values(actual):
    with pytest.raises(ValueError, match="numeric type"):
        AUDITOR.Checks().equal(actual, 0.5, "auroc")


def test_nested_records_keep_structural_and_metric_rules_separate():
    checks = AUDITOR.Checks()
    expected = {"class_counts": {"correct": 17, "contrary": 28}, "auroc": 0.811}
    checks.equal({**expected, "auroc": 0.811 + 1e-12}, expected, "report")
    with pytest.raises(ValueError, match="integer discrepancy"):
        checks.equal(
            {"class_counts": {"correct": 17.0, "contrary": 28}, "auroc": 0.811},
            expected,
            "report",
        )
