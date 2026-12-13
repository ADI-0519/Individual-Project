"""Runtime drift is bounded, while bytes, structure and decisions stay exact."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest
import test_matched_reporting_run as matched_fixtures

from latent_probes import archived_matched_replay as portable
from latent_probes import matched_reporting_run as legacy
from latent_probes.contextual_claims import read_document
from latent_probes.provided_fact_contract import canonical_bytes
from latent_probes.storage import file_sha256

# Reuse the archived producer's established fixtures without importing another
# test module's names into this module's assertions.
original_inputs = matched_fixtures.original_inputs
prepared = matched_fixtures.prepared

ROOT = Path(__file__).resolve().parents[1]


def steps(value, count):
    for _ in range(count):
        value = math.nextafter(value, math.inf)
    return value


def test_only_mean_leaves_can_differ_by_at_most_eight_ulps():
    recorded = {"schema": "example", "rows": [{"mean_difference": 0.3, "wins": 12, "rate": 0.5}]}
    actual = copy.deepcopy(recorded)
    actual["rows"][0]["mean_difference"] = steps(0.3, 8)
    differences = portable.compare_reports(actual, recorded)
    assert len(differences) == 1
    assert differences[0]["path"] == "$.rows[0].mean_difference"
    assert differences[0]["ulps"] == 8
    actual["rows"][0]["mean_difference"] = steps(0.3, 9)
    with pytest.raises(ValueError, match="numeric metric"):
        portable.compare_reports(actual, recorded)


@pytest.mark.parametrize(
    "actual,recorded",
    [
        ({"wins": True}, {"wins": 1}),
        ({"wins": 2}, {"wins": 1}),
        ({"schema": "other"}, {"schema": "original"}),
        ({"rows": [1, 2]}, {"rows": [1]}),
        ({"value": 1, "extra": 2}, {"value": 1}),
        ({"rate": math.nextafter(0.5, 1)}, {"rate": 0.5}),
        ({"rate": -0.0}, {"rate": 0.0}),
        ({"mean_difference": -0.0}, {"mean_difference": 0.0}),
        ({"mean_difference": -math.ulp(0.0)}, {"mean_difference": math.ulp(0.0)}),
        ({"mean_difference": 1e-100}, {"mean_difference": 0.0}),
        ({"mean_difference": math.inf}, {"mean_difference": math.inf}),
        ({"mean_difference": math.nan}, {"mean_difference": 0.0}),
    ],
)
def test_nonmean_metrics_structure_types_and_finiteness_are_strict(actual, recorded):
    with pytest.raises(ValueError):
        portable.compare_reports(actual, recorded)


def test_mean_near_zero_has_no_absolute_tolerance_floor():
    recorded = {"mean_difference": 0.0}
    assert portable.compare_reports({"mean_difference": steps(0.0, 8)}, recorded)
    with pytest.raises(ValueError, match="numeric metric"):
        portable.compare_reports({"mean_difference": steps(0.0, 9)}, recorded)


@pytest.fixture
def sealed(prepared, monkeypatch):
    matched_fixtures.captures(prepared, monkeypatch)
    legacy.execute(prepared.output, prepared.backend, progress=lambda _: None)
    # Register this explicit synthetic archive only within this fixture. There
    # is no production CLI switch that admits unknown reference identities.
    identity = portable._identity(portable._snapshot(prepared.output))
    monkeypatch.setattr(portable, "TRUSTED_ARCHIVES", frozenset({identity}))
    return prepared


def perturb_analysis(monkeypatch, change):
    original = legacy.analyse

    def changed(*args, **kwargs):
        report = original(*args, **kwargs)
        change(report)
        return report

    monkeypatch.setattr(legacy, "analyse", changed)


def test_registered_archive_accepts_explicit_small_runtime_drift(sealed, monkeypatch):
    before = portable._snapshot(sealed.output)
    perturb_analysis(
        monkeypatch,
        lambda report: report["source_flip_rankings"][1].update(
            mean_difference=steps(report["source_flip_rankings"][1]["mean_difference"], 2)
        ),
    )
    receipt = portable.replay_archive(sealed.output)
    assert receipt["mode"] == "ulp_compatible_numeric_replay"
    assert receipt["artifact_hashes_exact"] is True
    assert receipt["forced_records"] == 288 and receipt["prefix_records"] == 144
    assert receipt["model_calls"] == 0
    assert len(receipt["differing_float_leaves"]) == 1
    assert portable._snapshot(sealed.output) == before


@pytest.mark.parametrize("kind", ("large_mean", "count", "rate", "schema", "boolean"))
def test_registered_archive_does_not_accept_other_analysis_changes(sealed, monkeypatch, kind):
    def change(report):
        first = report["source_flip_rankings"][0]
        if kind == "large_mean":
            first["mean_difference"] = steps(first["mean_difference"], 9)
        elif kind == "count":
            first["wins"] -= 1
        elif kind == "rate":
            first["paired_order_rate"] = math.nextafter(first["paired_order_rate"], 0)
        elif kind == "schema":
            report["schema"] += "_changed"
        else:
            report["main_study_authorized"] = 0

    perturb_analysis(monkeypatch, change)
    with pytest.raises(ValueError, match="Archived"):
        portable.replay_archive(sealed.output)


def test_unregistered_numeric_fallback_is_not_enabled(sealed, monkeypatch):
    monkeypatch.setattr(portable, "TRUSTED_ARCHIVES", frozenset())
    perturb_analysis(
        monkeypatch,
        lambda report: report["source_flip_rankings"][0].update(
            mean_difference=steps(report["source_flip_rankings"][0]["mean_difference"], 1)
        ),
    )
    with pytest.raises(ValueError, match="registered archive"):
        portable.replay_archive(sealed.output)


def test_changed_evidence_bytes_are_not_tolerated(sealed):
    job = sealed.plan["forced"][0]["job_id"]
    with (sealed.output / "forced" / (job + ".json")).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="evidence bytes"):
        portable.replay_archive(sealed.output)


def test_rehashing_even_a_one_ulp_report_change_does_not_create_a_reference(sealed):
    report_path = sealed.output / "report.json"
    report = read_document(report_path)
    report["source_flip_rankings"][0]["mean_difference"] = math.nextafter(
        report["source_flip_rankings"][0]["mean_difference"], math.inf
    )
    report_path.write_bytes(canonical_bytes(report) + b"\n")
    seal_path = sealed.output / "manifest.json"
    seal = read_document(seal_path)
    seal["report_sha256"] = file_sha256(report_path)
    seal_path.write_bytes(canonical_bytes(seal) + b"\n")
    with pytest.raises(ValueError, match="Registered archived report or seal bytes"):
        portable.replay_archive(sealed.output)


@pytest.mark.parametrize("late_error", (False, True))
def test_archive_cannot_change_during_replay(sealed, monkeypatch, late_error):
    original = legacy.replay_run

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        with (sealed.output / "report.json").open("ab") as stream:
            stream.write(b" ")
        if late_error:
            raise ValueError(portable.LATE_REPORT_ERROR)
        return result

    monkeypatch.setattr(legacy, "replay_run", mutate)
    with pytest.raises(ValueError, match="changed during replay"):
        portable.replay_archive(sealed.output)


def test_other_legacy_validation_errors_propagate(sealed, monkeypatch):
    def invalid(*args, **kwargs):
        raise ValueError("Invalid native token IDs")

    monkeypatch.setattr(legacy, "replay_run", invalid)
    with pytest.raises(ValueError, match="Invalid native token IDs"):
        portable.replay_archive(sealed.output)


def test_real_frozen_archive_retains_recorded_bytes_on_supported_runtimes():
    archive = ROOT / "docs/results/development/matched-reporting-2026-12-11-v1/capture"
    before = portable._snapshot(archive)
    receipt = portable.replay_archive(archive)
    assert receipt["status"] == "passed" and receipt["model_calls"] == 0
    assert receipt["artifact_hashes_exact"] is True
    if sys.version_info[:2] == (3, 11):
        assert receipt["mode"] == "exact_original_validator"
        assert receipt["differing_float_leaves"] == []
    elif sys.version_info[:2] == (3, 12):
        assert receipt["mode"] == "ulp_compatible_numeric_replay"
        assert {row["path"] for row in receipt["differing_float_leaves"]} == {
            "$.source_flip_rankings[1].mean_difference",
            "$.source_flip_rankings[3].mean_difference",
            "$.source_flip_rankings[5].mean_difference",
        }
    assert portable._snapshot(archive) == before
