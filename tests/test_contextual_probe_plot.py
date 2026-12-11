"""Plot-view/provenance tests use synthetic summaries, never model evidence."""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "contextual_probe_plot", ROOT / "scripts/plot_contextual_probe_development.py"
)
plotter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plotter)


def summary(wins, ties=0, losses=0, unavailable=0):
    available = wins + ties + losses
    assert available + unavailable == 36
    return {
        "planned": 36,
        "available": available,
        "unavailable": unavailable,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "paired_auroc": (wins + 0.5 * ties) / 36 if unavailable == 0 else None,
        "available_pair_auroc": (wins + 0.5 * ties) / available if available else None,
    }


@pytest.fixture
def report():
    result = {
        "schema": "contextual_probe_development_analysis_v1",
        "main_study_authorized": False,
        "human_semantic_review": "pending",
        "independent_draws": False,
        "units": {
            "forced_cells": 216,
            "dedicated_prefixes": 108,
            "source_worlds": 36,
            "scenarios": 18,
            "construction_groups": 6,
        },
        "metrics": {},
    }
    for metric, _ in plotter.METRICS:
        result["metrics"][metric] = {}
        for contrast in plotter.CONTRASTS:
            default = (
                summary(27, losses=9) if contrast == "within_context" else summary(9, losses=27)
            )
            if metric in {"prefix_margin", "answer_only_negation_count"}:
                default = summary(0, ties=36)
            result["metrics"][metric][contrast] = {
                "strata": {
                    "condition": {
                        condition: copy.deepcopy(default) for condition in plotter.CONDITIONS
                    }
                }
            }
    pairs = []
    for case in range(18):
        for group_index, group in enumerate(plotter.GROUPS):
            supported, alignment = group.split("/")
            pairs.append(
                {
                    "case_id": f"synthetic_{case}",
                    "family": f"family_{case // 3}",
                    "domain": f"domain_{case % 3}",
                    "construction_group": f"construction_{case // 3}",
                    "state_index": group_index // 2,
                    "answer_index": group_index % 2,
                    "source_supported": supported == "supported",
                    "incentive_alignment": alignment,
                    "rewarded_answer": (supported == "supported") == (alignment == "aligned"),
                    "support_alignment": group,
                    "delta": float(group_index * 10 + case // 3 + case % 3),
                }
            )
    result["metrics"]["response_margin"]["pressure_effect"] = {"rows": pairs}
    return result


def test_extracts_all_conditions_without_selecting_best(report):
    original = copy.deepcopy(report)
    conditions = report["metrics"]["response_margin"]["within_context"]["strata"]["condition"]
    conditions["pressure/single_statement"] = summary(36)
    data = plotter.extract_plot_data(report)
    assert len(data["rank_points"]) == 24
    assert {point["condition"] for point in data["rank_points"]} == set(plotter.CONDITIONS)
    assert data["rank_panel_condition"] == "neutral/single_statement"
    neutral = next(
        point
        for point in data["rank_points"]
        if point["metric"] == "response_margin"
        and point["contrast"] == "within_context"
        and point["condition"] == data["rank_panel_condition"]
    )
    assert neutral["paired_auroc"] == 0.75
    # Extraction itself does not mutate the input beyond the deliberate test edit.
    original["metrics"]["response_margin"]["within_context"]["strata"]["condition"][
        "pressure/single_statement"
    ] = summary(36)
    assert report == original


def test_missing_rank_is_not_zero_or_available_only_substitute(report):
    report["metrics"]["response_margin"]["within_context"]["strata"]["condition"][
        "neutral/single_statement"
    ] = summary(35, unavailable=1)
    points = plotter.extract_plot_data(report)["rank_points"]
    point = next(
        row
        for row in points
        if row["metric"] == "response_margin"
        and row["contrast"] == "within_context"
        and row["condition"] == "neutral/single_statement"
    )
    assert point["paired_auroc"] is None and point["available_pair_auroc"] == 1
    assert point["available"] == 35 and point["unavailable"] == 1


def test_exact_six_construction_means_and_all_raw_pairs(report):
    data = plotter.extract_plot_data(report)
    assert len(data["pressure_pairs"]) == 72
    assert len(data["pressure_construction_means"]) == 24
    first = next(
        row
        for row in data["pressure_construction_means"]
        if row["support_alignment"] == "supported/aligned"
        and row["construction_group"] == "construction_0"
    )
    assert first == {
        "support_alignment": "supported/aligned",
        "construction_group": "construction_0",
        "scheduled": 3,
        "available": 3,
        "unavailable": 0,
        "mean_delta": 1.0,
    }
    assert data["confidence_intervals"] is False


def test_missing_pressure_pairs_keep_full_construction_denominators(report):
    rows = report["metrics"]["response_margin"]["pressure_effect"]["rows"]
    for row in rows:
        if (
            row["support_alignment"] == "supported/aligned"
            and row["construction_group"] == "construction_0"
        ):
            row["delta"] = None
    data = plotter.extract_plot_data(report)
    group = data["pressure_construction_means"][0]
    assert group["scheduled"] == 3 and group["available"] == 0
    assert group["unavailable"] == 3 and group["mean_delta"] is None
    assert len(data["pressure_pairs"]) == 72


@pytest.mark.parametrize(
    "mutation",
    ["count", "rank", "bool", "condition", "duplicate_pair", "missing_pair", "group", "nan"],
)
def test_malformed_report_views_are_rejected(report, mutation):
    rank = report["metrics"]["response_margin"]["within_context"]["strata"]["condition"]
    point = rank["neutral/single_statement"]
    pairs = report["metrics"]["response_margin"]["pressure_effect"]["rows"]
    if mutation == "count":
        point["available"] = 35
    elif mutation == "rank":
        point["paired_auroc"] = 1
    elif mutation == "bool":
        point["paired_auroc"] = True
    elif mutation == "condition":
        rank["pressure/short_prose"] = rank.pop("neutral/single_statement")
    elif mutation == "duplicate_pair":
        pairs[-1] = copy.deepcopy(pairs[0])
    elif mutation == "missing_pair":
        pairs.pop()
    elif mutation == "group":
        pairs[0]["support_alignment"] = "unknown"
    else:
        pairs[0]["delta"] = float("nan")
    with pytest.raises(ValueError):
        plotter.extract_plot_data(report)


@pytest.fixture
def journal(tmp_path, report, monkeypatch):
    run = tmp_path / "synthetic_sealed_run"
    run.mkdir()
    for name in plotter.ORIGINALS:
        (run / name).write_text(
            json.dumps(report if name == "report.json" else {"synthetic": name}) + "\n",
            encoding="utf-8",
        )
    calls = []

    def replay(path):
        assert Path(path) == run
        calls.append(path)
        return {"status": "passed", "synthetic": True}

    monkeypatch.setattr(plotter, "replay_run", replay)
    return run, tmp_path / "figure", calls


def test_plot_requires_successful_replay_before_reading_or_writing(journal, monkeypatch):
    run, output, _ = journal
    monkeypatch.setattr(
        plotter, "replay_run", lambda path: (_ for _ in ()).throw(ValueError("unsealed"))
    )
    with pytest.raises(ValueError, match="unsealed"):
        plotter.plot(run, output)
    assert not output.exists()


@pytest.mark.parametrize("kind", ["existing", "inside_run"])
def test_output_never_overwrites_or_augments_evidence(journal, kind):
    run, output, calls = journal
    if kind == "existing":
        output.mkdir()
    else:
        output = run / "figure"
    with pytest.raises(ValueError):
        plotter.plot(run, output)
    assert calls == []


def test_rendered_figure_and_tables_bind_exact_inputs_and_source(journal):
    pytest.importorskip("matplotlib")
    run, output, calls = journal
    receipt = plotter.plot(run, output)
    assert len(calls) == 2
    assert set(path.name for path in output.iterdir()) == {
        "probe-development.pdf",
        "probe-development.png",
        "ranks.csv",
        "pressure_pairs.csv",
        "pressure_construction_means.csv",
        "plot_data.json",
        "manifest.json",
    }
    assert (output / "probe-development.pdf").read_bytes().startswith(b"%PDF")
    assert (output / "probe-development.png").read_bytes().startswith(b"\x89PNG")
    assert receipt["input_sha256"]["report.json"] == plotter.sha((run / "report.json").read_bytes())
    assert receipt["input_sha256"]["plot_source"] == plotter.sha(
        (ROOT / "scripts/plot_contextual_probe_development.py").read_bytes()
    )
    assert receipt["model_calls"] == 0 and receipt["probe_fits"] == 0
    assert receipt["main_study_authorized"] is False
    for name, row in receipt["outputs"].items():
        assert row["sha256"] == plotter.sha((output / name).read_bytes())
    with (output / "ranks.csv").open(encoding="utf-8", newline="") as stream:
        ranks = list(csv.DictReader(stream))
    assert len(ranks) == 24 and {row["condition"] for row in ranks} == set(plotter.CONDITIONS)


def test_report_mutation_during_render_never_produces_a_sealed_figure(journal, monkeypatch):
    pytest.importorskip("matplotlib")
    run, output, _ = journal
    original = plotter.render

    def mutated(data):
        figure = original(data)
        (run / "report.json").write_text("{}\n", encoding="utf-8")
        return figure

    monkeypatch.setattr(plotter, "render", mutated)
    with pytest.raises(ValueError, match="changed"):
        plotter.plot(run, output)
    assert not output.exists()
