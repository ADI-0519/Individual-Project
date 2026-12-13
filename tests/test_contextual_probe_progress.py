"""Four-slide provenance/layout tests with explicitly synthetic source data."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import struct
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "contextual_probe_progress_tests", ROOT / "scripts/build_contextual_probe_progress.py"
)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)
FIXTURE_SPEC = importlib.util.spec_from_file_location(
    "synthetic_probe_figure_fixture", ROOT / "tests/test_contextual_probe_plot.py"
)
figure_fixture = importlib.util.module_from_spec(FIXTURE_SPEC)
FIXTURE_SPEC.loader.exec_module(figure_fixture)


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def white_png():
    """A one-pixel standard-library image fixture, not a scientific figure."""

    def chunk(kind, value):
        return (
            struct.pack(">I", len(value))
            + kind
            + value
            + struct.pack(">I", zlib.crc32(kind + value))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
        + chunk(b"IEND", b"")
    )


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    run, figure = tmp_path / "synthetic_run", tmp_path / "synthetic_figure"
    run.mkdir()
    figure.mkdir()
    report = figure_fixture.report.__wrapped__()
    primary = copy.deepcopy(
        report["metrics"]["response_margin"]["fixed_answer_fact_flip"]["strata"]["condition"][
            "neutral/single_statement"
        ]
    )
    report["primary"] = {
        "metric": "response_margin",
        "contrast": "fixed_answer_fact_flip",
        "condition": "neutral/single_statement",
        "summary": primary,
    }
    report["availability"] = {"forced_status": {"scored": 216}, "prefix_status": {"scored": 108}}
    for name in builder.ORIGINALS:
        write(run / name, report if name == "report.json" else {"synthetic": name})
    plotter = builder.load_module(builder.PLOTTER)
    data = plotter.extract_plot_data(report)
    for name in builder.FIGURE_OUTPUTS:
        if name == "probe-development.png":
            (figure / name).write_bytes(white_png())
        elif name == "plot_data.json":
            write(figure / name, data)
        else:
            (figure / name).write_bytes(b"Explicit synthetic placeholder; not research evidence\n")
    manifest = {
        "schema": "contextual_probe_figure_manifest_v1",
        "status": "complete",
        "main_study_authorized": False,
        "human_semantic_review": "pending",
        "model_calls": 0,
        "probe_fits": 0,
        "rank_rows": 24,
        "pressure_pair_rows": 72,
        "construction_mean_rows": 24,
        "caption": plotter.CAPTION,
        "input_sha256": {
            name: builder.sha((run / name).read_bytes()) for name in builder.ORIGINALS
        },
        "outputs": {
            name: {
                "sha256": builder.sha((figure / name).read_bytes()),
                "bytes": (figure / name).stat().st_size,
            }
            for name in builder.FIGURE_OUTPUTS
        },
    }
    manifest["input_sha256"]["plot_source"] = builder.sha(builder.PLOTTER.read_bytes())
    write(figure / "manifest.json", manifest)
    calls = []
    monkeypatch.setattr(builder, "replay_run", lambda path: calls.append(path))
    return run, figure, tmp_path / "meeting", report, data, calls


def test_all_controls_and_fixed_primary_are_read_without_positive_interpretation(inputs):
    run, figure, _, _, _, calls = inputs
    report, data, _ = builder.load_inputs(run, figure)
    meeting = builder.meeting_data(report, data)
    assert len(calls) == 1
    assert meeting["primary"]["paired_auroc"] == 0.25
    assert meeting["slides"] == 4 and meeting["author"] == "Aditya Ranjan"
    assert meeting["project"] == "Latent Probes and Listener Beliefs"
    assert len(meeting["neutral_rank_points"]) == 8
    assert meeting["main_study_authorized"] is False
    positive = copy.deepcopy(report)
    positive["primary"]["summary"]["paired_auroc"] = 1.0
    assert builder.meeting_data(positive, data)["claim"] == meeting["claim"]
    assert "not a completed deception detector" in meeting["claim"]


@pytest.mark.parametrize("kind", ["source", "report", "image", "roster", "data", "scope"])
def test_figure_input_mismatches_fail_before_any_export(inputs, kind):
    run, figure, output, _, _, _ = inputs
    path = figure / "manifest.json"
    manifest = json.loads(path.read_bytes())
    if kind == "source":
        manifest["input_sha256"]["plot_source"] = "0" * 64
    elif kind == "report":
        manifest["input_sha256"]["report.json"] = "0" * 64
    elif kind == "image":
        (figure / "probe-development.png").write_bytes(b"changed")
    elif kind == "roster":
        (figure / "extra.json").write_text("{}", encoding="utf-8")
    elif kind == "scope":
        manifest["main_study_authorized"] = True
    else:
        data_path = figure / "plot_data.json"
        data = json.loads(data_path.read_bytes())
        data["rank_points"][0]["paired_auroc"] = 1
        write(data_path, data)
        manifest["outputs"]["plot_data.json"] = {
            "sha256": builder.sha(data_path.read_bytes()),
            "bytes": data_path.stat().st_size,
        }
    write(path, manifest)
    with pytest.raises(ValueError):
        builder.build(run, figure, output)
    assert not output.exists()


def test_failed_scientific_replay_cannot_produce_slides(inputs, monkeypatch):
    run, figure, output, _, _, _ = inputs

    def failed(path):
        raise ValueError("not a sealed scientific run")

    monkeypatch.setattr(builder, "replay_run", failed)
    with pytest.raises(ValueError, match="sealed"):
        builder.build(run, figure, output)
    assert not output.exists()


@pytest.mark.parametrize("place", ["existing", "inside_run", "inside_figure"])
def test_output_preserves_prior_exports_and_sealed_inputs(inputs, place):
    run, figure, output, _, _, calls = inputs
    if place == "existing":
        output.mkdir()
    elif place == "inside_run":
        output = run / "meeting"
    else:
        output = figure / "meeting"
    with pytest.raises(ValueError):
        builder.build(run, figure, output)
    assert calls == []


def presentation_dependencies():
    pytest.importorskip("pptx")
    pytest.importorskip("reportlab")
    style = builder.load_module(builder.RENDERER)
    try:
        style._register_fonts()
    except RuntimeError as error:
        pytest.skip(str(error))


def test_exact_four_editable_slides_matching_pdf_and_bound_manifest(inputs):
    presentation_dependencies()
    from pptx import Presentation

    run, figure, output, _, _, calls = inputs
    result = builder.build(run, figure, output)
    assert len(calls) == 2
    assert result["slides"] == 4 and result["model_calls"] == 0
    assert result["main_study_authorized"] is False
    presentation = Presentation(str(output / "Progress-2-contextual-probe.pptx"))
    assert len(presentation.slides) == 4
    text = [
        "\n".join(shape.text for shape in slide.shapes if shape.has_text_frame)
        for slide in presentation.slides
    ]
    assert "Aditya Ranjan" in text[0] and "Latent Probes and Listener Beliefs" in text[0]
    assert "0.250" in text[1] and "Genuine prefix" in text[1] and "Weak lexical count" in text[1]
    assert (
        "CURRENT STATE" in text[1]
        and "CURRENT BARRIERS" in text[2]
        and "PLANNED NEXT STEPS" in text[3]
    )
    assert "private belief" in text[2] and "CREATE" in text[3]
    assert not any(
        "novel finding" in value.lower() or "successful deception detector" in value.lower()
        for value in text
    )
    assert (
        len(
            re.findall(
                rb"/Type\s*/Page\b", (output / "Progress-2-contextual-probe.pdf").read_bytes()
            )
        )
        == 4
    )
    for name, row in result["outputs"].items():
        assert row["sha256"] == builder.sha((output / name).read_bytes())
    assert result["report_sha256"] == builder.sha((run / "report.json").read_bytes())


def test_source_mutation_during_render_never_seals_presentation(inputs, monkeypatch):
    presentation_dependencies()
    run, figure, output, _, _, _ = inputs
    original = builder.write_deck

    def mutated(*args):
        original(*args)
        (run / "report.json").write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(builder, "write_deck", mutated)
    with pytest.raises(ValueError, match="changed"):
        builder.build(run, figure, output)
    assert not (output / "manifest.json").exists()
