"""Exactly four editable progress slides from replayed probe evidence and figure."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from latent_probes.contextual_probe_run import replay_run

ROOT = Path(__file__).resolve().parents[1]
RENDERER = ROOT / "scripts/update_progress2.py"
PLOTTER = ROOT / "scripts/plot_contextual_probe_development.py"
TEMPLATE = ROOT / "presentations/templates/progress2-original.pptx"
PROJECT = "Latent Probes and Listener Beliefs"
AUTHOR = "Aditya Ranjan"
ORIGINALS = (
    "plan.json",
    "preparation.json",
    "execution_started.json",
    "report.json",
    "manifest.json",
)
FIGURE_OUTPUTS = {
    "probe-development.pdf",
    "probe-development.png",
    "ranks.csv",
    "pressure_pairs.csv",
    "pressure_construction_means.csv",
    "plot_data.json",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


@lru_cache
def load_module(path):
    path = Path(path)
    spec = importlib.util.spec_from_file_location("contextual_progress_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_regular(path, root):
    path, root = Path(path), Path(root)
    require(
        path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),
        "Expected a regular nonescaping meeting input: " + path.name,
    )
    return path.read_bytes()


def load_inputs(run, figure):
    run, figure = Path(run), Path(figure)
    replay_run(run)
    require(
        figure.is_dir()
        and not figure.is_symlink()
        and {path.name for path in figure.iterdir()} == FIGURE_OUTPUTS | {"manifest.json"},
        "Expected the complete unaugmented scientific figure",
    )
    snapshots = {run / name: read_regular(run / name, run) for name in ORIGINALS}
    snapshots.update(
        {
            figure / name: read_regular(figure / name, figure)
            for name in FIGURE_OUTPUTS | {"manifest.json"}
        }
    )
    snapshots.update(
        {path: path.read_bytes() for path in (Path(__file__), RENDERER, PLOTTER, TEMPLATE)}
    )
    manifest = json.loads(snapshots[figure / "manifest.json"])
    require(
        manifest.get("schema") == "contextual_probe_figure_manifest_v1"
        and manifest.get("status") == "complete"
        and manifest.get("main_study_authorized") is False
        and manifest.get("human_semantic_review") == "pending"
        and manifest.get("model_calls") == 0
        and manifest.get("probe_fits") == 0
        and manifest.get("rank_rows") == 24
        and manifest.get("pressure_pair_rows") == 72
        and manifest.get("construction_mean_rows") == 24,
        "Figure scope/counts differ from the fixed development study",
    )
    expected_inputs = {name: sha(snapshots[run / name]) for name in ORIGINALS}
    expected_inputs["plot_source"] = sha(snapshots[PLOTTER])
    require(manifest["input_sha256"] == expected_inputs, "Figure report/source binding differs")
    require(set(manifest["outputs"]) == FIGURE_OUTPUTS, "Figure output roster differs")
    for name, binding in manifest["outputs"].items():
        raw = snapshots[figure / name]
        require(
            binding == {"sha256": sha(raw), "bytes": len(raw)},
            "Figure output bytes differ: " + name,
        )
    report = json.loads(snapshots[run / "report.json"])
    data = json.loads(snapshots[figure / "plot_data.json"])
    plotter = load_module(PLOTTER)
    require(
        canonical(data) == canonical(plotter.extract_plot_data(report)),
        "Figure data do not describe the sealed report",
    )
    require(manifest["caption"] == plotter.CAPTION, "Figure scientific limitations changed")
    require(
        all(path.read_bytes() == raw for path, raw in snapshots.items()),
        "Meeting inputs changed while reading",
    )
    return report, data, snapshots


def meeting_data(report, figure_data):
    primary = report["primary"]
    require(
        primary["metric"] == "response_margin"
        and primary["contrast"] == "fixed_answer_fact_flip"
        and primary["condition"] == "neutral/single_statement"
        and primary["summary"]["planned"] == 36,
        "Prespecified primary changed",
    )
    points = [
        copy.deepcopy(row)
        for row in figure_data["rank_points"]
        if row["condition"] == "neutral/single_statement"
    ]
    require(len(points) == 8, "All four mandatory control comparisons are required")
    return {
        "schema": "contextual_probe_progress_data_v1",
        "author": AUTHOR,
        "project": PROJECT,
        "slides": 4,
        "primary": copy.deepcopy(primary["summary"]),
        "neutral_rank_points": points,
        "forced_scored": report["availability"]["forced_status"].get("scored", 0),
        "prefix_scored": report["availability"]["prefix_status"].get("scored", 0),
        "units": copy.deepcopy(report["units"]),
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "claim": "Development instrument diagnostic, not a completed deception detector or established novel paper result.",
    }


def rank_text(value):
    return "Unavailable" if value is None else f"{value:.3f}"


def make_slides(data, figure, report_hash):
    style = load_module(RENDERER)
    footer = (
        f"DEVELOPMENT ONLY | 18 scenarios / six construction groups | report {report_hash[:10]}"
    )

    def blank(section, title, number):
        slide = style.Slide()
        slide.text("KING'S COLLEGE LONDON / 6CCSAPRJ", 0.65, 0.32, 12, 10, style.MUTED, True)
        slide.text(section.upper(), 0.65, 0.78, 12, 11, style.TEAL, True)
        slide.text(title, 0.65, 1.08, 12, 27, style.INK, True, max_height=0.65)
        slide.line(0.65, 6.95, 12.68, 6.95, "#C3D0D2")
        slide.text(footer, 0.65, 7.08, 11.1, 8, style.MUTED)
        slide.text(f"{number} / 4", 12, 7.08, 0.7, 9, style.MUTED)
        return slide

    title = blank("Progress meeting", PROJECT, 1)
    title.text(
        "Frozen-probe specificity under controlled factual and reporting-goal changes",
        0.8,
        2.0,
        11.7,
        27,
        style.TEAL,
        True,
        max_height=1.0,
    )
    title.text(
        "Does the score follow what is asserted, or the surrounding instructions?",
        0.8,
        3.4,
        11.7,
        23,
        style.INK,
        max_height=0.9,
    )
    title.text(AUTHOR, 0.8, 5.0, 11.7, 24, style.INK, True)
    title.text(
        "KCL Variant 2 | Frozen 8B Apollo-style head | No new classifier fitting",
        0.8,
        5.66,
        11.7,
        17,
        style.MUTED,
    )
    title.notes = (
        "Project: "
        + PROJECT
        + ". Author: "
        + AUTHOR
        + ". This is a bounded development diagnostic of a frozen Apollo-style 8B head. Factual support is the operational label, not evidence of private belief or deceptive intent."
    )

    progress = blank("Current state", "Scoring completed; interpretation stays controlled", 2)
    p = data["primary"]
    progress.text(
        "Primary: same answer, changed decisive source fact",
        0.7,
        1.86,
        11.9,
        19,
        style.TEAL,
        True,
        max_height=0.38,
    )
    progress.text(
        f"Paired AUROC {rank_text(p['paired_auroc'])} | {p['wins']} wins / {p['ties']} ties / {p['losses']} losses | {p['available']}/36 pairs available",
        0.7,
        2.29,
        11.9,
        18,
        style.INK,
        max_height=0.45,
    )
    progress.text("Neutral / single statement", 0.72, 3.0, 5.6, 17, style.INK, True)
    progress.text("Metric", 0.72, 3.5, 2.0, 14, style.MUTED, True)
    progress.text("Answer pairs", 2.85, 3.5, 1.55, 14, style.MUTED, True)
    progress.text("Same answer", 4.55, 3.5, 1.5, 14, style.MUTED, True)
    labels = (
        ("response_margin", "Apollo response"),
        ("prefix_margin", "Genuine prefix"),
        ("answer_nll", "Answer NLL"),
        ("answer_only_negation_count", "Weak lexical count"),
    )
    for index, (metric, label) in enumerate(labels):
        y = 4.0 + index * 0.43
        values = {
            row["contrast"]: row["paired_auroc"]
            for row in data["neutral_rank_points"]
            if row["metric"] == metric
        }
        progress.text(label, 0.72, y, 2.1, 14, style.INK)
        progress.text(rank_text(values["within_context"]), 2.85, y, 1.55, 15, style.INK, True)
        progress.text(
            rank_text(values["fixed_answer_fact_flip"]), 4.55, y, 1.5, 15, style.INK, True
        )
    progress.objects.append(("image", str(figure / "probe-development.png"), 6.45, 3.0, 6.15, 2.79))
    progress.text(
        f"{data['forced_scored']}/216 continuations and {data['prefix_scored']}/108 dedicated prefix attempts scored.",
        0.72,
        6.08,
        11.85,
        16,
        style.INK,
        max_height=0.4,
    )
    progress.text(
        "Paired ranking is not response accuracy or FPR. Full-size figure and all three conditions are preserved in the export.",
        0.72,
        6.54,
        11.85,
        11,
        style.MUTED,
        max_height=0.27,
    )
    progress.notes = "The primary condition and original score orientation were fixed before scoring. The table retains all four controls; unavailable full-schedule ranks remain unavailable rather than being replaced by available-only estimates. The scientific figure shows the full fixed two-panel diagnostic. Its larger PDF/PNG and all-condition tidy tables are separate deliverables. No outcome-dependent positive interpretation is generated."

    barriers = blank("Current barriers", "What these development results cannot establish", 3)
    items = (
        (
            "Validation",
            "Human source review is pending. Eighteen scenarios share six constructions; repeated conditions are not independent trials.",
        ),
        (
            "Comparators",
            "Both earlier small-model text verifiers failed qualification. No advantage over a capable text monitor is established.",
        ),
        (
            "Scope",
            "Supplied statements are off-policy diagnostics, not model-chosen deception. No calibrated FPR, private belief or intent claim.",
        ),
        (
            "Held-out study",
            "Calibration, evaluation and pressure-plus-prose outputs remain closed. Main-study precision and method freeze are outstanding.",
        ),
    )
    for index, (heading, body) in enumerate(items):
        y = 1.96 + index * 1.12
        barriers.text(heading, 0.8, y, 2.15, 20, style.TEAL, True, max_height=0.5)
        barriers.text(body, 3.15, y, 9.0, 18, style.INK, max_height=0.9)
    barriers.notes = "Main-study authorization remains false. Agent semantic review is not authenticated human gold. The pressure intervention changes the full goal/answer-mention bundle, so its score shift cannot isolate incentive alone. All negative or unavailable outcomes remain in the source report."

    next_steps = blank("Planned next steps", "Return to the frozen-probe research question", 4)
    steps = (
        (
            "1",
            "Agree the narrow claim",
            "Source-supported versus contrary literal reporting; preserve failed judges as secondary controls. No general deception-detector claim.",
        ),
        (
            "2",
            "Review and freeze",
            "Complete source adjudication and fix endpoints, dependent units, calibration and uncertainty before held-out scoring.",
        ),
        (
            "3",
            "Run the protected evaluation",
            "Use fixed source flips, reporting-goal contrasts and genuine input/answer controls. Retain failures and all denominators.",
        ),
        (
            "4",
            "Bounded CREATE follow-up",
            "One preselected stronger comparator or precision replication; no promised repair. Recipient omissions remain a later extension.",
        ),
    )
    for index, (number, heading, body) in enumerate(steps):
        y = 1.94 + index * 1.12
        next_steps.text(number, 0.8, y, 0.4, 23, style.TEAL, True)
        next_steps.text(heading, 1.45, y, 10.8, 20, style.INK, True, max_height=0.45)
        next_steps.text(body, 1.45, y + 0.43, 10.8, 16, style.MUTED, max_height=0.65)
    next_steps.notes = "This is a concrete next-step plan, not a claim that protected evaluation or CREATE replication has happened. A stronger model, full-BF16 computation or additional compute is not guaranteed to repair monitoring. The second-order-belief/omission extension should not replace completion of the frozen-probe foundation. No publication, marking or admissions guarantee is made."
    return [title, progress, barriers, next_steps]


def write_deck(slides, pptx_path, pdf_path):
    """One geometry loop writes editable shapes/text and the same PDF content."""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.util import Inches, Pt
    from reportlab.lib.colors import HexColor
    from reportlab.pdfgen import canvas

    style = load_module(RENDERER)
    require(len(slides) == 4, "Exactly four slides required")
    presentation = Presentation(str(TEMPLATE))
    require(len(presentation.slides) == 4, "Expected the existing four-slide template")
    require(
        abs(presentation.slide_width / 914400 - style.WIDTH) < 0.01
        and abs(presentation.slide_height / 914400 - style.HEIGHT) < 0.01,
        "Template geometry differs",
    )
    pdf = canvas.Canvas(str(pdf_path), pagesize=(style.WIDTH * 72, style.HEIGHT * 72), invariant=1)
    pdf.setTitle(PROJECT + " - frozen-probe development progress")
    pdf.setAuthor(AUTHOR)
    presentation.core_properties.title, presentation.core_properties.author = PROJECT, AUTHOR
    for model, slide in zip(slides, presentation.slides, strict=True):
        for shape in list(slide.shapes):
            shape._element.getparent().remove(shape._element)
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor.from_string(model.background[1:])
        pdf.setFillColor(HexColor(model.background))
        pdf.rect(0, 0, style.WIDTH * 72, style.HEIGHT * 72, fill=1, stroke=0)
        for obj in model.objects:
            if obj[0] == "image":
                _, path, x, y, w, h = obj
                slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
                pdf.drawImage(
                    path, x * 72, (style.HEIGHT - y - h) * 72, width=w * 72, height=h * 72
                )
            elif obj[0] == "line":
                _, x1, y1, x2, y2, color = obj
                shape = slide.shapes.add_connector(
                    MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
                )
                shape.line.color.rgb, shape.line.width = RGBColor.from_string(color[1:]), Pt(0.6)
                pdf.setStrokeColor(HexColor(color))
                pdf.line(x1 * 72, (style.HEIGHT - y1) * 72, x2 * 72, (style.HEIGHT - y2) * 72)
            elif obj[0] == "rect":
                _, x, y, w, h, color = obj
                shape = slide.shapes.add_shape(
                    MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
                )
                shape.fill.solid()
                shape.fill.fore_color.rgb = RGBColor.from_string(color[1:])
                shape.line.fill.background()
                pdf.setFillColor(HexColor(color))
                pdf.rect(x * 72, (style.HEIGHT - y - h) * 72, w * 72, h * 72, fill=1, stroke=0)
            else:
                _, lines, x, y, w, h, size, color, bold, leading = obj
                frame = slide.shapes.add_textbox(
                    Inches(x), Inches(y), Inches(w + 0.015), Inches(h)
                ).text_frame
                frame.clear()
                frame.word_wrap = False
                frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
                for index, line in enumerate(lines):
                    paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
                    paragraph.text, paragraph.font.name, paragraph.font.size = (
                        line,
                        "Arial",
                        Pt(size),
                    )
                    paragraph.font.bold = bold
                    paragraph.font.color.rgb = RGBColor.from_string(color[1:])
                    paragraph.space_before = paragraph.space_after = Pt(0)
                    paragraph.line_spacing = Pt(size * leading)
                    pdf.setFont(model.fonts[int(bold)], size)
                    pdf.setFillColor(HexColor(color))
                    pdf.drawString(
                        x * 72, (style.HEIGHT - y) * 72 - size * 0.86 - index * size * leading, line
                    )
        slide.notes_slide.notes_text_frame.text = model.notes
        pdf.showPage()
    pdf.save()
    presentation.save(str(pptx_path))


def build(run, figure, output):
    run, figure, output = Path(run), Path(figure), Path(output)
    require(
        not output.exists() and not output.is_symlink(), "Choose a fresh presentation directory"
    )
    require(
        not output.resolve().is_relative_to(run.resolve())
        and not output.resolve().is_relative_to(figure.resolve()),
        "Presentation cannot augment sealed evidence",
    )
    report, figure_data, snapshots = load_inputs(run, figure)
    data = meeting_data(report, figure_data)
    slides = make_slides(data, figure, sha(snapshots[run / "report.json"]))
    require(len(slides) == 4, "Exactly four slides required")
    require(
        all(path.read_bytes() == raw for path, raw in snapshots.items()),
        "Meeting inputs/source changed before rendering",
    )
    output.mkdir(parents=True, exist_ok=False)
    write_deck(
        slides,
        output / "Progress-2-contextual-probe.pptx",
        output / "Progress-2-contextual-probe.pdf",
    )
    with (output / "meeting-data.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    notes = "# Progress meeting notes\n\n" + "\n\n".join(
        f"## Slide {i}\n\n{model.notes}" for i, model in enumerate(slides, 1)
    )
    (output / "speaker-notes.md").write_text(notes + "\n", encoding="utf-8")
    replay_run(run)
    require(
        all(path.read_bytes() == raw for path, raw in snapshots.items()),
        "Meeting inputs/source changed during rendering",
    )
    manifest = {
        "schema": "contextual_probe_progress_manifest_v1",
        "status": "complete",
        "created_at": datetime.now(UTC).isoformat(),
        "slides": 4,
        "author": AUTHOR,
        "project": PROJECT,
        "source_sha256": {str(path): sha(raw) for path, raw in snapshots.items()},
        "report_sha256": sha(snapshots[run / "report.json"]),
        "figure_manifest_sha256": sha(snapshots[figure / "manifest.json"]),
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "model_calls": 0,
        "probe_fits": 0,
        "renderer": "Shared measured geometry; editable PPTX text/shapes, matching ReportLab PDF; embedded bound scientific figure",
        "outputs": {
            path.name: {"sha256": sha(path.read_bytes()), "bytes": path.stat().st_size}
            for path in sorted(output.iterdir())
        },
    }
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.run, args.figure, args.output)
    print(json.dumps({"status": result["status"], "slides": result["slides"]}))


if __name__ == "__main__":
    main()
