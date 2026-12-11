"""Restore the Variant 2 title and add a clearly labelled planned-core diagram."""

from __future__ import annotations

import importlib.util
import io
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from pptx import Presentation
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "presentations/progress2-brief-aligned-original-style-2026-12-11"
OUTPUT = ROOT / "presentations/progress2-original-title-2026-12-11"
TITLE = "Evaluating Latent Probes Under Perturbations and Distribution Shifts"
DIAGRAM = (
    "PLANNED CORE EVALUATION",
    "SOURCE FACTS",
    "Known record and task",
    "REPORTING GOAL",
    "Neutral or pressure to mislead",
    "MODEL REPORT + ACTIVATIONS",
    "Save report and frozen-probe score",
    "CHECK THE ACTUAL REPORT",
    "Check agreement with supplied facts",
    "TEST THE PROBE'S WARNINGS",
    "False alarms, detection and transfer",
)


def load_restyler():
    path = ROOT / "scripts/restyle_brief_progress.py"
    spec = importlib.util.spec_from_file_location("previous_meeting_style", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cover(style, theme, source):
    texts = theme.text_blocks(source.slides[0])
    slide = style.Slide(theme.BG)
    slide.notes = source.slides[0].notes_slide.notes_text_frame.text
    slide.rounded = set()

    def text(value, x, y, width, size, color=theme.INK, bold=False):
        slide.text(theme.normalise(value), x, y, width, size, color, bold)

    def card(x, y, width, height, color):
        slide.rect(x, y, width, height, color)
        slide.rounded.add((x, y, width, height))

    def arrow(x, top, bottom):
        slide.line(x, top, x, bottom, "#A9E2DE")
        slide.line(x - 0.065, bottom - 0.08, x, bottom, "#A9E2DE")
        slide.line(x + 0.065, bottom - 0.08, x, bottom, "#A9E2DE")

    slide.rect(0, 0, style.WIDTH, 0.065, theme.TEAL)
    slide.rect(6.25, 0.065, style.WIDTH - 6.25, 7.435, theme.NAVY)
    text(texts[0], 0.67, 0.4, 5.5, 10, theme.TEAL, True)
    card(0.6, 1.16, 2.55, 0.42, "#DDF4F0")
    text(texts[1], 0.85, 1.28, 2.1, 11, theme.TEAL, True)
    text(TITLE, 0.67, 1.92, 5.0, 25, theme.INK, True)
    text(texts[5], 0.67, 3.72, 5.0, 20, theme.INK, True)
    text(texts[6], 0.67, 4.95, 5.0, 17.5)
    slide.line(0.67, 6.12, 5.65, 6.12, theme.RULE)
    text(texts[7], 0.67, 6.38, 5.0, 13, theme.INK, True)
    text(texts[3], 0.67, 7.12, 5.2, 8.3, theme.MUTED)
    text(texts[4], 12.35, 7.12, 0.6, 9, "#B6ECE8", True)
    text(texts[8], 6.8, 6.45, 5.85, 11, "#B6ECE8")

    text(DIAGRAM[0], 6.8, 0.48, 5.85, 11, "#B6ECE8", True)
    for x, width, first in ((6.8, 2.75, 1), (9.83, 2.8, 3)):
        card(x, 1.05, width, 0.95, "#1B3D55")
        text(DIAGRAM[first], x + 0.2, 1.25, width - 0.4, 12.2, "#B6ECE8", True)
        text(DIAGRAM[first + 1], x + 0.2, 1.61, width - 0.4, 10.5, theme.WHITE)
        arrow(x + width / 2, 2.02, 2.29)
    for y, height, first, color in (
        (2.4, 1.0, 5, "#1B6878"),
        (3.82, 0.9, 7, "#1B3D55"),
        (5.13, 0.9, 9, "#1B3D55"),
    ):
        card(7.28, y, 5.0, height, color)
        text(DIAGRAM[first], 7.55, y + 0.2, 4.48, 15, theme.WHITE, True)
        text(DIAGRAM[first + 1], 7.55, y + 0.59, 4.48, 11.5, theme.WHITE)
        if first != 9:
            arrow(9.78, y + height + 0.03, y + height + 0.32)
    for first, second in combinations((obj for obj in slide.objects if obj[0] == "text"), 2):
        horizontal = min(first[2] + first[4], second[2] + second[4]) - max(first[2], second[2])
        vertical = min(first[3] + first[5], second[3] + second[5]) - max(first[3], second[3])
        if horizontal > 0.005 and vertical > 0.005:
            raise ValueError("Cover text overlaps")
    return slide


def build():
    if OUTPUT.exists():
        raise FileExistsError("The previous decks and any existing output are preserved")
    theme = load_restyler()
    inputs = [
        theme.SOURCE / "Progress-brief-aligned.pptx",
        PREVIOUS / "Progress-original-style.pptx",
        PREVIOUS / "Progress-original-style.pdf",
        PREVIOUS / "speaker-script.md",
        ROOT / "scripts/restyle_brief_progress.py",
        ROOT / "scripts/update_progress2.py",
        Path(__file__),
    ]
    hashes = {path: theme.digest(path) for path in inputs}
    original, previous = Presentation(inputs[0]), Presentation(inputs[1])
    style = theme.renderer()
    models = theme.layout(style, original)
    models[0] = cover(style, theme, original)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    pptx_path, pdf_path = OUTPUT / "Progress-Variant-2.pptx", OUTPUT / "Progress-Variant-2.pdf"
    theme.write_deck(style, models, pptx_path, pdf_path)
    result = Presentation(pptx_path)
    result.core_properties.title = TITLE
    result.save(pptx_path)
    writer = PdfWriter(clone_from=io.BytesIO(pdf_path.read_bytes()))
    writer.add_metadata({"/Title": TITLE})
    buffer = io.BytesIO()
    writer.write(buffer)
    pdf_path.write_bytes(buffer.getvalue())
    pdf = PdfReader(pdf_path)
    assert len(result.slides) == len(pdf.pages) == 4
    for index, (before, after, page) in enumerate(
        zip(previous.slides, result.slides, pdf.pages, strict=True)
    ):
        expected = Counter(theme.normalise(value) for value in theme.text_blocks(before))
        if index == 0:
            old_title = theme.normalise(theme.text_blocks(original.slides[0])[2])
            expected.subtract({old_title: 1})
            expected.update([TITLE, *DIAGRAM])
            expected = +expected
        assert expected == Counter(theme.normalise(value) for value in theme.text_blocks(after))
        assert before.notes_slide.notes_text_frame.text == after.notes_slide.notes_text_frame.text
        assert Counter(" ".join(expected.elements()).split()) == Counter(
            page.extract_text().split()
        )
    (OUTPUT / "speaker-script.md").write_bytes(inputs[3].read_bytes())
    assert hashes == {path: theme.digest(path) for path in inputs}
    manifest = {
        "schema": "original_title_and_planned_core_diagram_v1",
        "title": TITLE,
        "slides": 4,
        "pdf_pages": 4,
        "changes": "Cover title, cover arrangement and explicitly planned core diagram only",
        "other_slide_text_unchanged": True,
        "all_speaker_notes_unchanged": True,
        "speaking_script_byte_identical": True,
        "model_calls": 0,
        "inputs": {path.relative_to(ROOT).as_posix(): value for path, value in hashes.items()},
        "outputs": {path.name: theme.digest(path) for path in OUTPUT.iterdir()},
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "slides": 4,
                "title_restored": True,
                "diagram": "planned core",
                "other_text_and_notes_unchanged": True,
            }
        )
    )


if __name__ == "__main__":
    build()
