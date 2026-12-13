"""Match the previous meeting's design without rewriting slide text or notes."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.util import Inches, Pt
from pypdf import PdfReader
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "presentations/progress2-brief-aligned-2026-12-11"
OUTPUT = ROOT / "presentations/progress2-brief-aligned-original-style-2026-12-11"
REFERENCE = (
    Path.home() / "Downloads/AdityaRanjan_23149795_HanqiYan_2_ProgressSlides_2025-26.pdf.pdf"
)
BG, INK, TEAL, NAVY = "#F6F8FB", "#1A2B40", "#007D7A", "#10253D"
MUTED, PALE, WHITE, RULE = "#586B80", "#EAF1F8", "#FFFFFF", "#D7E0E9"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalise(text):
    return " ".join(text.split())


def text_blocks(slide):
    return [shape.text for shape in slide.shapes if shape.has_text_frame and shape.text]


def renderer():
    path = ROOT / "scripts/update_progress2.py"
    spec = importlib.util.spec_from_file_location("original_style_renderer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def layout(style, source):
    models = []
    counts = (9, 21, 12, 12)
    for index, original in enumerate(source.slides):
        texts = text_blocks(original)
        if len(texts) != counts[index]:
            raise ValueError("Source content structure changed; review the layout")
        model = style.Slide(BG)
        model.notes = original.notes_slide.notes_text_frame.text
        model.rounded = set()
        used = set()

        def put(number, x, y, width, size, color=INK, bold=False):
            if number in used:
                raise ValueError(f"Repeated source block: {number}")
            model.text(normalise(texts[number]), x, y, width, size, color, bold)
            used.add(number)

        def card(x, y, width, height, color):
            model.rect(x, y, width, height, color)
            model.rounded.add((x, y, width, height))

        model.rect(0, 0, style.WIDTH, 0.065, TEAL)
        put(0, 0.67, 0.4, 5.5, 10, TEAL, True)
        if index == 0:
            model.rect(6.25, 0.065, style.WIDTH - 6.25, 7.435, NAVY)
            card(0.6, 1.16, 2.55, 0.42, "#DDF4F0")
            put(1, 0.85, 1.28, 2.1, 11, TEAL, True)
            put(2, 0.67, 1.92, 5.0, 33, INK, True)
            put(6, 0.67, 3.72, 4.95, 21)
            model.line(0.67, 6.12, 5.65, 6.12, RULE)
            put(7, 0.67, 6.38, 5.0, 13, INK, True)
            model.rect(6.8, 1.92, 0.055, 1.52, "#FFB13B")
            put(5, 7.12, 1.92, 5.55, 29, WHITE, True)
            card(6.8, 4.35, 5.85, 1.88, "#1B3D55")
            put(8, 7.08, 4.64, 5.28, 20, "#B6ECE8")
            put(3, 0.67, 7.12, 5.2, 8.3, MUTED)
            put(4, 12.35, 7.12, 0.6, 9, "#B6ECE8", True)
        else:
            put(1, 0.67, 0.86, 12.0, 11, TEAL, True)
            put(2, 0.67, 1.3, 12.0, 28, INK, True)
            model.line(0.67, 6.96, 12.68, 6.96, RULE)
            put(3, 0.67, 7.12, 11.3, 8.5, MUTED)
            put(4, 12.25, 7.12, 0.6, 9, TEAL, True)
            if index == 1:
                put(5, 0.67, 2.04, 12, 18, MUTED)
                model.line(0.67, 2.82, 12.68, 2.82, RULE)
                model.rect(0.55, 3.15, 7.55, 0.78, TEAL)
                for number, x, width in ((6, 0.72, 3.35), (7, 4.15, 1.8), (8, 6.15, 1.8)):
                    put(number, x, 3.3, width, 15, WHITE, True)
                for row, first in enumerate((9, 12, 15)):
                    y = 3.93 + row * 0.65
                    model.rect(0.55, y, 7.55, 0.65, "#DDF4F0" if row == 1 else WHITE)
                    put(first, 0.72, y + 0.2, 3.32, 17, INK, row == 1)
                    put(first + 1, 4.45, y + 0.18, 1.4, 20, INK, True)
                    put(first + 2, 6.45, y + 0.18, 1.4, 20, INK, True)
                put(18, 0.67, 6.14, 7.35, 12, MUTED)
                card(8.4, 3.15, 4.28, 2.15, NAVY)
                put(19, 8.75, 3.53, 3.58, 21, WHITE, True)
                put(20, 8.65, 5.71, 3.8, 14, MUTED)
            elif index == 2:
                model.line(0.67, 1.99, 12.68, 1.99, RULE)
                for row, first in enumerate((5, 7, 9)):
                    y = 2.28 + row * 1.34
                    card(0.55, y, 12.15, 1.13, WHITE if row % 2 == 0 else PALE)
                    put(first, 0.85, y + 0.24, 3.45, 19, INK, True)
                    model.line(4.55, y + 0.18, 4.55, y + 0.95, TEAL)
                    put(first + 1, 4.88, y + 0.21, 7.45, 18, MUTED)
                card(0.55, 6.43, 12.15, 0.43, NAVY)
                put(11, 0.78, 6.54, 11.7, 14, WHITE)
            else:
                model.line(0.67, 1.99, 12.68, 1.99, RULE)
                for row, first in enumerate((5, 7, 9)):
                    y = 2.25 + row * 1.19
                    card(0.55, y, 12.15, 1.02, WHITE if row % 2 == 0 else PALE)
                    put(first, 0.85, y + 0.19, 3.7, 19, INK, True)
                    model.line(4.72, y + 0.16, 4.72, y + 0.86, TEAL)
                    put(first + 1, 5.02, y + 0.18, 7.25, 18, MUTED)
                card(0.55, 6.0, 12.15, 0.79, NAVY)
                put(11, 0.83, 6.16, 11.62, 15, WHITE)
        if used != set(range(len(texts))):
            raise ValueError(f"Unused content on slide {index + 1}")
        boxes = [obj for obj in model.objects if obj[0] == "text"]
        for first_index, first in enumerate(boxes):
            for second in boxes[first_index + 1 :]:
                x_overlap = min(first[2] + first[4], second[2] + second[4]) - max(
                    first[2], second[2]
                )
                y_overlap = min(first[3] + first[5], second[3] + second[5]) - max(
                    first[3], second[3]
                )
                if x_overlap > 0.005 and y_overlap > 0.005:
                    raise ValueError(f"Overlapping text on slide {index + 1}")
        models.append(model)
    return models


def write_deck(style, models, pptx_path, pdf_path):
    deck = Presentation(SOURCE / "Progress-brief-aligned.pptx")
    fonts = style._register_fonts()
    pdf = canvas.Canvas(str(pdf_path), pagesize=(style.WIDTH * 72, style.HEIGHT * 72))
    pdf.setTitle(deck.core_properties.title)
    pdf.setAuthor(deck.core_properties.author)
    for slide, model in zip(deck.slides, models, strict=True):
        for shape in list(slide.shapes):
            slide.shapes._spTree.remove(shape._element)
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor.from_string(model.background[1:])
        pdf.setFillColor(HexColor(model.background))
        pdf.rect(0, 0, style.WIDTH * 72, style.HEIGHT * 72, fill=1, stroke=0)
        for obj in model.objects:
            if obj[0] == "rect":
                _, x, y, w, h, color = obj
                rounded = (x, y, w, h) in model.rounded
                kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
                shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
                shape.fill.solid()
                shape.fill.fore_color.rgb = RGBColor.from_string(color[1:])
                shape.line.fill.background()
                pdf.setFillColor(HexColor(color))
                bounds = (x * 72, (style.HEIGHT - y - h) * 72, w * 72, h * 72)
                if rounded:
                    shape.adjustments[0] = 0.11
                    pdf.roundRect(*bounds, min(w, h) * 72 * 0.11, fill=1, stroke=0)
                else:
                    pdf.rect(*bounds, fill=1, stroke=0)
            elif obj[0] == "line":
                _, x1, y1, x2, y2, color = obj
                shape = slide.shapes.add_connector(
                    MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
                )
                shape.line.color.rgb = RGBColor.from_string(color[1:])
                shape.line.width = Pt(0.8)
                pdf.setStrokeColor(HexColor(color))
                pdf.setLineWidth(0.8)
                pdf.line(x1 * 72, (style.HEIGHT - y1) * 72, x2 * 72, (style.HEIGHT - y2) * 72)
            else:
                _, lines, x, y, w, h, size, color, bold, leading = obj
                frame = slide.shapes.add_textbox(
                    Inches(x), Inches(y), Inches(w + 0.015), Inches(h)
                ).text_frame
                frame.clear()
                frame.word_wrap = False
                frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
                for line_index, line in enumerate(lines):
                    paragraph = frame.paragraphs[0] if line_index == 0 else frame.add_paragraph()
                    paragraph.text = line
                    paragraph.font.name = "Arial"
                    paragraph.font.size = Pt(size)
                    paragraph.font.bold = bold
                    paragraph.font.color.rgb = RGBColor.from_string(color[1:])
                    paragraph.space_before = paragraph.space_after = Pt(0)
                    paragraph.line_spacing = Pt(size * leading)
                    pdf.setFont(fonts[int(bold)], size)
                    pdf.setFillColor(HexColor(color))
                    pdf.drawString(
                        x * 72,
                        (style.HEIGHT - y) * 72 - size * 0.86 - line_index * size * leading,
                        line,
                    )
        slide.notes_slide.notes_text_frame.text = model.notes
        pdf.showPage()
    pdf.save()
    deck.save(pptx_path)


def build(output, reference):
    if output.exists():
        raise FileExistsError("Use a fresh output directory; earlier decks are preserved")
    inputs = [
        SOURCE / "Progress-brief-aligned.pptx",
        SOURCE / "Progress-brief-aligned.pdf",
        SOURCE / "speaker-script.md",
        ROOT / "scripts/update_progress2.py",
        Path(__file__),
        reference,
    ]
    hashes = {str(path): digest(path) for path in inputs}
    source = Presentation(inputs[0])
    if len(source.slides) != 4:
        raise ValueError("Expected four slides")
    style = renderer()
    models = layout(style, source)
    output.mkdir(parents=True, exist_ok=False)
    pptx_path, pdf_path = (
        output / "Progress-original-style.pptx",
        output / "Progress-original-style.pdf",
    )
    write_deck(style, models, pptx_path, pdf_path)
    result, pdf = Presentation(pptx_path), PdfReader(pdf_path)
    if len(result.slides) != len(pdf.pages) or len(pdf.pages) != 4:
        raise ValueError("Expected four editable slides and four PDF pages")
    for index, (before, after, page) in enumerate(
        zip(source.slides, result.slides, pdf.pages, strict=True), 1
    ):
        original_text = [normalise(value) for value in text_blocks(before)]
        if Counter(original_text) != Counter(normalise(value) for value in text_blocks(after)):
            raise ValueError(f"Slide text changed on slide {index}")
        if before.notes_slide.notes_text_frame.text != after.notes_slide.notes_text_frame.text:
            raise ValueError(f"Speaker notes changed on slide {index}")
        if Counter(" ".join(original_text).split()) != Counter(page.extract_text().split()):
            raise ValueError(f"PDF text changed on page {index}")
    (output / "speaker-script.md").write_bytes(inputs[2].read_bytes())
    if hashes != {str(path): digest(path) for path in inputs}:
        raise ValueError("Source files changed while exporting")
    manifest = {
        "schema": "presentation_style_only_v1",
        "slides": 4,
        "pdf_pages": 4,
        "text_blocks_unchanged": True,
        "speaker_notes_unchanged": True,
        "speaking_script_byte_identical": True,
        "model_calls": 0,
        "source_files": {
            path.relative_to(ROOT).as_posix(): hashes[str(path)] for path in inputs[:-1]
        },
        "style_reference": {"name": reference.name, "sha256": hashes[str(reference)]},
        "outputs": {path.name: digest(path) for path in output.iterdir()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    report = build(args.output, args.reference)
    print(
        json.dumps(
            {
                "status": "written",
                "slides": report["slides"],
                "text_unchanged": True,
                "notes_unchanged": True,
            }
        )
    )
