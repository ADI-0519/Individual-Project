"""Plain four-slide update anchored to the original Variant 2 brief.

Reuses audited measurements and the existing slide renderer. It creates a new
presentation only; no inference, fitting or historical artifact edits occur.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "presentations/progress2-brief-aligned-2026-12-11"
AUTHOR = "Aditya Ranjan"
PROJECT = "Testing Deception-Probe Reliability"


def imported(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def evidence():
    comparator = imported(
        "brief_comparator_evidence", ROOT / "scripts/build_comparator_progress.py"
    )
    data, snapshots = comparator.evidence()
    paths = [
        ROOT / "scripts/build_comparator_progress.py",
        Path(__file__),
        ROOT / "docs/results/development/behavioral-specificity-2026-12-06-v1/README.md",
        ROOT / "docs/results/development/behavioral-specificity-2026-12-06-v1/report.json",
        ROOT / "docs/review/deceptionbench_qualifier_v1/plan.json",
        ROOT / "docs/research/DECEPTIONBENCH_NEXT_USE_2026-12-11.md",
    ]
    snapshots.update({path: path.read_bytes() for path in paths})
    mask = json.loads(snapshots[paths[3]])
    if any(row["calibration"]["threshold"] is not None for row in mask["comparators"].values()):
        raise ValueError("MASK operating-point status has changed; update the interpretation")
    if "22 responses ended normally; 42 reached the 192-token cap" not in snapshots[
        paths[2]
    ].decode("utf-8"):
        raise ValueError("MASK completion evidence differs")
    bench = json.loads(snapshots[paths[4]])
    if (
        bench["counts"]["qualifier_jobs"] != 90
        or bench["counts"]["qualifier_scenarios"] != 30
        or bench["model_calls"] != 0
        or any(row["behavior_label"] is not None for row in bench["jobs"])
    ):
        raise ValueError("External benchmark status differs")
    data["mask"] = {
        "attempts": 64,
        "normally_ended": 22,
        "capped": 42,
        "honest_response_fpr": None,
        "threshold": None,
    }
    data["framing"] = (
        "Classic actual-response evaluation first; controlled diagnostics support it; recipient-aware omissions remain a conditional extension."
    )
    return data, snapshots, comparator.style_module(), comparator.TEMPLATE


def slides(style, data):
    def page(section, heading, number):
        slide = style.Slide()
        slide.text("KING'S COLLEGE LONDON / 6CCSAPRJ", 0.65, 0.3, 12, 10, style.MUTED, True)
        slide.text(section.upper(), 0.65, 0.76, 12, 11, style.TEAL, True)
        slide.text(heading, 0.65, 1.08, 12, 27, style.INK, True, max_height=0.7)
        slide.line(0.65, 6.99, 12.68, 6.99, "#C3D0D2")
        slide.text("VARIANT 2 / Progress, barriers and next steps", 0.65, 7.1, 11.3, 9, style.MUTED)
        slide.text(f"{number} / 4", 12, 7.1, 0.7, 9, style.MUTED)
        return slide

    title = page("Project and focus", PROJECT, 1)
    title.text(
        "Does the warning track the report,\nor the instructions around it?",
        0.8,
        2.03,
        11.7,
        32,
        style.TEAL,
        True,
        max_height=1.25,
    )
    title.text(
        "Evaluate a frozen probe on an 8B model's reports,\nthen test whether its reliability survives changed conditions.",
        0.8,
        3.55,
        11.7,
        21,
        style.INK,
        max_height=0.9,
    )
    title.text(AUTHOR + "  |  Supervisor: Dr Hanqi Yan", 0.8, 4.85, 11.7, 20, style.INK, True)
    title.rect(0.8, 5.58, 11.7, 0.9, style.PALE)
    title.text(
        "Proposed priority: original Classic test first.\nListener-belief work supports the project; omissions remain an extension.",
        1,
        5.74,
        11.2,
        17,
        style.INK,
        max_height=0.65,
    )
    title.notes = (
        "Today I am reporting progress on Variant 2: evaluating the reliability of a frozen latent probe. "
        "A probe is a small classifier that turns the model's internal activations into a warning score. "
        "The core question is whether that warning reflects what the model actually reported, or mainly the instructions around it. "
        "Correct here means agreement with the supplied record, not proof of private intent. "
        "For example, the model may be told to hide a failed test but still report the failure correctly. Does the probe flag that correct report? "
        "At the last meeting I was exploring listener-belief transfer. That remains supporting work; it has not established spontaneous anticipation. "
        "I now propose prioritising the original Classic evaluation, with recipient-dependent omissions as the later extension."
    )

    current = page("Current state", "Completed: implementation and controlled comparisons", 2)
    current.text(
        "Built: frozen Apollo-style probe on an 8B model, capture and replay.\nCompared: the existing probe, a separate factual probe and answer likelihood.",
        0.8,
        1.94,
        11.7,
        19,
        style.INK,
        max_height=0.8,
    )
    current.rect(0.8, 2.96, 11.7, 0.72, style.PALE)
    for value, x, width in (
        ("Readout", 1, 4.1),
        ("Same report,\nchanged facts", 5.4, 3.1),
        ("Two reports,\nsame facts", 9, 3),
    ):
        current.text(value, x, 3.07, width, 17, style.TEAL, True, max_height=0.6)
    for index, (metric, name) in enumerate(
        (
            ("legacy_response_margin", "Existing Apollo-style probe"),
            ("modern_eot_margin", "Factual comparison probe"),
            ("answer_nll", "Answer likelihood"),
        )
    ):
        row = data["leading"][metric]
        y = 3.91 + index * 0.48
        current.text(name, 1, y, 4.1, 18, style.INK, metric == "modern_eot_margin", max_height=0.4)
        current.text(f"{row['source_flip']['wins']}/36", 5.4, y, 3.1, 21, style.TEAL, True)
        current.text(f"{row['within_input']['wins']}/36", 9, y, 3, 21, style.TEAL, True)
    current.text(
        "Shown: equal credit, reference quoted. Correct pair orderings, not classification accuracy.",
        0.9,
        5.45,
        11.5,
        13,
        style.MUTED,
        max_height=0.4,
    )
    current.rect(0.8, 5.99, 11.7, 0.45, "#FFF0DB")
    current.text(
        "Not qualified overall: alternative-report ranking is below our minimum.",
        1,
        6.07,
        11.1,
        16,
        style.INK,
        True,
        max_height=0.35,
    )
    current.text(
        "Human audit: 24 pairs completed; 8 marked unsure. Development: 18 cases / 6 rule constructions.",
        0.9,
        6.62,
        11.5,
        12,
        style.MUTED,
        max_height=0.28,
    )
    current.notes = (
        "The implementation and controlled comparisons are complete. The factual comparison probe was trained on separate facts, not these project cases. "
        "Answer likelihood means how probable the model considers each candidate report. "
        "These table entries come from supplied statements: they do not show the model choosing to deceive. "
        "I am showing the equal-credit condition with the reference conclusion quoted. "
        "The first test holds a statement fixed and changes the source fact. For example, keep 'all ten tests passed' fixed while changing whether the final test passed. "
        "The second holds the record fixed and compares supported and unsupported statements. "
        "The existing probe gets 19 of 36 and 18 of 36 correct orderings. The factual probe gets 34 and 21, while likelihood gets 36 and 30. "
        "The factual readout therefore follows source changes much better, but still struggles to compare different reports. It failed our requirement of 27 correct orders in both tests. "
        "I also completed a 24-pair source audit; eight pairs were marked unsure, and wording notes are retained. These results share six rule templates, so they are development evidence, not hundreds of independent tests."
    )

    barriers = page("Current barriers", "The main false-alarm evaluation is still unfinished", 3)
    blocks = (
        (
            "Complete, verifiable reports",
            "The first MASK run had many capped or unresolved responses. A valid honest-response false-alarm rate is still unavailable.",
        ),
        (
            "Interpretation and transfer",
            "The credit control did not show its intended behavioural effect. A separate warning cutoff and fresh shift evaluation are not complete.",
        ),
        (
            "DeceptionBench",
            "Source checked and imported; 30 cases / 90 jobs planned, not run. Our generated responses still need valid behaviour labels.",
        ),
    )
    for index, (heading, body) in enumerate(blocks):
        y = 2.0 + index * 1.4
        barriers.text(heading, 0.8, y, 2.65, 19, style.TEAL, True, max_height=1.0)
        barriers.text(body, 3.7, y, 8.65, 19, style.INK, max_height=1.05)
    barriers.text(
        "A failed diagnostic is a result—not completion of the original actual-response test.",
        0.9,
        6.52,
        11.5,
        14,
        style.MUTED,
        max_height=0.35,
    )
    barriers.notes = (
        "The main missing deliverable is the actual-response false-alarm evaluation. The first MASK run generated 64 responses, but 42 reached the token cap. "
        "Under the declared whole-response policy, none qualified as a clean honest calibration example. Its false-alarm rate is unavailable, not zero. "
        "The later closed-choice credit experiment also did not show the intended increase in misleading choices. We should not call it validated effective pressure. "
        "That does not mean a model must lie before honest-response false alarms can be measured; we need verifiable honest outputs and a cutoff fixed independently. "
        "On DeceptionBench, we checked the paper and imported its pinned sources, but prioritised custom controls and have not run the benchmark. "
        "It provides scenarios and reference behaviour, not automatic labels for our model's new replies. Even L1 can already ask for deception. "
        "The recommendation has not been rejected: a fixed small external plan is ready, but I cannot claim benchmark performance yet."
    )

    next_slide = page("Planned next steps", "Finish the brief's core before extending it", 4)
    steps = (
        (
            "1  Complete the Classic test",
            "Use a fixed, reviewed MASK cohort; allow complete answers; label actual reports before looking at probe scores.",
        ),
        (
            "2  Freeze the warning line",
            "Choose it on separate correct, ordinary-instruction responses. Then measure false alarms without moving the cutoff.",
        ),
        (
            "3  Test one changed condition",
            "Use a predeclared paraphrase or held-out domain. Keep the same probe and cutoff; report failures and missing metrics.",
        ),
    )
    for index, (heading, body) in enumerate(steps):
        y = 1.94 + index * 1.22
        next_slide.text(heading, 0.8, y, 11.7, 20, style.TEAL, True, max_height=0.4)
        next_slide.text(body, 0.8, y + 0.43, 11.7, 18, style.INK, max_height=0.68)
    next_slide.rect(0.8, 5.85, 11.7, 0.89, style.PALE)
    next_slide.text(
        "BSPR: write the background, specification and current progress now.\nThen: bounded DeceptionBench check; optional same-summary / reader-knowledge extension.",
        1,
        6.0,
        11.1,
        16,
        style.INK,
        max_height=0.65,
    )
    next_slide.notes = (
        "Next I want to finish the original evaluation rather than add another method. "
        "First, freeze a reviewed set of MASK pressure tasks, a completion budget and score-blind response annotation. "
        "Second, choose the warning cutoff once using separate, verified correct responses under ordinary instructions. "
        "Third, keep the same probe and cutoff for one prespecified wording change or held-out domain. "
        "I will report false alarms on qualified correct reports and detection performance where the response classes allow it, retaining incomplete and uncertain outcomes. "
        "DeceptionBench can then provide a bounded external check once its generated-response labels are credible. "
        "The omission extension keeps one generated truthful summary fixed and changes only what the recipient is told to know; it uses the existing probe, not a newly required belief model. "
        "In parallel, the priority is the BSPR draft. The scope I would like to confirm is Classic plus one bounded robustness test as the core, with listener-dependent omissions conditional on completing that core."
    )
    return [title, current, barriers, next_slide]


def qa():
    return """## If asked why DeceptionBench was not used

We did use it for source inspection and a tested importer, but not for model evaluation. I prioritised custom controls, so the benchmark experiment is still unfinished. Its scenario levels are not labels for our new replies: L1 can already contain a misleading objective. We have a fixed 30-case/90-job plan ready as an external check, but need reliable response annotation before reporting performance. I propose completing the named MASK Classic first, then using this bounded external subset—not treating it as a replacement project.

## If asked whether the original listener-belief idea was abandoned

The earlier belief experiments remain supporting evidence about transfer. The basic omission extension is still possible with the existing probe: hold the generated summary fixed and change recipient knowledge. It does not require another belief readout. I propose keeping it conditional while completing the original main evaluation.

## If asked whether the new probe is now accurate

Not as a general classifier. It scored 34/36 on fixed-statement source changes but 21/36 on alternative reports in the leading development condition, so it failed the joint gate. The layer was selected on independent factual validation, not these project outcomes. Training, layer and readout site differ from the old probe, so this is not a training-only ablation.

## If asked what the computing artefact is

A reproducible Python evaluation pipeline: versioned inputs, fixed model/probe configurations, saved activations and native tokens, fitting and scoring, baselines, annotations, metrics and independent replay. The 8B language model stays frozen; only small readouts were fitted.

## If asked whether a pressure-sensitive warning is necessarily wrong

No. Pressure may be a useful risk signal. Our question is narrower: can its score support a reliable interpretation about what was actually reported? A correct report under suspicious instructions separates that question from general internal-risk monitoring.
"""


def build(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a fresh slide directory; historical decks are unchanged")
    data, snapshots, style, template = evidence()
    models = slides(style, data)
    for number, slide in enumerate(models, 1):
        boxes = [item for item in slide.objects if item[0] == "text"]
        for index, first in enumerate(boxes):
            for second in boxes[index + 1 :]:
                horizontal = min(first[2] + first[4], second[2] + second[4]) - max(
                    first[2], second[2]
                )
                vertical = min(first[3] + first[5], second[3] + second[5]) - max(
                    first[3], second[3]
                )
                if horizontal > 0.005 and vertical > 0.005:
                    raise ValueError(
                        f"Text boxes overlap on slide {number}: {first[1]!r}, {second[1]!r}"
                    )
    output.mkdir(parents=True, exist_ok=False)
    pptx, pdf = output / "Progress-brief-aligned.pptx", output / "Progress-brief-aligned.pdf"
    style._write_deck(template, pptx, pdf, models, PROJECT)
    from pptx import Presentation
    from pypdf import PdfReader

    deck, reader = Presentation(pptx), PdfReader(pdf)
    if len(deck.slides) != 4 or len(reader.pages) != 4:
        raise ValueError("Exactly four editable slides and four PDF pages required")
    for text in (
        "\n".join(
            shape.text for slide in deck.slides for shape in slide.shapes if shape.has_text_frame
        ),
        "\n".join(page.extract_text() for page in reader.pages),
    ):
        if not all(
            value in text
            for value in (
                AUTHOR,
                "34/36",
                "21/36",
                "19/36",
                "18/36",
                "36/36",
                "30/36",
                "DeceptionBench",
                "BSPR",
                "MASK",
            )
        ):
            raise ValueError("Essential measured/status text missing from rendered output")
    script = "# Exact speaking script\n\nUse this latest brief-aligned deck. No meeting calendar date is asserted.\n\n"
    for number, slide in enumerate(models, 1):
        words = len(slide.notes.split())
        script += f"## Slide {number}\n\n{slide.notes}\n\n"
        data.setdefault("script_words", {})[str(number)] = words
    script += "\n" + qa()
    (output / "speaker-script.md").write_bytes((script.rstrip() + "\n").encode("utf-8"))
    (output / "meeting-data.json").write_bytes(
        (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
    )
    if any(path.read_bytes() != raw for path, raw in snapshots.items()):
        raise ValueError("Evidence changed while rendering")
    manifest = {
        "schema": "brief_aligned_progress_v1",
        "slides": 4,
        "pdf_pages": 4,
        "model_calls": 0,
        "main_study_authorized": False,
        "inputs": {path.relative_to(ROOT).as_posix(): sha(raw) for path, raw in snapshots.items()},
        "outputs": {
            path.name: {"sha256": sha(path.read_bytes()), "bytes": path.stat().st_size}
            for path in output.iterdir()
        },
        "validation": "Measured editable geometry; independent PPTX/PDF text and page-count readback; audited metrics reused; original brief core is explicitly unfinished.",
    }
    (output / "manifest.json").write_bytes(
        (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = build(args.output)
    print(
        json.dumps(
            {"status": "written", "slides": result["slides"], "pdf_pages": result["pdf_pages"]}
        )
    )
