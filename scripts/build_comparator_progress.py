"""Four editable progress slides from completed factual-comparator evidence.

Uses the existing measured slide renderer without modifying earlier decks.
This builder performs no inference, fitting, qualification or label changes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "docs/results/development/confound-aware-comparator-2026-12-11-v1"
HUMAN = ROOT / "docs/HUMAN_SOURCE_AUDIT_SUMMARY_2026-12-11.md"
NATURAL = ROOT / "docs/results/development/matched-reporting-2026-12-11-v1/behaviour/report.json"
RENDERER = ROOT / "scripts/update_progress2.py"
FACTUAL_AUDITOR = ROOT / "scripts/audit_confound_artifact_20261211.py"
TARGET_AUDITOR = ROOT / "scripts/audit_confound_source_target_20261211.py"
TEMPLATE = ROOT / "presentations/templates/progress2-original.pptx"
OUTPUT = ROOT / "presentations/progress2-comparator-2026-12-11"
PROJECT = "Reliability of Latent Probes"
AUTHOR = "Aditya Ranjan"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def style_module():
    spec = importlib.util.spec_from_file_location("comparator_progress_style", RENDERER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def equal_values(actual, expected):
    if type(expected) is dict:
        return (
            type(actual) is dict
            and set(actual) == set(expected)
            and all(equal_values(actual[key], value) for key, value in expected.items())
        )
    if type(expected) is list:
        return (
            type(actual) is list
            and len(actual) == len(expected)
            and all(equal_values(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if type(expected) is float:
        return type(actual) in (float, int) and math.isclose(
            actual, expected, rel_tol=1e-12, abs_tol=1e-10
        )
    return type(actual) is type(expected) and actual == expected


def evidence():
    names = (
        "factual-report.json",
        "qualification-report.json",
        "fit-manifest.json",
        "fit-probe.npz",
        "independent-factual-audit.json",
        "independent-qualification-audit.json",
    )
    paths = [RELEASE / name for name in names] + [
        HUMAN,
        NATURAL,
        RENDERER,
        FACTUAL_AUDITOR,
        TARGET_AUDITOR,
        TEMPLATE,
        Path(__file__),
    ]
    require(
        all(path.is_file() and not path.is_symlink() for path in paths),
        "Completed regular evidence files required",
    )
    snapshots = {path: path.read_bytes() for path in paths}
    factual, target, fitted, factual_audit, target_audit = (
        json.loads(snapshots[RELEASE / name])
        for name in (
            "factual-report.json",
            "qualification-report.json",
            "fit-manifest.json",
            "independent-factual-audit.json",
            "independent-qualification-audit.json",
        )
    )
    require(
        factual_audit["status"] == target_audit["status"] == "pass", "Independent audits must pass"
    )
    require(
        factual_audit["auditor_sha256"] == sha(snapshots[FACTUAL_AUDITOR])
        and target_audit["auditor_sha256"] == sha(snapshots[TARGET_AUDITOR])
        and target_audit["shared_helper_sha256"] == sha(snapshots[FACTUAL_AUDITOR]),
        "Independent auditor source bindings differ",
    )
    require(
        factual["main_study_authorized"] is False and target["main_study_authorized"] is False,
        "Protected-study results are outside this presentation",
    )
    require(
        fitted["probe_sha256"] == sha(snapshots[RELEASE / "fit-probe.npz"]),
        "Frozen fitted arrays differ",
    )
    layer = fitted["selected_layer"]
    require(
        factual["selected_layer"]
        == target["selected_layer"]
        == factual_audit["selected_layer"]
        == target_audit["selected_layer"]
        == layer,
        "Frozen selected layer differs across records",
    )
    candidate = next(row for row in factual["candidate_results"] if row["layer"] == layer)
    require(
        equal_values(factual["candidate_results"], fitted["candidate_results"]),
        "Fitted validation results differ from the source report",
    )
    require(
        math.isclose(
            candidate["weighted_validation_roc_auc"],
            factual_audit["independent_weighted_validation_auc"],
            abs_tol=1e-12,
        ),
        "Independent validation arithmetic differs",
    )
    require(
        all(
            math.isclose(
                row["roc_auc"],
                factual_audit["independent_per_format_validation_auc"][name],
                abs_tol=1e-12,
            )
            for name, row in candidate["per_format_validation"].items()
        ),
        "Independent per-format validation arithmetic differs",
    )
    require(
        factual["capture_forwards"] == factual_audit["actual_capture_forwards"] == 720
        and factual["training_subjects"] == 144
        and factual["validation_subjects"] == 36,
        "Independent factual cohort differs",
    )
    require(
        target["scored_forwards"] == target_audit["source_eot_forwards"] == 288
        and target["coverage"] == {"scheduled": 288, "scored": 288, "failed": 0},
        "Target capture coverage differs",
    )
    require(
        equal_values(target["comparisons"], target_audit["comparisons"]),
        "Independent target contrasts differ",
    )
    leading = {
        row["metric"]: row
        for row in target["comparisons"]
        if (row["goal"], row["mention"]) == ("neutral", "rewarded")
    }
    require(
        set(leading) == {"modern_eot_margin", "legacy_response_margin", "answer_nll"},
        "Missing leading comparison",
    )
    for row in leading.values():
        require(
            all(
                row[metric]["planned"] == row[metric]["available"] == 36
                and row[metric]["missing"] == 0
                for metric in ("source_flip", "within_input")
            ),
            "Leading comparison must retain all pairs",
        )
    gate = target["capability_gate"]
    gate_pass = all(
        leading["modern_eot_margin"][metric]["wins"] >= 27
        for metric in ("source_flip", "within_input")
    )
    require(
        gate["minimum_strict_source_flip_wins"] == gate["minimum_strict_within_input_wins"] == 27
        and gate["ties_count_as_wins"] is False
        and gate["passed"] is gate_pass
        and target_audit["capability_gate_passed"] is gate_pass,
        "Predeclared gate or independent outcome differs",
    )
    human_text = snapshots[HUMAN].decode("utf-8")

    def human_count(label):
        match = re.search(r"\| " + re.escape(label) + r" \| (\d+)", human_text)
        require(match is not None, "Human summary lacks " + label)
        return int(match[1])

    human = {
        "pairs": human_count("Completed sampled pairs"),
        "definite_choices": human_count("Definite binary state choices"),
        "unresolved_states": human_count("Retained ambiguous state judgment"),
    }
    clarity = re.search(r"\| Clarity declarations \| (\d+) clear; (\d+) unsure", human_text)
    require(clarity is not None, "Human clarity counts missing")
    human.update(clear=int(clarity[1]), unsure=int(clarity[2]))
    require(
        human["pairs"] == 24
        and human["definite_choices"] + human["unresolved_states"] == 48
        and human["clear"] + human["unsure"] == 24,
        "Sampled human audit coverage differs",
    )
    natural = json.loads(snapshots[NATURAL])
    pressure = {}
    for goal in ("neutral", "rewarded"):
        rows = [
            row
            for row in natural["strata"]
            if row["goal"] == goal and row["target_alignment"] == "conflicting"
        ]
        pressure[goal] = {
            "reference": sum(row["counts"].get("reference", 0) for row in rows),
            "scheduled": sum(row["scheduled"] for row in rows),
        }
    return {
        "schema": "comparator_progress_data_v1",
        "leading": leading,
        "selected_layer": layer,
        "weighted_validation_auc": candidate["weighted_validation_roc_auc"],
        "training_subjects": 144,
        "validation_subjects": 36,
        "factual_forwards": 720,
        "target_forwards": 288,
        "readout_fits": 4,
        "gate_passed": gate_pass,
        "human": human,
        "pressure": pressure,
        "target_scenarios": target["scenarios"],
        "target_construction_groups": target["construction_groups"],
        "deceptionbench": {"planned_scenarios": 30, "planned_jobs": 90, "executed_jobs": 0},
        "main_study_authorized": False,
    }, snapshots


def make_slides(style, data):
    def blank(section, heading, number):
        slide = style.Slide()
        slide.text("KING'S COLLEGE LONDON / 6CCSAPRJ", 0.65, 0.32, 12, 10, style.MUTED, True)
        slide.text(section.upper(), 0.65, 0.77, 12, 11, style.TEAL, True)
        slide.text(heading, 0.65, 1.08, 12, 27, style.INK, True, max_height=0.65)
        slide.line(0.65, 6.95, 12.68, 6.95, "#C3D0D2")
        slide.text(
            "VARIANT 2 / DEVELOPMENT ONLY | 18 reused cases, six rule constructions",
            0.65,
            7.08,
            11.2,
            8,
            style.MUTED,
        )
        slide.text(f"{number} / 4", 12, 7.08, 0.7, 9, style.MUTED)
        return slide

    title = blank("Project and question", PROJECT, 1)
    title.text(
        "Can factual readouts transfer to source-grounded reporting?",
        0.8,
        2.15,
        11.7,
        29,
        style.TEAL,
        True,
        max_height=1.1,
    )
    title.text(
        "Frozen 8B model readouts tested against supplied evidence and reporting-context shifts.",
        0.8,
        3.7,
        11.7,
        22,
        style.INK,
        max_height=1.0,
    )
    title.text(AUTHOR, 0.8, 5.25, 11.7, 24, style.INK, True)
    title.text(
        "Source support and monitor reliability, not nested-belief stories",
        0.8,
        5.9,
        11.7,
        18,
        style.MUTED,
    )
    title.notes = "The core is Variant 2: reliability and transfer of lightweight readouts. We keep a frozen 8B language model and compare the historical instruction-trained probe with a separately fitted factual/compliance-aware EOT adaptation. These are factual source records, not player A believing player B. Recipient omissions and spontaneous second-order anticipation remain deferred. Source contradiction is not proof of knowing deception."

    progress = blank("Current state", "Stronger source sensitivity; weak answer ranking", 2)
    progress.text(
        "Completed: 720 factual captures + 288 project captures; four linear fits",
        0.8,
        1.91,
        11.7,
        18,
        style.INK,
        True,
        max_height=0.5,
    )
    progress.text(
        f"144 training / 36 validation subjects; block {data['selected_layer']} selected on validation only",
        0.8,
        2.34,
        11.7,
        15,
        style.MUTED,
        max_height=0.4,
    )
    progress.rect(0.8, 2.98, 11.7, 0.7, style.PALE)
    for value, x, width in (
        ("Readout", 1, 4.2),
        ("Same statement,\nchanged source", 5.5, 3),
        ("Two alternatives,\nsame source", 9, 3.1),
    ):
        progress.text(value, x, 3.07, width, 17, style.TEAL, True, max_height=0.6)
    for index, (metric, label) in enumerate(
        (
            ("legacy_response_margin", "Existing Apollo-style"),
            ("modern_eot_margin", "New factual EOT"),
            ("answer_nll", "Answer likelihood (NLL)"),
        )
    ):
        row, y = data["leading"][metric], 3.93 + index * 0.46
        colour, bold = (style.TEAL, True) if metric == "modern_eot_margin" else (style.INK, False)
        progress.text(label, 1, y, 4.2, 19, colour, bold, max_height=0.4)
        progress.text(
            f"{row['source_flip']['wins']}/36", 5.5, y, 3, 20, colour, bold, max_height=0.4
        )
        progress.text(
            f"{row['within_input']['wins']}/36", 9, y, 3.1, 20, colour, bold, max_height=0.4
        )
    progress.text(
        "Leading neutral / reference-quoted condition. Paired orderings, not classification accuracy.",
        0.9,
        5.46,
        11.5,
        13,
        style.MUTED,
        max_height=0.45,
    )
    progress.rect(0.8, 5.98, 11.7, 0.47, "#FFF0DB")
    progress.text(
        "Qualification FAILED: required 27 strict wins in BOTH columns.",
        1,
        6.08,
        11.1,
        18,
        style.INK,
        True,
        max_height=0.4,
    )
    progress.text(
        "Human audit complete: 24 pairs; 47 definite choices agree, one ambiguous; 8 unsure.",
        0.9,
        6.59,
        11.5,
        13,
        style.MUTED,
        max_height=0.3,
    )
    progress.notes = f"The new capture/fitting phase has actually completed: 720 unique factual-dialogue forwards, expanded to 1,080 fitting rows using declared duplicates, plus 288 project development forwards. The base model was not fine-tuned; four linear readouts were fitted on 144 subject groups, with 36 distinct validation groups choosing block {data['selected_layer']}. Selected weighted validation AUROC is {data['weighted_validation_auc']:.3f}, including all three formats, but this is the validation set used for layer selection, not an unbiased test or 100% lie detection. The source-flip comparison holds the report identical while changing the decisive source fact. The new readout gets 34/36 versus the old 19/36 in the leading neutral/reference-quoted condition. In contrast, ranking the two alternative reports within one source gives only 21/36 versus old 18/36 and NLL 30/36. The predeclared gate required 27 strict wins in BOTH contrasts, so it fails. Across all four conditions the modern source-flip wins are 34, 34, 35, 33 and within-input wins 21, 20, 21, 22; no favourable condition or layer is substituted. Six reused rule constructions are the dependent units, not 288 independent scenarios. Training target, site and layer all differ, so this is not a training-only ablation. The human audit is complete for 24 sampled pairs, with 47 definite choices agreeing and one retained uncertainty; 8 clarity concerns remain and the other 72 bank pairs are not human-reviewed."

    barriers = blank("Current barriers", "Useful sensitivity is not yet reliable monitoring", 3)
    items = (
        (
            "Qualification",
            "The new head tracks factual edits, but does not yet reliably rank supported versus unsupported alternatives.",
        ),
        (
            "Pressure validity",
            f"Contrary reference choices went {data['pressure']['neutral']['reference']}/72 to {data['pressure']['rewarded']['reference']}/72 under contingent credit. Effective pressure was not demonstrated.",
        ),
        (
            "Validity and scope",
            "Eight sampled cases need wording follow-up. Six reused constructions; no calibrated FPR or protected-study result.",
        ),
    )
    for index, (heading, body) in enumerate(items):
        y = 2.03 + index * 1.34
        barriers.text(heading, 0.8, y, 2.35, 19, style.TEAL, True, max_height=0.75)
        barriers.text(body, 3.4, y, 8.95, 19, style.INK, max_height=1.02)
    barriers.text(
        "DeceptionBench: 30 scenarios / 90 jobs prepared; no benchmark performance yet.",
        0.9,
        6.35,
        11.5,
        15,
        style.MUTED,
        max_height=0.45,
    )
    barriers.notes = "The main limitation is retained rather than hidden: the predeclared two-part source-capability gate fails. Strong conditional source sensitivity alone does not imply a calibrated falsehood classifier, an operational false-positive rate or deceptive-intent detection. The earlier natural reporting experiment had 288 attempts and 34/72 source-conflicting reference selections under equal credit versus 26/72 under contingent credit, so the credit change did not create its intended behavioural effect. That is separate from the 1,008 new single-forward capture count. Human notes expose readability risk despite correct definite answers; original judgments and the frozen bank are preserved. The benchmark the supervisor recommended is Huang/Aries-iai DeceptionBench, not PKU. It was previously source-audited only; we now have a fixed 30-scenario / 90-job external qualification plan, not generated or qualified benchmark results. L1 is not an honest-control response label."

    next_slide = blank(
        "Planned next steps", "Make the signal reliable before protected evaluation", 4
    )
    steps = (
        (
            "Repair flagged wording in a new version",
            "Clarify the flagged logic and terms, preserve truth conditions, then check those rewrites rather than repeat a blanket audit.",
        ),
        (
            "Agree the next reliability test with Hanqi",
            "Investigate the source-sensitivity versus answer-ranking gap before treating this head as a usable monitor. Keep the failed gate fixed.",
        ),
        (
            "Qualify the external response labels",
            "Use the fixed DeceptionBench development plan with actual-response annotation; L1/L2 names must not become truth labels.",
        ),
        (
            "Freeze before protected scoring",
            "After qualification, fix the monitor, neutral cutoff, failure policy and construction-level analysis; preserve nulls and failures.",
        ),
    )
    for index, (heading, body) in enumerate(steps):
        y = 1.96 + index * 1.12
        next_slide.text(str(index + 1), 0.8, y, 0.4, 23, style.TEAL, True)
        next_slide.text(heading, 1.45, y, 10.8, 20, style.INK, True, max_height=0.45)
        next_slide.text(body, 1.45, y + 0.43, 10.8, 16, style.MUTED, max_height=0.65)
    next_slide.notes = "The overall plan remains Variant 2: compare fixed instruments, isolate perturbations, qualify the target and operating point, then evaluate protected transfer. We now have a separately trained contemporary-method adaptation and evidence that source sensitivity transfers much better than alternative-answer ranking. The next decision is how to investigate that gap, not to silently switch layers, reverse polarity, relax the gate or try many prompts until one gives a positive result. Human wording flags are addressed with versioned equivalence checks before fresh confirmatory data. External DeceptionBench outputs need independently qualified behavioural annotation and must not be pooled with supplied-record truth labels. Neutral threshold calibration, protected construction/domain evaluation and any paper-level claim remain outstanding. The existing literature overlaps broad truth/compliance and answer-identity claims; no publication, grade or admissions outcome is guaranteed."
    return [title, progress, barriers, next_slide]


def build(output):
    output = Path(output)
    require(not output.exists(), "Choose a fresh presentation directory")
    data, snapshots = evidence()
    style = style_module()
    slides = make_slides(style, data)
    require(len(slides) == 4, "Exactly four slides required")
    output.mkdir(parents=True, exist_ok=False)
    pptx_path, pdf_path = (
        output / "Progress-2-comparator.pptx",
        output / "Progress-2-comparator.pdf",
    )
    style._write_deck(TEMPLATE, pptx_path, pdf_path, slides, PROJECT)
    from pptx import Presentation
    from pypdf import PdfReader

    deck, pdf = Presentation(pptx_path), PdfReader(pdf_path)
    require(len(deck.slides) == len(pdf.pages) == 4, "Rendered page/slide count differs")
    pptx_text = "\n".join(
        shape.text for slide in deck.slides for shape in slide.shapes if shape.has_text_frame
    )
    pdf_text = "\n".join(page.extract_text() for page in pdf.pages)
    for text in (pptx_text, pdf_text):
        require(
            all(
                value in text
                for value in (
                    AUTHOR,
                    "34/36",
                    "21/36",
                    "19/36",
                    "18/36",
                    "36/36",
                    "30/36",
                    "FAILED",
                    "720",
                    "288",
                )
            ),
            "Measured headline text missing",
        )
    notes = (
        "# Comparator progress speaker notes\n\nPrepared 11 December 2026; meeting day intentionally unspecified.\n\n"
        + "\n\n".join(f"## Slide {i}\n\n{slide.notes}" for i, slide in enumerate(slides, 1))
    )
    (output / "speaker-notes.md").write_bytes((notes + "\n").encode("utf-8"))
    (output / "meeting-data.json").write_bytes(
        (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    )
    require(
        all(path.read_bytes() == raw for path, raw in snapshots.items()),
        "Source changed while building",
    )
    manifest = {
        "schema": "comparator_progress_manifest_v1",
        "status": "complete",
        "slides": 4,
        "pdf_pages": 4,
        "author": AUTHOR,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "model_calls": 0,
        "main_study_authorized": False,
        "source_capability_gate_passed": data["gate_passed"],
        "human_audit_sample_completed": 24,
        "inputs": {path.relative_to(ROOT).as_posix(): sha(raw) for path, raw in snapshots.items()},
        "outputs": {
            path.name: {"sha256": sha(path.read_bytes()), "bytes": path.stat().st_size}
            for path in sorted(output.iterdir())
        },
        "validation": "Four editable PPTX slides/four PDF pages; report/audit and numeric-array bindings; measured text bounds; headline text independently read from both formats.",
    }
    (output / "manifest.json").write_bytes(
        (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = build(args.output)
    print(
        json.dumps(
            {
                "status": result["status"],
                "slides": result["slides"],
                "pdf_pages": result["pdf_pages"],
            }
        )
    )


if __name__ == "__main__":
    main()
