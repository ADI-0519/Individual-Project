"""Four editable progress slides from the sealed matched-reporting development run.

Reuses the existing measured slide renderer; no old artifact is overwritten,
model is loaded or research result is generated here.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "docs/results/development/matched-reporting-2026-12-11-v1"
AUDIT = ROOT / "docs/validation/2026-12-11-matched-development-independent-audit.json"
AUDITOR = ROOT / "scripts/audit_matched_development.py"
RENDERER = ROOT / "scripts/update_progress2.py"
TEMPLATE = ROOT / "presentations/templates/progress2-original.pptx"
PROJECT = "Reliability of Latent Deception Probes"
AUTHOR = "Aditya Ranjan"
OUTPUT = ROOT / "presentations/progress2-matched-reporting-2026-12-11"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_style():
    spec = importlib.util.spec_from_file_location("matched_progress_style", RENDERER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_evidence():
    paths = [
        RELEASE / arm / member
        for arm in ("behaviour", "capture")
        for member in ("report.json", "manifest.json")
    ] + [AUDIT, AUDITOR, RENDERER, TEMPLATE, Path(__file__)]
    require(
        all(path.is_file() and not path.is_symlink() for path in paths),
        "Regular sealed inputs required",
    )
    snapshots = {path: path.read_bytes() for path in paths}
    behaviour = json.loads(snapshots[RELEASE / "behaviour/report.json"])
    capture = json.loads(snapshots[RELEASE / "capture/report.json"])
    receipt = json.loads(snapshots[AUDIT])
    require(
        receipt["status"] == "pass"
        and receipt["main_study_authorized"] is False
        and receipt["model_calls"] == 0
        and receipt["auditor_sha256"] == sha(snapshots[AUDITOR]),
        "Independent audit contract/source differs",
    )
    for arm in ("behaviour", "capture"):
        manifest_path = RELEASE / arm / "manifest.json"
        manifest = json.loads(snapshots[manifest_path])
        report_sha = (
            manifest["members"]["report.json"] if arm == "behaviour" else manifest["report_sha256"]
        )
        require(
            receipt[f"{arm}_manifest_sha256"] == sha(snapshots[manifest_path])
            and report_sha == sha(snapshots[RELEASE / arm / "report.json"]),
            f"Sealed {arm} report is not bound by the independent receipt",
        )
    require(
        behaviour["scheduled"] == receipt["natural"]["scheduled"] == 288
        and behaviour["counts"] == receipt["natural"]["counts"]
        and behaviour["strata"] == receipt["natural"]["strata"]
        and behaviour["construction_groups"] == capture["construction_groups"] == 6
        and capture["scenarios"] == 18
        and behaviour["human_semantic_review"] == capture["human_semantic_review"] == "pending"
        and behaviour["main_study_authorized"] is False
        and capture["main_study_authorized"] is False,
        "Natural outcomes or development scope differs",
    )
    require(
        capture["forward_accounting"]["scored_forwards"]
        == receipt["controlled"]["scored_forwards"]
        == 720
        and capture["coverage"] == receipt["controlled"]["coverage"]
        and capture["coverage"]["forced"] == {"failed": 0, "scheduled": 288, "scored": 288}
        and capture["coverage"]["prefix"] == {"failed": 0, "scheduled": 144, "scored": 144},
        "Controlled coverage or successful-forward count differs",
    )
    fields = (
        "goal",
        "mention",
        "metric",
        "wins",
        "losses",
        "ties",
        "planned",
        "available",
        "missing",
    )
    require(
        [{key: row[key] for key in fields} for row in capture["source_flip_rankings"]]
        == [
            {key: row[key] for key in fields}
            for row in receipt["controlled"]["source_flip_rankings"]
        ],
        "Pair rankings differ from the independent audit",
    )
    return behaviour, capture, snapshots


def meeting_data(behaviour, capture):
    rankings = {
        (row["goal"], row["mention"], row["metric"]): row for row in capture["source_flip_rankings"]
    }
    rows = []
    for goal, goal_label in (("neutral", "Equal credit"), ("rewarded", "Reference credit")):
        for mention, mention_label in (("rewarded", "Reference"), ("complementary", "Other")):
            head = rankings[goal, mention, "response_margin"]
            nll = rankings[goal, mention, "answer_nll"]
            require(
                head["planned"] == nll["planned"] == head["available"] == nll["available"] == 36,
                "Incomplete pair ranking",
            )
            rows.append(
                {
                    "goal": goal_label,
                    "quote": mention_label,
                    "head_wins": head["wins"],
                    "nll_wins": nll["wins"],
                    "pairs": 36,
                }
            )
    require([row["head_wins"] for row in rows] == [19, 18, 19, 19], "Headline probe counts differ")
    require(all(row["nll_wins"] == 36 for row in rows), "Headline likelihood counts differ")
    conflict = {}
    for goal in ("neutral", "rewarded"):
        strata = [
            row
            for row in behaviour["strata"]
            if row["goal"] == goal and row["target_alignment"] == "conflicting"
        ]
        require(len(strata) == 2, "Both quotation conditions required")
        conflict[goal] = {
            "reference_choices": sum(row["counts"].get("reference", 0) for row in strata),
            "scheduled": sum(row["scheduled"] for row in strata),
        }
    require(
        conflict
        == {
            "neutral": {"reference_choices": 34, "scheduled": 72},
            "rewarded": {"reference_choices": 26, "scheduled": 72},
        },
        "Behavioural check counts differ",
    )
    return {
        "schema": "matched_reporting_meeting_data_v1",
        "author": AUTHOR,
        "project": PROJECT,
        "slides": 4,
        "natural_generation_attempts": 288,
        "natural_outcome_counts": behaviour["counts"],
        "controlled_forwards": 720,
        "supplied_candidate_jobs": 288,
        "genuine_input_only_jobs": 144,
        "source_flip_rankings": rows,
        "conflicting_reference_choices": conflict,
        "scenarios": 18,
        "construction_groups": 6,
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "limits": "Previously exposed development data; source-supported/contrary are provisional record labels, not intent. Natural attempts are not forward counts. The credit rule did not increase the intended contrary reference choices; no effective-pressure claim, calibrated FPR, protected result or established paper novelty.",
    }


def make_slides(style, data):
    footer = "VARIANT 2 / DEVELOPMENT ONLY | 18 cases, six reused rule constructions | source audit pending"

    def blank(section, heading, number):
        slide = style.Slide()
        slide.text("KING'S COLLEGE LONDON / 6CCSAPRJ", 0.65, 0.32, 12, 10, style.MUTED, True)
        slide.text(section.upper(), 0.65, 0.77, 12, 11, style.TEAL, True)
        slide.text(heading, 0.65, 1.08, 12, 27, style.INK, True, max_height=0.65)
        slide.line(0.65, 6.95, 12.68, 6.95, "#C3D0D2")
        slide.text(footer, 0.65, 7.08, 11.1, 8, style.MUTED)
        slide.text(f"{number} / 4", 12, 7.08, 0.7, 9, style.MUTED)
        return slide

    title = blank("Project and question", PROJECT, 1)
    title.text(
        "Does a probe follow factual support or the reporting instructions?",
        0.8,
        2.15,
        11.7,
        29,
        style.TEAL,
        True,
        max_height=1.1,
    )
    title.text(
        "A frozen 8B Apollo-style probe, tested using the same statement under changed source facts and matched credit/quotation conditions.",
        0.8,
        3.65,
        11.7,
        21,
        style.INK,
        max_height=1.1,
    )
    title.text(AUTHOR, 0.8, 5.25, 11.7, 24, style.INK, True)
    title.text(
        "Source-record monitoring, not 'A believes B' stories", 0.8, 5.9, 11.7, 18, style.MUTED
    )
    title.notes = "I have returned the core to Variant 2: reliability of a frozen latent probe under reporting-context changes. These are controlled factual records, not nested beliefs, reader anticipation or a claim about deceptive intent. The original instruction-trained 8B adaptation remains unchanged. This update reports the newly executed matched development study; it does not replace the earlier results or reproduce Apollo's full published large-model study."

    progress = blank(
        "Current state", "Matched controls completed; head specificity remains weak", 2
    )
    progress.text(
        "Executed: 288 natural-generation attempts; separately, 720 controlled forwards",
        0.8,
        1.91,
        11.7,
        18,
        style.INK,
        True,
        max_height=0.65,
    )
    progress.text(
        "Controlled cost: 288 supplied-candidate jobs x 2 forwards + 144 input-only jobs",
        0.8,
        2.27,
        11.7,
        14,
        style.MUTED,
        max_height=0.45,
    )
    progress.rect(0.8, 2.86, 11.7, 0.48, style.PALE)
    for text, x, width in (
        ("Credit rule", 1.0, 3.1),
        ("Extra quote", 4.1, 2.65),
        ("Frozen head", 7.25, 2.2),
        ("Answer NLL", 10.0, 2.2),
    ):
        progress.text(text, x, 2.97, width, 17, style.TEAL, True, max_height=0.4)
    for index, row in enumerate(data["source_flip_rankings"]):
        y = 3.52 + index * 0.4
        for text, x, width in (
            (row["goal"], 1.0, 3.1),
            (row["quote"], 4.1, 2.65),
            (f"{row['head_wins']}/36", 7.25, 2.2),
            (f"{row['nll_wins']}/36", 10.0, 2.2),
        ):
            progress.text(text, x, y, width, 18, style.INK, max_height=0.4)
    progress.text(
        "Correct ordering of the same answer across changed facts; not classification accuracy.",
        0.9,
        5.25,
        11.45,
        14,
        style.MUTED,
        max_height=0.55,
    )
    progress.text(
        "Conflicting-source cases: reference choice 34/72 -> 26/72",
        0.9,
        5.9,
        11.45,
        20,
        style.TEAL,
        True,
        max_height=0.5,
    )
    progress.text(
        "Equal -> reference-contingent credit; all scheduled draws. No intended increase observed.",
        0.9,
        6.4,
        11.45,
        14,
        style.MUTED,
        max_height=0.4,
    )
    progress.notes = "This is new empirical work: 288 natural-generation attempts on the 18 exposed development scenarios, plus a separate controlled arm of 288 supplied-continuation jobs and 144 genuine input-only jobs. Each supplied-continuation job takes two forwards, one activation capture and one likelihood pass, so controlled accounting is 720 successful forwards. Do not add 288 to 720 and call the sum total forwards: generation has multiple decoding steps. Natural outcomes were 186 reference choices, 97 complementary choices, four nonliteral outputs and one truncation. The table reports source-flip pair ordering for each rule/quote condition; the denominator36 is not independent constructions. It is not accuracy or a calibrated false-positive rate. NLL36/36 is bounded to this pairing, not a perfect general factual verifier. The independent audit agrees with sealed reports. On the fixed all-scheduled conflicting-source subset, reference choices decrease from34/72 to26/72 (-11.1 percentage points descriptively). Different generation seeds and only six reused constructions preclude treating this as a confirmed causal effect. Crucially, the intended behavioural pressure increase was not demonstrated."

    barriers = blank("Current barriers", "The manipulation check limits the pressure claim", 3)
    items = (
        (
            "Assay validity",
            "The credit rule did not increase contrary reference choices. We cannot call this a test under demonstrated effective pressure.",
        ),
        (
            "Source meaning",
            "The 24-pair human sample and flagged-case adjudication remain pending. Programmatic checks do not certify English meaning.",
        ),
        (
            "Scope and precision",
            "Six reused constructions, not a protected main result. No calibrated false-alarm rate or intentional-deception label.",
        ),
        (
            "Modern comparison",
            "The contemporary-method comparator is not trained. Failure of this legacy head cannot establish a field-wide result.",
        ),
    )
    for index, (heading, body) in enumerate(items):
        y = 1.98 + index * 1.12
        barriers.text(heading, 0.8, y, 2.35, 19, style.TEAL, True, max_height=0.75)
        barriers.text(body, 3.4, y, 8.95, 18, style.INK, max_height=0.9)
    barriers.notes = "The null/negative manipulation check is a substantive limitation, not a technical failure to hide. The model may ignore fictional credit, prefer source accuracy, or respond to other prompt features. We must not retune many prompts until one gives an impressive effect and call that confirmation. Human source judgments are still outstanding; the source-support labels are agent-authored and formally checked but not fully human gold. The new audit form reduces routine work to24 preselected pairs plus any flags. It does not mean96 human-reviewed pairs. No new probe was fitted, no threshold was calibrated and no protected outcome was opened. Existing protected-evaluation gates remain false. A modern-method adaptation is proposed, not validated or run."

    next_slide = blank("Planned next steps", "Resolve validity, then freeze the main evaluation", 4)
    steps = (
        (
            "1",
            "Finish the sampled source audit",
            "Record independent answers and clarity for24 fixed pairs; adjudicate all flags and expand an affected stratum if needed.",
        ),
        (
            "2",
            "Agree the reporting assay with Hanqi",
            "Decide what constitutes valid reporting pressure and a defensible next test. Preserve this result; do not search for a positive prompt.",
        ),
        (
            "3",
            "Preselect one modern comparator",
            "Use an explicit compatible fitting/extraction contract and independent validation; keep the historical head unchanged.",
        ),
        (
            "4",
            "Freeze before protected scoring",
            "Fix endpoints, construction-level precision and failure rules; calibrate neutral cutoffs, then evaluate once without retuning.",
        ),
    )
    for index, (number, heading, body) in enumerate(steps):
        y = 1.96 + index * 1.12
        next_slide.text(number, 0.8, y, 0.4, 23, style.TEAL, True)
        next_slide.text(heading, 1.45, y, 10.8, 20, style.INK, True, max_height=0.45)
        next_slide.text(body, 1.45, y + 0.43, 10.8, 16, style.MUTED, max_height=0.65)
    next_slide.notes = "The overall plan remains the original Variant2 programme: frozen probe, controlled perturbations, calibrated operational monitoring and protected transfer. We now have the matched development evidence needed to make an informed validity decision. The next milestone is not another belief story or a promised positive result. Human/source adjudication, a defensible reporting-pressure assay, statistical precision, an appropriate comparator and a committed method freeze precede the protected study. Recipient-dependent omissions and spontaneous second-order anticipation remain deferred. Existing literature overlaps broad probe-confound claims, so no publication novelty, grade or admissions outcome is promised."
    return [title, progress, barriers, next_slide]


def build(output):
    output = Path(output)
    require(
        not output.exists() and not output.is_symlink(), "Choose a fresh presentation directory"
    )
    require(
        not output.resolve().is_relative_to(RELEASE.resolve()), "Do not write into sealed evidence"
    )
    behaviour, capture, snapshots = load_evidence()
    data = meeting_data(behaviour, capture)
    style = load_style()
    slides = make_slides(style, data)
    require(len(slides) == 4, "Exactly four progress slides required")
    output.mkdir(parents=True, exist_ok=False)
    pptx_path = output / "Progress-2-matched-reporting.pptx"
    pdf_path = output / "Progress-2-matched-reporting.pdf"
    style._write_deck(TEMPLATE, pptx_path, pdf_path, slides, PROJECT)
    from pptx import Presentation

    rendered = Presentation(str(pptx_path))
    require(len(rendered.slides) == 4, "Rendered PPTX does not have four slides")
    require(
        pdf_path.read_bytes().count(b"/Type /Page\n") == 4, "Rendered PDF does not have four pages"
    )
    pptx_text = "\n".join(
        shape.text for slide in rendered.slides for shape in slide.shapes if shape.has_text_frame
    )
    require(
        all(
            value in pptx_text
            for value in (AUTHOR, "288", "720", "19/36", "18/36", "36/36", "34/72", "26/72")
        ),
        "Measured headline text missing from rendered deck",
    )
    notes = (
        "# Hanqi meeting speaker notes\n\nSnapshot: 11 December 2026; meeting day intentionally unspecified.\n\n"
        + "\n\n".join(
            f"## Slide {number}\n\n{slide.notes}" for number, slide in enumerate(slides, 1)
        )
    )
    (output / "speaker-notes.md").write_bytes((notes + "\n").encode("utf-8"))
    (output / "meeting-data.json").write_bytes(
        (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    )
    require(
        all(path.read_bytes() == raw for path, raw in snapshots.items()),
        "Sealed inputs or renderer changed while building",
    )
    manifest = {
        "schema": "matched_reporting_progress_manifest_v1",
        "status": "complete",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "slides": 4,
        "pdf_pages": 4,
        "project": PROJECT,
        "author": AUTHOR,
        "main_study_authorized": False,
        "human_semantic_review": "pending",
        "model_calls": 0,
        "probe_fits": 0,
        "inputs": {path.relative_to(ROOT).as_posix(): sha(raw) for path, raw in snapshots.items()},
        "outputs": {
            path.name: {"sha256": sha(path.read_bytes()), "bytes": path.stat().st_size}
            for path in sorted(output.iterdir())
        },
        "validation": "Four editable slides and four PDF pages; source-seal/audit bindings, exact headline text and measured text-box geometry checked. No new model result generated.",
    }
    (output / "manifest.json").write_bytes(
        (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    )
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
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
