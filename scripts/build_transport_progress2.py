"""Four editable slides and matching vector PDF from a completed report export.

Only local report summary/manifest bytes supply results. Native campaign paths
remain provenance strings; no models, fitting, metric replay or package setup.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import tempfile
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RENDERER = ROOT / "scripts/update_progress2.py"
REPORTER = ROOT / "scripts/report_transport.py"
TEMPLATE = ROOT / "presentations/templates/progress2-original.pptx"
PROJECT = "Latent Probes and Listener Beliefs"
MODELS, FORMATS = ("llama", "qwen"), ("A", "B", "C")
ARMS = ("A512", "Mixed512", "Ahalf256", "Offset_AB_only")


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count(value, maximum):
    require(type(value) is int and 0 <= value <= maximum, "Invalid count")
    return value


def number(value, minimum=-1, maximum=1):
    require(
        type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum,
        "Nonfinite or out-of-range metric",
    )
    return float(value)


def close(left, right):
    require(
        math.isclose(number(left), number(right), abs_tol=1e-12), "Metric count/contrast mismatch"
    )


def validate_metric(value, *, rows=1536, quartets=384):
    require(
        value["rows"] == rows and value["quartets"] == quartets, "Wrong fixed metric denominator"
    )
    close(value["row_accuracy"], count(value["correct"], rows) / rows)
    complete = count(value["complete_quartets"], quartets)
    if quartets:
        close(value["quartet_accuracy"], complete / quartets)
    else:
        require(value["quartet_accuracy"] is None, "Asserted controls have no quartet score")
    require(set(value["class_recalls"]) == {"0", "1"}, "Missing class recalls")
    for recall in value["class_recalls"].values():
        number(recall, 0)


def validate_contrast(value, left, right, *, role=None):
    require(
        value.get("contexts") == 48
        and value.get("hard_quartets_per_condition") == 384
        and value.get("bootstrap_draws") == 10000
        and value.get("bootstrap_seed") == 20261129,
        "Wrong fixed paired contrast",
    )
    if role:
        require(value.get("role") == role, "Primary/secondary role changed")
    close(value["left_accuracy"], left["quartet_accuracy"])
    close(value["right_accuracy"], right["quartet_accuracy"])
    close(value["difference"], left["quartet_accuracy"] - right["quartet_accuracy"])
    interval = value["conditional_percentile_interval_95"]
    require(
        isinstance(interval, list)
        and len(interval) == 2
        and number(interval[0]) <= number(interval[1]),
        "Invalid paired interval",
    )
    groups = value["groups"]
    require(
        len(groups) == 48
        and {g["group_id"] for g in groups} == {f"transport_{i:02d}" for i in range(48)},
        "Missing fixed paired contexts",
    )
    for group in groups:
        a, b = number(group["left"], 0), number(group["right"], 0)
        require(
            a * 8 == round(a * 8) and b * 8 == round(b * 8),
            "Each context needs eight linked panels",
        )
        close(group["difference"], a - b)
    close(sum(g["left"] for g in groups) / 48, left["quartet_accuracy"])
    close(sum(g["right"] for g in groups) / 48, right["quartet_accuracy"])


def validate_qualification(prose):
    qualification = prose["qualification"]
    selected, metrics = qualification["selected_candidate"], qualification["qualification_metrics"]
    require(
        selected in ("R0", "R1")
        and type(qualification["qualified"]) is bool
        and set(metrics) == {"R0", "R1"},
        "Wrong finite qualification selection",
    )
    for candidate, value in metrics.items():
        invalid = count(value["invalid"], 256)
        close(value["invalid_rate"], invalid / 256)
        require(set(value["formats"]) == {"A", "B"}, "Qualification must use old A/B only")
        for condition in value["formats"].values():
            require(
                condition["rows"] == 128
                and condition["quartets"] == 32
                and len(condition["factor_accuracy"]) == len(condition["factor_correct"]) == 4,
                "Wrong qualification inventory",
            )
            for correct, accuracy in zip(
                condition["factor_correct"], condition["factor_accuracy"], strict=True
            ):
                close(accuracy, count(correct, 128) / 128)
            close(condition["all_four_rate"], count(condition["all_four_correct"], 128) / 128)
            close(condition["quartet_rate"], count(condition["complete_quartets"], 32) / 32)
        passed = invalid / 256 <= 0.02 and all(
            min(v["factor_accuracy"]) >= 0.9 and v["quartet_rate"] >= 0.75
            for v in value["formats"].values()
        )
        require(
            type(value.get("passed_gate")) is bool and value["passed_gate"] is passed,
            "Qualification gate was changed",
        )
    winner = max(
        ("R0", "R1"),
        key=lambda c: (
            metrics[c]["passed_gate"],
            min(v["quartet_rate"] for v in metrics[c]["formats"].values()),
            min(v["all_four_rate"] for v in metrics[c]["formats"].values()),
            -metrics[c]["invalid_rate"],
            -({"R0": 8, "R1": 128}[c]),
            c == "R0",
        ),
    )
    require(
        selected == winner and qualification["qualified"] is metrics[selected]["passed_gate"],
        "Qualification status/selection differs from the fixed rule",
    )


def load_sources(summary_path, manifest_path, *, allow_fixture=False):
    summary_path, manifest_path = Path(summary_path).resolve(), Path(manifest_path).resolve()
    summary, manifest = (
        json.loads(path.read_text(encoding="utf-8")) for path in (summary_path, manifest_path)
    )
    require(
        summary.get("schema") == "transport-report-v1"
        and manifest.get("schema") == "transport-report-manifest-v1"
        and manifest.get("status") == "complete",
        "Completed report export required",
    )
    fixture = summary.get("test_fixture")
    require(
        type(fixture) is bool
        and (fixture is False or allow_fixture)
        and manifest.get("test_fixture") is fixture
        and summary.get("human_review_complete") is False
        and manifest.get("human_review_complete") is False
        and summary.get("research_status") == "prospectively_fixed_agent_audited_exploratory",
        "Public deck requires real exploratory human-incomplete results",
    )
    require(
        manifest.get("output_sha256", {}).get("summary.json") == digest(summary_path),
        "Report summary hash mismatch",
    )
    require(
        manifest.get("reporter_sha256") == digest(REPORTER)
        and manifest.get("new_model_calls") == manifest.get("classifier_fits") == 0,
        "Report producer identity differs",
    )
    inputs = manifest.get("input_sha256")
    require(
        isinstance(inputs, dict)
        and len([p for p in inputs if str(p).replace("\\", "/").endswith("/audit_receipt.json")])
        == 2
        and all(
            isinstance(sha, str)
            and len(sha) == 64
            and all(char in "0123456789abcdef" for char in sha)
            for sha in inputs.values()
        ),
        "Report must bind both independent audits",
    )
    require(
        summary.get("contexts") == 48
        and summary.get("shared_test_contexts_across_checkpoints") is True
        and summary.get("counts")
        == {
            "latent_cohort_forwards": 29952,
            "fresh_prose_generations": 3072,
            "old_AB_qualification_generations": 512,
            "excluded_engineering_prefills": 2,
        },
        "Wrong completed cohort inventory",
    )
    require(set(summary.get("models", {})) == set(MODELS), "Both checkpoints required")
    for key, model in summary["models"].items():
        require(set(model["hard"]) == set(FORMATS), "Need all three format controls")
        for renderer in FORMATS:
            require(set(model["hard"][renderer]) == set(ARMS), "All fixed arms must remain present")
            for arm in ARMS:
                value = model["hard"][renderer][arm]
                if renderer == "C" and arm == "Offset_AB_only":
                    require(value is None, "No C offset was defined")
                else:
                    validate_metric(value)
        validate_contrast(
            model["comparisons"]["C_Mixed_minus_A512"],
            model["hard"]["C"]["Mixed512"],
            model["hard"]["C"]["A512"],
            role="primary" if key == "llama" else "named_secondary_checkpoint",
        )
        validate_contrast(
            model["source_A_Mixed_minus_A512"],
            model["hard"]["A"]["Mixed512"],
            model["hard"]["A"]["A512"],
        )
        for renderer in FORMATS:
            for condition in ("correction_easy", "one_step", "asserted"):
                validate_metric(
                    model["Mixed512_controls"][renderer + "/" + condition],
                    rows=384 if condition == "asserted" else 1536,
                    quartets=0 if condition == "asserted" else 384,
                )
    prose = summary["prose"]
    require(prose.get("shared_prose_baselines") == 1, "Use one shared prose comparator")
    validate_qualification(prose)
    for renderer in ("B", "C"):
        value = prose["baseline"][renderer]["aggregate"]
        validate_metric(value)
        invalid = count(value["invalid"], 1536)
        require(
            value["correct"] <= 1536 - invalid
            and count(value["all_four_correct"], 1536) <= 1536 - invalid,
            "Invalid prose outputs cannot count correct",
        )
        close(value["invalid_rate"], invalid / 1536)
    return summary, {
        "summary": {"path": str(summary_path), "sha256": digest(summary_path)},
        "manifest": {"path": str(manifest_path), "sha256": digest(manifest_path)},
    }


@lru_cache(maxsize=1)
def layout():
    spec = importlib.util.spec_from_file_location("transport_progress_style", RENDERER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def slides(summary, bindings):
    style = layout()
    fixture = summary["test_fixture"]
    status = (
        "SOFTWARE FIXTURE - NOT RESEARCH"
        if fixture
        else "AGENT-AUDITED EXPLORATORY / HUMAN REVIEW INCOMPLETE"
    )
    provenance = "\n\nExact reporting inputs (no new inference or metric analysis):\n" + json.dumps(
        bindings, indent=2
    )

    def footer(slide, number):
        slide.line(0.65, 6.92, 12.68, 6.92, "#C3D0D2")
        footer_color = "#B7CBCF" if slide.background == style.NAVY else style.MUTED
        slide.text("PROGRESS 02 | " + status, 0.65, 7.08, 11.1, 8.3, footer_color)
        slide.text(f"{number} / 4", 11.98, 7.08, 0.7, 9, footer_color)
        if fixture:
            slide.rect(0.65, 6.51, 12.03, 0.28, style.GOLD)
            slide.text(status, 0.83, 6.54, 11.6, 10, style.INK, True, max_height=0.22)

    def header(label, title, number):
        slide = style.Slide()
        slide.text("KING'S COLLEGE LONDON / 6CCSAPRJ", 0.65, 0.35, 12, 10, style.MUTED, True)
        slide.text(label, 0.65, 0.84, 12, 11, style.TEAL, True)
        slide.text(title, 0.65, 1.2, 12.03, 27, style.INK, True, max_height=0.66)
        footer(slide, number)
        return slide

    title = style.Slide(style.NAVY)
    title.text("KING'S COLLEGE LONDON / 6CCSAPRJ", 0.7, 0.42, 12, 10, "#B7CBCF", True)
    title.text("PROGRESS 2 | FRESH-CONTEXT FORMAT TRANSFER", 0.7, 1.02, 12, 12, style.GOLD, True)
    title.text(
        "Latent Probes and\nListener Beliefs", 0.7, 1.78, 11.6, 40, style.WHITE, True, leading=1.12
    )
    title.text(
        "Testing whether frozen readouts of sender-attributed reader beliefs\ntransfer to fresh contexts and a withheld prompt format.",
        0.73,
        3.65,
        11.55,
        22,
        "#DFE9E9",
        max_height=1.05,
    )
    title.text("Aditya Ranjan", 0.73, 5.35, 11, 23, style.WHITE, True)
    title.text("Individual Project | completed audited main study", 0.73, 5.95, 11.5, 16, "#DFE9E9")
    footer(title, 1)
    title.notes = (
        "The target is a fictional sender's attribution of a reader's location belief after an explicit question. The LLM weights and probe instruments stayed frozen. This is an instrument reliability study, not demonstrated spontaneous anticipation or natural-deception monitoring. Human semantic review is incomplete."
        + provenance
    )

    progress = header(
        "CURRENT STATE / SINCE THE LAST MEETING",
        "Completed test: withheld format C",
        2,
    )
    for text, x, width in (
        ("Hard correction", 0.85, 2.4),
        ("A512 / C", 3.25, 2.0),
        ("Mixed512 / C", 5.45, 2.0),
        ("Paired change / 95% interval", 7.65, 4.7),
    ):
        progress.text(text, x, 2.12, width, 15, style.TEAL, True)
    for index, key in enumerate(MODELS):
        y = 2.73 + 0.94 * index
        model = summary["models"][key]
        value = model["comparisons"]["C_Mixed_minus_A512"]
        low, high = value["conditional_percentile_interval_95"]
        progress.rect(0.72, y - 0.13, 11.9, 0.75, style.PALE)
        progress.text(
            "Llama (primary)" if key == "llama" else "Qwen (secondary)",
            0.9,
            y,
            2.25,
            17,
            style.TEAL,
            True,
        )
        for x, arm in ((3.25, "A512"), (5.45, "Mixed512")):
            metric = model["hard"]["C"][arm]
            progress.text(
                f"{metric['complete_quartets']}/384", x, y - 0.03, 2.0, 24, style.INK, True
            )
        progress.text(
            f"{100 * value['difference']:+.2f} pp\n[{100 * low:+.2f}, {100 * high:+.2f}] pp",
            7.8,
            y - 0.03,
            4.2,
            17,
            style.INK,
            True,
            max_height=0.62,
        )
    b_counts = {
        key: summary["models"][key]["hard"]["B"]["Mixed512"]["complete_quartets"] for key in MODELS
    }
    c_counts = {
        key: summary["models"][key]["hard"]["C"]["Mixed512"]["complete_quartets"] for key in MODELS
    }
    progress.text(
        f"Mixed B → C panels: Llama {b_counts['llama']} → {c_counts['llama']}; "
        f"Qwen {b_counts['qwen']} → {c_counts['qwen']} (of 384).",
        0.85,
        4.43,
        11.7,
        15,
        style.TEAL,
        True,
        max_height=0.31,
    )
    progress.text(
        "29,952 latent forwards + 3,072 fresh text generations completed.",
        0.85,
        4.9,
        11.7,
        17,
        style.INK,
        True,
        max_height=0.32,
    )
    progress.text(
        "512 old A/B text-qualification calls; both independent audits passed.",
        0.85,
        5.36,
        11.7,
        16,
        style.INK,
        max_height=0.32,
    )
    progress.text(
        "48 contexts shared by both checkpoints; 10,000 paired context draws.",
        0.85,
        5.83,
        11.7,
        15,
        style.MUTED,
        max_height=0.3,
    )
    progress.text(
        "A complete panel requires all four linked reading-record judgments correct.",
        0.85,
        6.18,
        11.7,
        13,
        style.MUTED,
        max_height=0.28,
    )
    progress.notes = (
        "C was withheld from probe fitting. A512 and Mixed512 are the previously frozen instruments; no fresh site, scaler, coefficient, threshold or prompt selection was fitted on C. The fixed primary is Llama Mixed512 minus A512 on C hard quartets; Qwen is a named secondary checkpoint. Read absolute complete-panel rates alongside the paired contrast: a positive difference alone does not establish practical reliability. The displayed B-to-C counts describe the same Mixed512 instrument on the same context bank, not a new primary test. The 95% intervals resample 48 paired authored contexts and condition on the frozen fits, templates and bank. They exclude fitting/selection uncertainty. Both checkpoints share the contexts, so there are not 96 independent test contexts.\n\nAll fixed hard counts:\n"
        + json.dumps({key: summary["models"][key]["hard"] for key in MODELS}, indent=2)
        + provenance
    )

    barriers = header("CURRENT BARRIERS", "Validity, text qualification and transfer limits", 3)
    qualification = summary["prose"]["qualification"]
    text = {
        renderer: summary["prose"]["baseline"][renderer]["aggregate"] for renderer in ("B", "C")
    }
    source = {key: summary["models"][key]["source_A_Mixed_minus_A512"] for key in MODELS}

    def source_line(key, label):
        value = source[key]
        low, high = value["conditional_percentile_interval_95"]
        return (
            f"{label} Mixed - A512: {100 * value['difference']:+.2f} pp; "
            f"95% CI [{100 * low:+.2f}, {100 * high:+.2f}] pp."
        )

    control = {
        key: " / ".join(
            str(
                summary["models"][key]["Mixed512_controls"][renderer + "/one_step"][
                    "complete_quartets"
                ]
            )
            for renderer in FORMATS
        )
        for key in MODELS
    }
    issues = (
        (
            "Text comparator",
            ("QUALIFIED" if qualification["qualified"] else "UNQUALIFIED")
            + f" ({qualification['selected_candidate']}): B {text['B']['complete_quartets']}/384; C {text['C']['complete_quartets']}/384.\nInvalids: B {text['B']['invalid']}/1,536; C {text['C']['invalid']}/1,536. Qualification used old A/B only.",
        ),
        (
            "Human validation",
            "Human semantic review is incomplete. Four factor labels + a supplied rule\nmeasure supervised accessibility; natural deception remains untested.",
        ),
        (
            "Source A change",
            source_line("llama", "Llama") + "\n" + source_line("qwen", "Qwen"),
        ),
        (
            "Control transfer",
            f"One-step panels (A / B / C): Llama {control['llama']} out of 384 each;\nQwen {control['qwen']} out of 384 each. Outside correction-trained construct.",
        ),
    )
    for index, (label, body) in enumerate(issues):
        y = 2.05 + 1.03 * index
        if index % 2 == 0:
            barriers.rect(0.7, y - 0.08, 11.95, 0.94, style.PALE)
        barriers.text(label, 0.9, y + 0.08, 2.0, 17, style.TEAL, True, max_height=0.65)
        barriers.text(body, 3.05, y + 0.03, 9.25, 15, style.INK, max_height=0.82)
    barriers.text(
        "NF4 results; shared rules/templates constrain generalisation. No causal or spontaneous-belief claim.",
        0.85,
        6.28,
        11.7,
        12,
        style.MUTED,
        max_height=0.26,
    )
    barriers.notes = (
        "Agent semantic agreement is not human acceptance. Text qualification is determined on old A/B only; a failed gate remains failed and prevents a claim of superiority over a qualified neural monitor. All invalid/capped outputs stay in full denominators, not predicted class zero. Source changes are signed and shown for both checkpoints regardless of direction. One-step/asserted controls are outside the correction-trained factor construct. No BF16 replication or causal activation experiment is reported.\n\nQualification and retained control counts:\n"
        + json.dumps(
            {
                "qualification": qualification,
                "one_step": {key: summary["models"][key]["Mixed512_controls"] for key in MODELS},
                "source_A": {
                    key: summary["models"][key]["source_A_Mixed_minus_A512"] for key in MODELS
                },
            },
            indent=2,
        )
        + provenance
    )

    next_steps = header(
        "NEXT STEPS / LINK TO THE OVERALL PLAN",
        "Validate the claim, then design the next confirmation",
        4,
    )
    plans = (
        (
            "01",
            "Human review + supervisor scope",
            "Audit chronology and attribution with a human. Agree with Hanqi whether the core claim is probe robustness or deception monitoring.",
        ),
        (
            "02",
            "Stronger text baseline, prospectively",
            "Freeze a qualified text protocol and fresh evaluation data before collecting outcomes; preserve this study and its qualification result.",
        ),
        (
            "03",
            "BF16 on CREATE (proposed)",
            "Request a same-hardware NF4/BF16 replication with frozen maps, fits and endpoints. This precision test has not been performed.",
        ),
    )
    for index, (label, heading, body) in enumerate(plans):
        y = 2.04 + index * 1.2
        next_steps.text(label, 0.8, y, 0.6, 23, style.TEAL, True)
        next_steps.text(heading, 1.6, y, 10.6, 21, style.INK, True, max_height=0.4)
        next_steps.text(body, 1.6, y + 0.46, 10.6, 16, style.MUTED, max_height=0.65)
    next_steps.rect(0.75, 5.97, 11.8, 0.4, style.PALE)
    next_steps.text(
        "PLAN: audited test complete > human validation + scoped BSPR > prospective replication",
        0.95,
        6.04,
        11.35,
        12,
        style.TEAL,
        True,
        max_height=0.26,
    )
    next_steps.notes = (
        "The controlled main study and reproducibility milestone are complete. Human semantic acceptance, a qualified stronger text comparison, supervisor scope agreement and the final scientific argument remain outstanding. Preserve nulls, source changes, qualification failures and per-context controls in BSPR/dissertation reporting. Later review cannot retroactively make exposed data unseen. Freeze any new text protocol and fresh evaluation data prospectively. CREATE BF16 is a separately proposed precision check, not a completed experiment or evidence of spontaneous anticipation. There is no publication, marking or admission guarantee."
        + provenance
    )
    return [title, progress, barriers, next_steps]


def build(summary_path, manifest_path, output, *, template=None, allow_fixture=False):
    output, template = Path(output).resolve(), Path(template or TEMPLATE).resolve()
    require(not output.exists(), "Preserve earlier slide exports")
    summary, bindings = load_sources(summary_path, manifest_path, allow_fixture=allow_fixture)
    sources = {
        str(path): digest(path) for path in (Path(__file__).resolve(), RENDERER, REPORTER, template)
    }
    models = slides(summary, bindings)
    require(len(models) == 4, "Exactly four slides required")
    stem = (
        "SOFTWARE-FIXTURE-ONLY" if summary["test_fixture"] else "Progress-2-fresh-context-transport"
    )
    with tempfile.TemporaryDirectory(prefix="transport-progress2-") as temporary:
        temporary = Path(temporary)
        pptx, pdf = temporary / (stem + ".pptx"), temporary / (stem + ".pdf")
        layout()._write_deck(template, pptx, pdf, models, PROJECT)
        require(
            all(digest(path) == sha for path, sha in sources.items()),
            "Builder/renderer/template source changed during rendering",
        )
        require(
            all(digest(binding["path"]) == binding["sha256"] for binding in bindings.values()),
            "Report input changed during rendering",
        )
        output.mkdir(parents=True, exist_ok=False)
        for path in (pptx, pdf):
            (output / path.name).write_bytes(path.read_bytes())
        notes = "# Progress 2 speaker notes\n\n" + "\n\n".join(
            f"## Slide {i}\n\n{model.notes}" for i, model in enumerate(models, 1)
        )
        if summary["test_fixture"]:
            notes = "SOFTWARE FIXTURE - NOT RESEARCH\n\n" + notes
        (output / "speaker-notes.md").write_text(notes + "\n", encoding="utf-8")
    receipt = {
        "schema": "transport-progress2-receipt-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "slides": 4,
        "test_fixture": summary["test_fixture"],
        "human_review_complete": False,
        "model_calls": 0,
        "classifier_fits": 0,
        "analysis_performed": False,
        "inputs": bindings,
        "source_sha256": sources,
        "pdf_renderer": "ReportLab vector text/shapes with unchanged editable PPTX geometry",
        "outputs": {path.name: digest(path) for path in sorted(output.iterdir())},
    }
    (output / "source-receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--template", type=Path)
    args = parser.parse_args(argv)
    result = build(args.summary, args.manifest, args.output, template=args.template)
    print(json.dumps({"slides": result["slides"], "output": str(args.output)}))
    return result


if __name__ == "__main__":
    main()
