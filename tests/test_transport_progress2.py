"""Four-slide exports from synthetic schema fixtures; no model outcomes read."""

import copy
import importlib.util
import json
import re
import shutil
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "transport_progress2_tests", ROOT / "scripts/build_transport_progress2.py"
)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=True) + "\n", encoding="utf-8")


def metric(panels, *, asserted=False):
    rows = 384 if asserted else 1536
    rate = panels / 8
    return {
        "rows": rows,
        "correct": int(rows * rate),
        "row_accuracy": rate,
        "quartets": 0 if asserted else 384,
        "complete_quartets": 0 if asserted else panels * 48,
        "quartet_accuracy": None if asserted else rate,
        "class_recalls": {"0": rate, "1": rate},
    }


def contrast(left, right, *, role="named_diagnostic"):
    a, b = left / 8, right / 8
    return {
        "contexts": 48,
        "hard_quartets_per_condition": 384,
        "bootstrap_draws": 10000,
        "bootstrap_seed": 20261129,
        "left_accuracy": a,
        "right_accuracy": b,
        "difference": a - b,
        "conditional_percentile_interval_95": [a - b - 0.05, a - b + 0.05],
        "role": role,
        "groups": [
            {"group_id": f"transport_{i:02d}", "left": a, "right": b, "difference": a - b}
            for i in range(48)
        ],
    }


def metadata(*, fixture=False):
    models = {}
    for key in ("llama", "qwen"):
        rates = {
            "A": {
                "A512": 6 if key == "llama" else 7,
                "Mixed512": 5,
                "Ahalf256": 4,
                "Offset_AB_only": 4,
            },
            "B": {"A512": 1, "Mixed512": 4, "Ahalf256": 2, "Offset_AB_only": 2},
            "C": {
                "A512": 2 if key == "llama" else 1,
                "Mixed512": 4 if key == "llama" else 3,
                "Ahalf256": 2,
            },
        }
        models[key] = {
            "hard": {
                fmt: {
                    arm: metric(rates[fmt][arm]) if arm in rates[fmt] else None
                    for arm in builder.ARMS
                }
                for fmt in builder.FORMATS
            },
            "comparisons": {
                "C_Mixed_minus_A512": contrast(
                    rates["C"]["Mixed512"],
                    rates["C"]["A512"],
                    role="primary" if key == "llama" else "named_secondary_checkpoint",
                )
            },
            "source_A_Mixed_minus_A512": contrast(5, rates["A"]["A512"]),
            "Mixed512_controls": {
                fmt + "/" + condition: metric(
                    2 if key == "llama" else 1, asserted=condition == "asserted"
                )
                for fmt in builder.FORMATS
                for condition in ("correction_easy", "one_step", "asserted")
            },
        }
    qualification = {}
    for candidate in ("R0", "R1"):
        count = 96 if candidate == "R0" else 112
        complete = 8 if candidate == "R0" else 16
        qualification[candidate] = {
            "invalid": 0,
            "invalid_rate": 0,
            "passed_gate": False,
            "formats": {
                fmt: {
                    "rows": 128,
                    "quartets": 32,
                    "factor_correct": [count] * 4,
                    "factor_accuracy": [count / 128] * 4,
                    "all_four_correct": 64 if candidate == "R0" else 96,
                    "all_four_rate": 0.5 if candidate == "R0" else 0.75,
                    "complete_quartets": complete,
                    "quartet_rate": complete / 32,
                }
                for fmt in ("A", "B")
            },
        }
    baseline = {}
    for fmt, invalid in (("B", 32), ("C", 64)):
        value = metric(2)
        value.update(invalid=invalid, invalid_rate=invalid / 1536, all_four_correct=256)
        baseline[fmt] = {"aggregate": value}
    return {
        "schema": "transport-report-v1",
        "test_fixture": fixture,
        "human_review_complete": False,
        "research_status": "prospectively_fixed_agent_audited_exploratory",
        "contexts": 48,
        "shared_test_contexts_across_checkpoints": True,
        "counts": {
            "latent_cohort_forwards": 29952,
            "fresh_prose_generations": 3072,
            "old_AB_qualification_generations": 512,
            "excluded_engineering_prefills": 2,
        },
        "models": models,
        "prose": {
            "shared_prose_baselines": 1,
            "qualification": {
                "selected_candidate": "R1",
                "qualified": False,
                "qualification_metrics": qualification,
            },
            "baseline": baseline,
        },
    }


def saved(directory, value=None):
    value = copy.deepcopy(value or metadata())
    summary, manifest = directory / "summary.json", directory / "manifest.json"
    write(summary, value)
    write(
        manifest,
        {
            "schema": "transport-report-manifest-v1",
            "status": "complete",
            "test_fixture": value["test_fixture"],
            "human_review_complete": False,
            "new_model_calls": 0,
            "classifier_fits": 0,
            "reporter_sha256": builder.digest(builder.REPORTER),
            "output_sha256": {"summary.json": builder.digest(summary)},
            "input_sha256": {
                "/unavailable/native/latent-audit/audit_receipt.json": "a" * 64,
                "/unavailable/native/prose-audit/audit_receipt.json": "b" * 64,
            },
        },
    )
    return summary, manifest


def test_completed_report_loads_without_native_paths_and_survives_relocation(tmp_path):
    original = saved(tmp_path / "original")
    summary, bindings = builder.load_sources(*original)
    assert summary["prose"]["qualification"]["qualified"] is False
    relocated = tmp_path / "elsewhere"
    relocated.mkdir()
    for path in original:
        shutil.copyfile(path, relocated / path.name)
    assert (
        builder.load_sources(relocated / "summary.json", relocated / "manifest.json")[0] == summary
    )
    assert set(bindings) == {"summary", "manifest"}


@pytest.mark.parametrize(
    "mutation",
    ["incomplete_report", "summary_bytes", "producer_hash", "missing_audit", "public_fixture"],
)
def test_hash_and_report_provenance_gates_fail_before_output(tmp_path, mutation):
    sources = saved(tmp_path / "inputs", metadata(fixture=mutation == "public_fixture"))
    manifest = json.loads(sources[1].read_text(encoding="utf-8"))
    if mutation == "incomplete_report":
        manifest["status"] = "running"
    elif mutation == "summary_bytes":
        sources[0].write_bytes(sources[0].read_bytes() + b" ")
    elif mutation == "producer_hash":
        manifest["reporter_sha256"] = "0" * 64
    elif mutation == "missing_audit":
        manifest["input_sha256"].pop(next(iter(manifest["input_sha256"])))
    write(sources[1], manifest)
    output = tmp_path / "deck"
    with pytest.raises(ValueError):
        builder.build(*sources, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "mutation",
    [
        "denominator",
        "count",
        "interval",
        "difference",
        "role",
        "contexts",
        "invent_offset",
        "upgrade_gate",
        "change_selection",
        "invalid_correct",
        "nan",
    ],
)
def test_rehashed_but_inconsistent_or_inflated_scientific_numbers_are_refused(tmp_path, mutation):
    value = metadata()
    model = value["models"]["llama"]
    if mutation == "denominator":
        model["hard"]["C"]["Mixed512"]["quartets"] = 192
    elif mutation == "count":
        model["hard"]["C"]["Mixed512"]["complete_quartets"] += 1
    elif mutation == "interval":
        model["comparisons"]["C_Mixed_minus_A512"]["conditional_percentile_interval_95"] = [
            0.5,
            -0.5,
        ]
    elif mutation == "difference":
        model["comparisons"]["C_Mixed_minus_A512"]["difference"] = 0.99
    elif mutation == "role":
        model["comparisons"]["C_Mixed_minus_A512"]["role"] = "secondary"
    elif mutation == "contexts":
        model["comparisons"]["C_Mixed_minus_A512"]["groups"].pop()
    elif mutation == "invent_offset":
        model["hard"]["C"]["Offset_AB_only"] = metric(6)
    elif mutation == "upgrade_gate":
        value["prose"]["qualification"]["qualified"] = True
    elif mutation == "change_selection":
        value["prose"]["qualification"]["selected_candidate"] = "R0"
    elif mutation == "invalid_correct":
        value["prose"]["baseline"]["C"]["aggregate"]["all_four_correct"] = 1536
    else:
        model["comparisons"]["C_Mixed_minus_A512"]["difference"] = float("nan")
    with pytest.raises(ValueError):
        builder.load_sources(*saved(tmp_path, value))


def test_exact_four_slide_content_keeps_failure_both_sources_and_all_controls(tmp_path):
    pytest.importorskip("pptx")
    pytest.importorskip("reportlab")
    summary, bindings = builder.load_sources(
        *saved(tmp_path, metadata(fixture=True)), allow_fixture=True
    )
    slides = builder.slides(summary, bindings)
    assert len(slides) == 4
    strings = [
        "\n".join("\n".join(obj[1]) for obj in slide.objects if obj[0] == "text")
        for slide in slides
    ]
    assert "Aditya Ranjan" in strings[0] and "Listener Beliefs" in strings[0]
    assert "192/384" in strings[1] and "144/384" in strings[1]
    assert "+25.00 pp" in strings[1] and "29,952" in strings[1]
    assert "Mixed B → C panels: Llama 192 → 192; Qwen 192 → 144 (of 384)." in strings[1]
    assert "UNQUALIFIED" in strings[2] and "32/1,536" in strings[2] and "64/1,536" in strings[2]
    assert "-12.50 pp" in strings[2] and "-25.00 pp" in strings[2]
    assert "95% CI [-17.50, -7.50] pp" in strings[2]
    assert "95% CI [-30.00, -20.00] pp" in strings[2]
    assert "96 / 96 / 96" in strings[2] and "48 / 48 / 48" in strings[2]
    assert "BF16 on CREATE (proposed)" in strings[3] and "has not been performed" in strings[3]
    assert "audited test complete" in strings[3]
    assert "positive difference alone does not establish practical reliability" in slides[1].notes
    assert all("SOFTWARE FIXTURE" in text for text in strings)


def test_actual_editable_pptx_and_vector_pdf_have_four_slides_and_hash_receipt(tmp_path):
    pytest.importorskip("pptx")
    pytest.importorskip("reportlab")
    summary, manifest = saved(tmp_path / "inputs", metadata(fixture=True))
    output = tmp_path / "deck"
    receipt = builder.build(summary, manifest, output, allow_fixture=True)
    assert receipt["slides"] == 4 and receipt["test_fixture"] is True
    assert receipt["model_calls"] == receipt["classifier_fits"] == 0
    assert receipt["analysis_performed"] is False
    with zipfile.ZipFile(output / "SOFTWARE-FIXTURE-ONLY.pptx") as archive:
        names = sorted(
            name
            for name in archive.namelist()
            if re.fullmatch(r"ppt/slides/slide[0-9]+\.xml", name)
        )
        assert len(names) == 4
        text = " ".join(
            node.text or ""
            for name in names
            for node in ElementTree.fromstring(archive.read(name)).iter(
                "{http://schemas.openxmlformats.org/drawingml/2006/main}t"
            )
        )
        assert "UNQUALIFIED" in text and "Aditya Ranjan" in text
        assert "-12.50 pp" in text and "-25.00 pp" in text
    pdf = (output / "SOFTWARE-FIXTURE-ONLY.pdf").read_bytes()
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) == 4
    assert b"/Subtype /Image" not in pdf
    assert all(builder.digest(output / name) == sha for name, sha in receipt["outputs"].items())
    assert "SOFTWARE FIXTURE" in (output / "speaker-notes.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Preserve earlier"):
        builder.build(summary, manifest, output, allow_fixture=True)


def test_positive_source_changes_keep_outcome_neutral_slide_wording(tmp_path):
    pytest.importorskip("pptx")
    pytest.importorskip("reportlab")
    value = metadata(fixture=True)
    for model in value["models"].values():
        model["hard"]["A"]["Mixed512"] = metric(7)
        model["hard"]["A"]["A512"] = metric(5)
        model["source_A_Mixed_minus_A512"] = contrast(7, 5)
    summary, bindings = builder.load_sources(*saved(tmp_path, value), allow_fixture=True)
    slides = builder.slides(summary, bindings)
    text = "\n".join(
        "\n".join(obj[1]) for slide in slides for obj in slide.objects if obj[0] == "text"
    )
    notes = "\n".join(slide.notes for slide in slides)
    assert "Source A change" in text and text.count("+25.00 pp") >= 2
    assert "95% CI [+20.00, +30.00] pp" in text
    assert "Source trade-off" not in text and "source costs" not in notes
    assert "withheld prompt format" in text and "unseen prompt format" not in text
    assert "Completed test: withheld format C" in text


def test_public_cli_has_no_fixture_escape_hatch():
    with pytest.raises(SystemExit):
        builder.main(["--summary", "s", "--manifest", "m", "--output", "o", "--allow-fixture"])
