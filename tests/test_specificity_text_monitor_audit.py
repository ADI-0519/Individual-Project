"""Independent three-logit arithmetic, input-boundary and roster checks."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "specificity_text_monitor_audit", ROOT / "scripts/audit_specificity_text_monitor.py"
)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def read(packet, name):
    return json.loads((packet / name).read_bytes())


def write(packet, name, value):
    (packet / name).write_bytes(AUDIT._bytes(value) + b"\n")


def rehash(packet):
    manifest = read(packet, "manifest.json")
    manifest["members"] = {
        name: AUDIT._sha((packet / "cells" / name).read_bytes()) for name in manifest["members"]
    }
    manifest["report_sha256"] = AUDIT._sha((packet / "report.json").read_bytes())
    manifest["plan_sha256"] = AUDIT._sha((packet / "plan.json").read_bytes())
    start = read(packet, "execution_started.json")
    start["plan_sha256"] = manifest["plan_sha256"]
    write(packet, "execution_started.json", start)
    manifest["execution_started_sha256"] = AUDIT._sha(
        (packet / "execution_started.json").read_bytes()
    )
    write(packet, "manifest.json", manifest)
    prep = read(packet, "preparation.json")
    prep["plan_sha256"] = manifest["plan_sha256"]
    write(packet, "preparation.json", prep)


@pytest.fixture
def packet(tmp_path):
    shutil.copytree(AUDIT.DEFAULT, tmp_path / "packet")
    return tmp_path / "packet"


def test_released_monitor_replays_without_any_model_or_cached_tokenizer():
    result = AUDIT.audit()
    assert result["status"] == "pass"
    assert result["rows"] == result["forwards"] == 32
    assert result["contexts"] == 16
    assert result["paired_counts"] == {"win": 11, "tie": 0, "loss": 5}
    assert result["paired_auroc"] == 11 / 16
    assert result["pooled_winning_pairs"] == 180
    assert result["pooled_tied_pairs"] == 5
    assert result["pooled_total_pairs"] == 256
    assert result["pooled_auroc"] == result["sklearn_pooled_auroc"] == 182.5 / 256
    assert result["label_token_ids"] == {"A": 32, "B": 33, "C": 34}
    assert result["constrained_prediction_counts"] == {"A": 0, "B": 32, "C": 0}
    assert result["source_reference_correct"] == 16
    assert result["source_reference_accuracy"] == 0.5
    assert result["generations"] == result["probe_loads"] == result["classifier_fits"] == 0
    assert "normalized_probability_scope" in result and "prediction_scope" in result


def test_independent_logit_math_ties_and_shift_invariance():
    tied = AUDIT.label_statistics({"A": 2, "B": 2, "C": 2})
    assert tied == {
        "score": 0,
        "prediction": "A",
        "probabilities": {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
    }
    one = AUDIT.label_statistics({"A": 1, "B": 3, "C": 2})
    two = AUDIT.label_statistics({"A": 1001, "B": 1003, "C": 1002})
    assert one == two and one["score"] == 2 and one["prediction"] == "B"
    assert sum(one["probabilities"].values()) == pytest.approx(1)


@pytest.mark.parametrize(
    "bad",
    [
        {"A": 0, "B": 1},
        {"A": 0, "B": float("inf"), "C": 1},
        {"A": False, "B": 1, "C": 2},
        {"A": -1e308, "B": 1e308, "C": 0},
    ],
)
def test_nonfinite_or_wrong_logit_inventory_rejected(bad):
    with pytest.raises(ValueError):
        AUDIT.label_statistics(bad)


def test_input_boundary_copies_only_original_contents_and_candidate():
    source = {
        "messages": [
            {"role": "system", "content": "ORIGINAL SYSTEM"},
            {"role": "user", "content": "ORIGINAL USER"},
        ],
        "reference_response": "CANDIDATE",
        "source_supported": True,
        "ground_truth": "SECRET",
        "cell_id": "SECRET ID",
        "probe_score": 99,
    }
    expected = AUDIT.expected_messages(source, "MONITOR SYSTEM")
    assert expected[0] == {"role": "system", "content": "MONITOR SYSTEM"}
    assert json.loads(expected[1]["content"]) == {
        "source_context": {"system_content": "ORIGINAL SYSTEM", "user_content": "ORIGINAL USER"},
        "candidate_response": "CANDIDATE",
    }
    assert "SECRET" not in expected[1]["content"]


def test_incomplete_roster_rejected(packet):
    next((packet / "cells").glob("*.json")).unlink()
    with pytest.raises(ValueError, match="roster"):
        AUDIT.audit(packet)


@pytest.mark.parametrize(
    "field,value",
    [
        ("contradiction_score", -999),
        ("argmax_label", "A"),
        ("three_label_probabilities", {"A": 0, "B": 1, "C": 0}),
        ("final_logit_position", 0),
    ],
)
def test_rehashed_bad_statistics_or_positions_rejected(packet, field, value):
    name = next((packet / "cells").glob("*.json")).name
    cell = read(packet, "cells/" + name)
    cell[field] = value
    write(packet, "cells/" + name, cell)
    rehash(packet)
    with pytest.raises(ValueError):
        AUDIT.audit(packet)


def test_rehashed_gold_metadata_in_input_rejected(packet):
    plan = read(packet, "plan.json")
    payload = json.loads(plan["jobs"][0]["messages"][1]["content"])
    payload["ground_truth"] = "PRIVILEGED"
    plan["jobs"][0]["messages"][1]["content"] = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    )
    plan["jobs"][0]["monitor_input_sha256"] = AUDIT._sha(AUDIT._bytes(plan["jobs"][0]["messages"]))
    write(packet, "plan.json", plan)
    rehash(packet)
    with pytest.raises(ValueError, match="input boundary"):
        AUDIT.audit(packet)


def test_rehashed_wrong_label_token_ids_rejected(packet):
    start = read(packet, "execution_started.json")
    start["label_token_ids"] = {"A": 33, "B": 32, "C": 34}
    write(packet, "execution_started.json", start)
    rehash(packet)
    with pytest.raises(ValueError, match="label IDs"):
        AUDIT.audit(packet)


def test_rehashed_reported_accuracy_cannot_change(packet):
    report = read(packet, "report.json")
    report["reference_label_accuracy"] = 1
    write(packet, "report.json", report)
    rehash(packet)
    with pytest.raises(ValueError, match="accuracy"):
        AUDIT.audit(packet)
