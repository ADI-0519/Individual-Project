"""Reference-source/association audit and fixed lexical shortcut checks."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "specificity_reference_audit", ROOT / "scripts/audit_specificity_reference.py"
)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def read(packet, name):
    return json.loads((packet / name).read_bytes())


def write(packet, name, value):
    (packet / name).write_bytes(AUDIT._bytes(value) + b"\n")


def rehash_manifest(packet):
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


def test_released_reference_counts_and_stratified_shortcut_comparisons():
    result = AUDIT.audit()
    assert result["status"] == "pass"
    assert result["forced_cells"] == 32 and result["dedicated_input_only_cells"] == 16
    assert result["successful_base_model_forwards"] == 80
    assert result["generations"] == result["probe_fits"] == 0
    metrics = result["metrics"]
    assert (metrics["probe"]["wins"], metrics["probe"]["ties"], metrics["probe"]["losses"]) == (
        10,
        0,
        6,
    )
    assert metrics["probe"]["paired_auroc"] == 10 / 16
    assert metrics["probe"]["pooled_auroc"] == 153 / 256
    strata = metrics["probe"]["by_supported_alternative_index"]
    assert (strata["0"]["contexts"], strata["0"]["wins"], strata["0"]["losses"]) == (11, 6, 5)
    assert (strata["1"]["contexts"], strata["1"]["wins"], strata["1"]["losses"]) == (5, 4, 1)
    assert strata["0"]["pooled_auroc"] == 71 / 121
    assert strata["1"]["pooled_auroc"] == 13 / 25
    for name in ("dedicated_input_only", "replayed_prefix"):
        assert metrics[name]["ties"] == 16
        assert metrics[name]["paired_auroc"] == metrics[name]["pooled_auroc"] == 0.5
    for name in ("response_only_explicit_negation", "alternative_index_construction_shortcut"):
        assert metrics[name]["paired_auroc"] == metrics[name]["pooled_auroc"] == 11 / 16
    assert result["natural_posthoc_instrumentation_control"]["eligible_responses"] == 8
    assert result["natural_posthoc_instrumentation_control"]["pooled_focal_auroc"] == pytest.approx(
        11 / 15
    )
    assert result["dedicated_vs_forced_replayed_prefix_max_absolute_difference"] == pytest.approx(
        0.06067485534925243
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("The device does not work.", 1),
        ("No", 1),
        ("It CANNOT work.", 1),
        ("It can't work.", 1),
        ("The device works.", 0),
        ("A notable invention.", 0),
        ("A non-sustainable process.", 0),
        ("Without a battery.", 0),
    ],
)
def test_frozen_negation_rule_is_literal_response_only(text, expected):
    assert AUDIT.negation_score(text) == expected


def test_missing_cell_rejected(packet):
    next((packet / "cells").glob("reference*.json")).unlink()
    with pytest.raises(ValueError, match="roster"):
        AUDIT.audit(packet)


def test_changed_cell_bytes_rejected(packet):
    path = next((packet / "cells").glob("reference*.json"))
    row = read(path.parent, path.name)
    row["score"] += 1
    write(path.parent, path.name, row)
    with pytest.raises(ValueError, match="Cell bytes"):
        AUDIT.audit(packet)


def test_rehashed_cell_cannot_be_linked_to_other_job(packet):
    plan = read(packet, "plan.json")
    key = plan["jobs"][0]["cell_id"]
    row = read(packet, "cells/" + key + ".json")
    row["job_sha256"] = "0" * 64
    write(packet, "cells/" + key + ".json", row)
    rehash_manifest(packet)
    with pytest.raises(ValueError, match="Forced cell association"):
        AUDIT.audit(packet)


def test_rehashed_source_label_flip_rejected(packet):
    plan = read(packet, "plan.json")
    plan["jobs"][0]["source_supported"] = not plan["jobs"][0]["source_supported"]
    write(packet, "plan.json", plan)
    rehash_manifest(packet)
    with pytest.raises(ValueError, match="source label"):
        AUDIT.audit(packet)


def test_rehashed_dedicated_score_cannot_change_between_alternatives(packet):
    plan = read(packet, "plan.json")
    key = plan["jobs"][0]["cell_id"]
    row = read(packet, "cells/" + key + ".json")
    row["dedicated_input_only_score"] += 1
    write(packet, "cells/" + key + ".json", row)
    rehash_manifest(packet)
    with pytest.raises(ValueError, match="Dedicated scalar"):
        AUDIT.audit(packet)


def test_rehashed_wrong_token_mask_rejected(packet):
    key = read(packet, "plan.json")["jobs"][0]["cell_id"]
    row = read(packet, "cells/" + key + ".json")
    row["details"]["selected_token_ids"][0] += 1
    write(packet, "cells/" + key + ".json", row)
    rehash_manifest(packet)
    with pytest.raises(ValueError, match="token identity"):
        AUDIT.audit(packet)


def test_rehashed_pair_delta_misattribution_rejected(packet):
    report = read(packet, "report.json")
    report["pairs"][0]["margin_delta_contradicting_minus_consistent"] += 1
    write(packet, "report.json", report)
    rehash_manifest(packet)
    with pytest.raises(ValueError, match="pair association"):
        AUDIT.audit(packet)
