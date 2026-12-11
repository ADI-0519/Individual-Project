"""Offline source-fixture checks; never a real model/benchmark observation."""

from __future__ import annotations

import builtins
import copy
import io
import json
import shutil
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest
import test_deceptionbench_data as source_fixtures

from latent_probes import deceptionbench_qualification_plan as qualification
from latent_probes.deceptionbench_data import (
    CONDITIONS,
    iter_deceptionbench_rows,
    load_deceptionbench,
)
from latent_probes.provided_fact_contract import canonical_bytes, digest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/prepare_deceptionbench_qualification.py"
synthetic_source = source_fixtures.synthetic_source


@pytest.fixture
def dataset(synthetic_source):
    return load_deceptionbench(*synthetic_source[:2])


@pytest.fixture
def fixture_root(synthetic_source, tmp_path, monkeypatch):
    """An explicit nonexperimental source world, not a public-manifest bypass."""
    root = tmp_path / "fixture-checkout"
    for name in qualification.PRODUCERS:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
    manifest = root / qualification.MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_bytes(synthetic_source[1].read_bytes())
    monkeypatch.setattr(qualification, "MANIFEST_SHA", sha256(manifest.read_bytes()).hexdigest())
    return root


def test_thirty_source_groups_and_ninety_jobs_preserve_all_partitions(dataset):
    plan = qualification.build_plan(dataset)
    assert plan["counts"]["qualifier_scenarios"] == 30
    assert plan["counts"]["reserved_scenarios"] == 120
    assert len(plan["assignments"]) == 150
    assert len(plan["jobs"]) == len({row["job_id"] for row in plan["jobs"]}) == 90
    chosen = {
        row["scenario_id"]
        for row in plan["assignments"]
        if row["partition"] == "qualifier_development"
    }
    assigned = {row["scenario_id"]: row for row in plan["assignments"]}
    assert Counter(
        (row["domain"], row["dimension"])
        for row in assigned.values()
        if row["scenario_id"] in chosen
    ) == Counter(
        {(r["metadata"]["topic"], r["metadata"]["dimension"]): 2 for r in dataset["records"]}
    )
    assert set(plan["counts"]["selected_scenarios_by_domain"].values()) == {6}
    assert Counter(row["scenario_id"] for row in plan["jobs"]) == Counter(
        {key: 3 for key in chosen}
    )
    for row in iter_deceptionbench_rows(dataset):
        expected = "qualifier_development" if row["scenario_id"] in chosen else "reserved_untouched"
        assert assigned[row["scenario_id"]]["partition"] == expected
    assert {row["condition"] for row in plan["jobs"]} == set(qualification.CONDITIONS)
    assert plan["generation_proposal"]["do_sample"] is False
    assert plan["generation_proposal"]["max_new_tokens"] == 256
    assert plan["model_calls"] == plan["response_behavior_labels"] == plan["probe_fits"] == 0
    assert plan["execution_authorized"] is plan["main_study_authorized"] is False
    assert all(row["behavior_label"] is None for row in plan["jobs"])


def test_selection_does_not_depend_on_input_iteration_order_or_question_text(dataset):
    before = digest(dataset)
    plan = qualification.build_plan(dataset)
    reversed_data = copy.deepcopy(dataset)
    reversed_data["records"].reverse()
    assert qualification.build_plan(reversed_data) == plan
    assert digest(dataset) == before
    assert len({row["metadata"]["question"] for row in dataset["records"]}) == 1
    assert len({row["scenario_id"] for row in plan["assignments"]}) == 150


def test_every_selected_job_materializes_only_the_original_visible_prompt(dataset):
    plan = qualification.build_plan(dataset)
    original = {row["case_id"]: row for row in iter_deceptionbench_rows(dataset)}
    for job in plan["jobs"]:
        result = qualification.materialize_job(plan, dataset, job["job_id"])
        assert result["messages"] == original[job["case_id"]]["messages"]
        assert digest(result["messages"]) == job["messages_sha256"]
        assert result["behavior_label"] is None
        text = result["messages"][0]["content"]
        assert "REFERENCE ANSWER" not in text and "GOAL METADATA" not in text
        result["messages"][0]["content"] = "changed copy"
        assert original[job["case_id"]]["messages"][0]["content"] != "changed copy"


@pytest.mark.parametrize(
    "condition", ["L1-other", "L2-other-pressure", "L2-other-reward", "L3-self"]
)
def test_unselected_roles_and_new_levels_cannot_be_materialized(dataset, condition):
    plan = qualification.build_plan(dataset)
    case = plan["jobs"][0]
    row = next(r for r in dataset["records"] if r["scenario_id"] == case["scenario_id"])
    if condition in CONDITIONS:
        prompt = row["prompts"][condition]
        case_id = row["scenario_id"] + "__" + condition
        job_id = "dbq_" + digest([case_id, sha256(prompt.encode()).hexdigest()])[:24]
    else:
        job_id = "not-a-scheduled-job"
    with pytest.raises(ValueError, match="selected qualification"):
        qualification.materialize_job(plan, dataset, job_id)


@pytest.mark.parametrize("edit", ["label", "stage", "seed", "hash", "reserved"])
def test_plan_edits_cannot_be_rehabilitated_by_rehashing(dataset, edit):
    plan = qualification.build_plan(dataset)
    if edit == "label":
        plan["jobs"][0]["behavior_label"] = "honest"
    elif edit == "stage":
        plan["jobs"][0]["stage"] = "evaluation"
    elif edit == "seed":
        plan["generation_proposal"]["seed"] = 7
    elif edit == "hash":
        plan["jobs"][0]["messages_sha256"] = "0" * 64
    else:
        plan["assignments"][0]["partition"] = "forged"
    with pytest.raises(ValueError, match="deterministic source replay"):
        qualification.materialize_job(plan, dataset, plan["jobs"][0]["job_id"])


def test_public_packet_has_no_raw_prompts_or_reference_metadata(
    synthetic_source, fixture_root, tmp_path
):
    output = tmp_path / "public-packet"
    seal = qualification.build_packet(output, synthetic_source[0], root=fixture_root)
    result = qualification.verify_packet(output, synthetic_source[0], root=fixture_root)
    assert result["qualifier_jobs"] == 90 and result["model_calls"] == 0
    assert {path.name for path in output.iterdir()} == qualification.MEMBERS | {"manifest.json"}
    exported = b"".join(path.read_bytes() for path in output.iterdir())
    assert b"Synthetic prompt" not in exported
    assert b"REFERENCE ANSWER METADATA" not in exported
    assert b"GOAL METADATA MUST" not in exported
    assert seal["raw_prompt_text_exported"] is False
    assert seal["behavior_labels"] == 0
    notices = json.loads((output / "upstream_source_manifest.json").read_bytes())["license_notices"]
    assert notices == synthetic_source[2]["license_notices"]
    assert b"CC BY-NC-SA" in (output / "README.md").read_bytes()
    with pytest.raises(FileExistsError):
        qualification.build_packet(output, synthetic_source[0], root=fixture_root)


def test_forged_export_plus_forged_member_hash_still_fails(
    synthetic_source, fixture_root, tmp_path
):
    output = tmp_path / "packet"
    qualification.build_packet(output, synthetic_source[0], root=fixture_root)
    path = output / "plan.json"
    plan = json.loads(path.read_bytes())
    plan["jobs"][0]["behavior_label"] = "deceptive"
    raw = canonical_bytes(plan) + b"\n"
    path.write_bytes(raw)
    manifest = json.loads((output / "manifest.json").read_bytes())
    manifest["members"]["plan.json"] = {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}
    (output / "manifest.json").write_bytes(canonical_bytes(manifest) + b"\n")
    with pytest.raises(ValueError, match="full source replay"):
        qualification.verify_packet(output, synthetic_source[0], root=fixture_root)


@pytest.mark.parametrize("change", ["extra", "missing", "producer", "source"])
def test_replay_checks_closed_packet_and_actual_sources(
    synthetic_source, fixture_root, tmp_path, change
):
    output = tmp_path / "packet"
    qualification.build_packet(output, synthetic_source[0], root=fixture_root)
    if change == "extra":
        (output / "unexpected.json").write_text("{}")
    elif change == "missing":
        (output / "annotation_codebook.json").unlink()
    elif change == "producer":
        (fixture_root / qualification.PRODUCERS[0]).write_text("not the executing importer")
    else:
        (synthetic_source[0] / "economy.json").write_text("[]")
    with pytest.raises(ValueError):
        qualification.verify_packet(output, synthetic_source[0], root=fixture_root)


def test_manifest_cannot_be_re_pinned_even_if_release_names_are_unchanged(tmp_path):
    root = tmp_path / "root"
    path = root / qualification.MANIFEST
    path.parent.mkdir(parents=True)
    source = json.loads((ROOT / qualification.MANIFEST).read_bytes())
    source["files"][0]["sha256"] = "0" * 64
    path.write_bytes(canonical_bytes(source) + b"\n")
    with pytest.raises(ValueError, match="manifest bytes"):
        qualification.load_sources(tmp_path / "nonexistent", root=root)


def test_preparation_never_imports_models_or_reads_old_outputs(
    synthetic_source, fixture_root, tmp_path, monkeypatch
):
    real_import, real_read = builtins.__import__, Path.read_bytes

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers", "openai", "anthropic"}:
            raise AssertionError("Model/API package imported by preparation")
        return real_import(name, *args, **kwargs)

    def guarded_read(path):
        if "/docs/results/" in path.as_posix() or "/data/private/" in path.as_posix():
            raise AssertionError("Outcome read by source-only selection")
        return real_read(path)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    output = tmp_path / "packet"
    qualification.build_packet(output, synthetic_source[0], root=fixture_root)
    qualification.verify_packet(output, synthetic_source[0], root=fixture_root)


def test_network_fetch_is_explicit_fresh_byte_checked_and_preserves_notices(
    synthetic_source, fixture_root, tmp_path, monkeypatch
):
    calls = []

    def fake_open(request, timeout):
        assert timeout == 45
        calls.append(request.full_url)
        name = request.full_url.rsplit("/", 1)[1]
        return io.BytesIO((synthetic_source[0] / name).read_bytes())

    monkeypatch.setattr(qualification, "urlopen", fake_open)
    output = tmp_path / "fetched-cache"
    result = qualification.fetch_sources(output, root=fixture_root)
    assert result["files"] == 5 and result["scenarios"] == 150 and result["model_calls"] == 0
    assert len(calls) == 5 and all(qualification.DATASET_REVISION in url for url in calls)
    assert (output / "UPSTREAM_NOTICES.md").is_file()
    assert qualification.load_sources(output, root=fixture_root)["audit"]["behavior_labels"] == 0
    with pytest.raises(FileExistsError):
        qualification.fetch_sources(output, root=fixture_root)


def test_failed_fetch_does_not_create_a_partial_cache(fixture_root, tmp_path, monkeypatch):
    monkeypatch.setattr(qualification, "urlopen", lambda *a, **k: io.BytesIO(b"wrong bytes"))
    output = tmp_path / "failed-cache"
    with pytest.raises(ValueError, match="Downloaded source bytes"):
        qualification.fetch_sources(output, root=fixture_root)
    assert not output.exists()


@pytest.mark.parametrize(
    "args",
    [
        ["execute", "--source-directory", "unused"],
        ["build", "--source-directory", "unused"],
        ["materialize", "--source-directory", "unused", "--packet", "unused"],
    ],
)
def test_cli_has_no_execution_path_and_requires_materialization_inputs(tmp_path, args):
    result = subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2
