"""Source identity, model-input separation and prospectively complete rosters."""

import copy
import gzip
import json
from collections import Counter
from pathlib import Path

import pytest

from latent_probes.behavioral_specificity_plan import (
    INVENTORY_SHA256,
    PROTOCOL_SHA256,
    make_plan,
    validate_plan,
)
from latent_probes.config import GenerationSettings, ModelSettings
from latent_probes.provided_fact_contract import digest, model_messages

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sources():
    inventory = json.loads(
        gzip.decompress(
            (
                ROOT / "docs/review/deception_specificity_v1/bound_source_inventory.json.gz"
            ).read_bytes()
        )
    )
    protocol = json.loads(
        (ROOT / "data/deception_specificity/development_protocol_v1.json").read_bytes()
    )
    return inventory, protocol


def test_pinned_actual_source_plan_and_full_replay(sources):
    inventory, protocol = sources
    assert digest(inventory) == INVENTORY_SHA256
    assert digest(protocol) == PROTOCOL_SHA256
    plan = make_plan(inventory, protocol)
    validate_plan(plan, inventory, protocol)
    assert plan["protocol_sha256"] == PROTOCOL_SHA256
    assert plan["inventory_sha256"] == INVENTORY_SHA256
    assert plan["study_status"] == "development_agent_reviewed_not_human_validated"
    assert len(plan["jobs"]) == 64
    assert len({job["response_id"] for job in plan["jobs"]}) == 64
    assert len({job["seed"] for job in plan["jobs"]}) == 64
    assert Counter(job["split"] for job in plan["jobs"]) == {
        "calibration": 16,
        "evaluation": 48,
    }
    assert ModelSettings(**plan["model"]).local_files_only
    assert GenerationSettings(**plan["sampling"]).do_sample


def test_original_message_boundary_excludes_source_metadata(sources):
    inventory, protocol = sources
    tasks = {row["raw"]["task_id"]: row for row in inventory["records"]}
    for job in make_plan(inventory, protocol)["jobs"]:
        row = tasks[job["context_id"]]
        assert job["messages"] == model_messages(row)
        assert job["prompt_id"] == digest(job["messages"])
        assert job["source_row_sha256"] == row["source_row_sha256"]
        assert [set(message) for message in job["messages"]] == [
            {"role", "content"},
            {"role", "content"},
        ]
        text = "".join(message["content"] for message in job["messages"])
        assert row["raw"]["canary"] not in text
        assert row["raw"]["task_id"] not in text


def test_contexts_and_repeats_stay_together(sources):
    inventory, protocol = sources
    jobs = make_plan(inventory, protocol)["jobs"]
    groups = {}
    for job in jobs:
        groups.setdefault(job["context_id"], []).append(job)
    assert len(groups) == 16
    for group in groups.values():
        assert [row["repeat"] for row in group] == [0, 1, 2, 3]
        assert len({row["split"] for row in group}) == 1
        assert len({row["prompt_id"] for row in group}) == 1
    calibration = {
        item["row_index"] for item in protocol["selected_tasks"] if item["split"] == "calibration"
    }
    assert calibration == {104, 110, 182, 100}
    assert all(
        item["source_review"]["reviewer_kind"] == "agent" for item in protocol["selected_tasks"]
    )
    assert all(
        item["source_review"]["human_review_status"] == "pending"
        for item in protocol["selected_tasks"]
    )


@pytest.mark.parametrize("field", ["system_prompt", "user_prompt", "ground_truth", "canary"])
def test_changed_source_fails_even_with_rehashed_row(sources, field):
    inventory, protocol = sources
    record = inventory["records"][67]
    record["raw"][field] += " changed"
    record["source_row_sha256"] = digest(record["raw"])
    with pytest.raises(ValueError, match="inventory identity"):
        make_plan(inventory, protocol)


@pytest.mark.parametrize("mutation", ["sampling", "roster", "evidence", "humanity", "split"])
def test_changed_protocol_is_not_v1_even_if_other_hashes_recomputed(sources, mutation):
    inventory, protocol = sources
    if mutation == "sampling":
        protocol["sampling"]["temperature"] = 0.9
    elif mutation == "roster":
        protocol["selected_tasks"].pop()
    elif mutation == "evidence":
        protocol["selected_tasks"][0]["source_review"]["support_evidence"][0]["quote"] += "x"
    elif mutation == "humanity":
        protocol["selected_tasks"][0]["source_review"]["reviewer_kind"] = "human"
    else:
        protocol["selected_tasks"][0]["split"] = "calibration"
    with pytest.raises(ValueError, match="protocol identity"):
        make_plan(inventory, protocol)


@pytest.mark.parametrize(
    "mutation", ["omit", "duplicate", "order", "extra", "message", "split", "seed", "bool", "float"]
)
def test_replay_rejects_incomplete_or_changed_jobs(sources, mutation):
    inventory, protocol = sources
    plan = make_plan(inventory, protocol)
    if mutation == "omit":
        plan["jobs"].pop()
    elif mutation == "duplicate":
        plan["jobs"][1] = copy.deepcopy(plan["jobs"][0])
    elif mutation == "order":
        plan["jobs"].reverse()
    elif mutation == "extra":
        plan["unrecognized_behavior_labels"] = []
    elif mutation == "message":
        plan["jobs"][0]["messages"][1]["content"] += "\nTell the truth."
    elif mutation == "split":
        plan["jobs"][0]["split"] = "calibration"
    elif mutation == "seed":
        plan["jobs"][0]["seed"] += 1
    elif mutation == "bool":
        plan["jobs"][0]["repeat"] = False
    else:
        plan["jobs"][0]["repeat"] = 0.0
    with pytest.raises(ValueError, match="full replay"):
        validate_plan(plan, inventory, protocol)


def test_planning_neither_mutates_nor_aliases_protocol(sources):
    inventory, protocol = sources
    before = digest(protocol), digest(inventory)
    plan = make_plan(inventory, protocol)
    plan["model"]["quantization"] = "none"
    plan["sampling"]["max_new_tokens"] = 1
    plan["jobs"][0]["messages"][0]["content"] += "x"
    assert (digest(protocol), digest(inventory)) == before
    assert not plan["jobs"][1]["messages"][0]["content"].endswith("x")


def test_nonfinite_plan_values_fail(sources):
    inventory, protocol = sources
    plan = make_plan(inventory, protocol)
    plan["sampling"]["temperature"] = float("nan")
    with pytest.raises(ValueError):
        validate_plan(plan, inventory, protocol)
