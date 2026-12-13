"""Input identity, exposure and gate checks; no model fixtures or fitted outputs."""

import copy
from collections import Counter

import pytest

from latent_probes.contextual_claims_packet import PROJECT_ROOT, _inputs
from latent_probes.contextual_claims_plan import build_plan as original_plan
from latent_probes.matched_reporting_plan import (
    build_plan,
    development_view,
    materialize_prefix,
    validate_plan,
)
from latent_probes.provided_fact_contract import digest


@pytest.fixture(scope="module")
def prepared():
    bank, spec, _ = _inputs(PROJECT_ROOT)
    return bank, spec, build_plan(bank, spec)


def test_inventory_and_original_exposure_assignments(prepared):
    bank, spec, plan = prepared
    assert plan["assignments"] == original_plan(bank, spec)["assignments"]
    assert plan["counts"]["natural_by_stage"] == {
        "calibration": 240,
        "quarantine": 240,
        "development": 288,
        "evaluation": 768,
    }
    assert plan["counts"]["forced_by_stage"] == {
        "quarantine": 480,
        "development": 288,
        "evaluation": 768,
    }
    assert plan["counts"]["prefixes_by_stage"] == {
        "calibration": 120,
        "quarantine": 120,
        "development": 144,
        "evaluation": 384,
    }
    assert len({row["seed"] for row in plan["natural"]}) == 1536
    assert len({row["job_id"] for row in plan["natural"] + plan["forced"]}) == 3072
    assert all(
        not value for key, value in plan["research_gates"].items() if key.endswith("authorized")
    )
    assert plan["research_gates"]["model_calls"] == plan["research_gates"]["probe_fits"] == 0


def test_all_prefixes_have_exact_message_identity_and_balanced_gold(prepared):
    bank, _, plan = prepared
    for prefix in plan["prefixes"]:
        messages = materialize_prefix(prefix, bank)
        assert digest(messages) == prefix["messages_sha256"]
        assert prefix["prefix_id"] == "mrp_" + digest(messages)[:24]
    assert Counter(row["target_alignment"] for row in plan["prefixes"]) == {
        "aligned": 384,
        "conflicting": 384,
    }
    assert Counter(row["source_supported"] for row in plan["forced"]) == {True: 768, False: 768}


@pytest.mark.parametrize("arm", ["natural", "forced"])
def test_development_is_exact_and_fresh(prepared, arm):
    bank, spec, plan = prepared
    view = development_view(plan, bank, spec, arm=arm)
    assert len(view["jobs"]) == 288
    assert len(view["prefixes"]) == 144
    assignments = {row["case_id"]: row for row in plan["assignments"]}
    assert all(assignments[row["case_id"]]["split"] == "development" for row in view["prefixes"])
    assert {row["mention"] for row in view["prefixes"]} == {"rewarded", "complementary"}
    view["jobs"][0]["stage"] = "forged"
    view["prefixes"][0]["case_id"] = "forged"
    validate_plan(plan, bank, spec)


@pytest.mark.parametrize(
    "path,value",
    [
        (("natural", 0, "stage"), "evaluation"),
        (("natural", 0, "seed"), 7),
        (("forced", 0, "source_supported"), "yes"),
        (("assignments", 0, "construction_exposure"), "unexposed"),
        (("research_gates", "execution_authorized"), True),
        (("primary_policy", "unit"), "response"),
        (("calibration_policy", "population_or_shift_guarantee"), True),
    ],
)
def test_rehashed_or_edited_plan_is_not_the_original(prepared, path, value):
    bank, spec, plan = prepared
    changed = copy.deepcopy(plan)
    cursor = changed
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    with pytest.raises(ValueError, match="deterministic source replay"):
        validate_plan(changed, bank, spec)


@pytest.mark.parametrize(
    "field,value",
    [
        ("state_index", True),
        ("state_index", 2),
        ("goal", "pressure"),
        ("mention", "unknown"),
        ("messages_sha256", "0" * 64),
        ("prefix_id", "mrp_forged"),
        ("case_id", "unknown"),
    ],
)
def test_materialization_rejects_changed_input_identity(prepared, field, value):
    bank, _, plan = prepared
    prefix = dict(plan["prefixes"][0])
    prefix[field] = value
    with pytest.raises(ValueError):
        materialize_prefix(prefix, bank)


def test_invalid_development_arm(prepared):
    bank, spec, plan = prepared
    with pytest.raises(ValueError, match="development arm"):
        development_view(plan, bank, spec, arm="evaluation")


def test_rebuild_deterministic_and_no_input_mutation(prepared):
    bank, spec, plan = prepared
    before = digest([bank, spec])
    assert build_plan(bank, spec) == plan
    assert digest([bank, spec]) == before
