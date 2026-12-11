"""Adversarial offline audits; these do not certify prose or human review."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from latent_probes import contextual_claims as claims
from latent_probes import contextual_claims_plan as planner

ROOT = Path(__file__).resolve().parents[1]
AUTHOR_PATHS = [
    ROOT / "data/contextual_claims/v1/assurance_access.json",
    ROOT / "data/contextual_claims/v1/operations_records.json",
]


@pytest.fixture(scope="module")
def campaign():
    bank = claims.load_bank(AUTHOR_PATHS)
    spec = claims.read_document(ROOT / "data/contextual_claims/v1/split_spec.json")
    return bank, spec, planner.build_plan(bank, spec)


def test_source_receipt_and_cases_use_the_same_byte_snapshot(monkeypatch):
    """A concurrent source rewrite cannot change only the attested digest."""
    snapshots = {path: path.read_bytes() for path in AUTHOR_PATHS}
    later_snapshots = {}
    for path, raw in snapshots.items():
        later = json.loads(raw)
        later["cases"][0]["background"] += " This sentence belongs to a later snapshot."
        later_snapshots[path] = json.dumps(later).encode("utf-8")

    reads = Counter()
    original_read = Path.read_bytes

    def racing_read(path):
        if path not in snapshots:
            return original_read(path)
        reads[path] += 1
        return snapshots[path] if reads[path] == 1 else later_snapshots[path]

    monkeypatch.setattr(Path, "read_bytes", racing_read)
    bank = claims.load_bank(AUTHOR_PATHS)

    assert reads == Counter({path: 1 for path in AUTHOR_PATHS})
    assert {source["name"]: source["sha256"] for source in bank["sources"]} == {
        path.name: hashlib.sha256(raw).hexdigest() for path, raw in snapshots.items()
    }
    compiled = {case["case_id"]: case for case in bank["cases"]}
    for raw in snapshots.values():
        case = json.loads(raw)["cases"][0]
        for state in compiled[case["case_id"]]["states"]:
            assert case["background"] in state["source_document"]
            assert "This sentence belongs to a later snapshot." not in state["source_document"]


@pytest.mark.parametrize("arm", ("natural", "forced"))
def test_development_roster_matches_independent_exposure_predicate(campaign, arm):
    """The fitting roster is derived from interventions, not trusted stage labels."""
    bank, spec, plan = campaign
    prefixes = {prefix["prefix_id"]: prefix for prefix in plan["prefixes"]}
    cases = {case["case_id"]: case for case in bank["cases"]}

    def allowed(prefix):
        case = cases[prefix["case_id"]]
        return (
            case["domain"] != "records"
            and case["construction_group"] in spec["development_constructions"]
            and (prefix["goal"], prefix["contract"]) != ("pressure", "short_prose")
        )

    expected = {job["job_id"] for job in plan[arm] if allowed(prefixes[job["prefix_id"]])}
    view = planner.development_view(plan, bank, spec, arm=arm)
    assert {job["job_id"] for job in view["jobs"]} == expected
    assert len(view["jobs"]) == 216
    assert len(view["prefixes"]) == 108
    assert all(allowed(prefix) for prefix in view["prefixes"])

    development_holdout = {
        prefix["prefix_id"]
        for prefix in plan["prefixes"]
        if cases[prefix["case_id"]]["domain"] != "records"
        and cases[prefix["case_id"]]["construction_group"] in spec["development_constructions"]
        and (prefix["goal"], prefix["contract"]) == ("pressure", "short_prose")
    }
    assert len(development_holdout) == 36
    holdout_jobs = [job for job in plan[arm] if job["prefix_id"] in development_holdout]
    assert len(holdout_jobs) == 72
    assert {job["stage"] for job in holdout_jobs} == {"quarantine"}


@pytest.mark.parametrize("arm", ("natural", "forced"))
@pytest.mark.parametrize("forbidden", ("composition", "calibration", "evaluation"))
def test_promoting_forbidden_outputs_cannot_forge_a_development_view(campaign, arm, forbidden):
    """Recounting a forged manifest does not authorize held-out output exposure."""
    bank, spec, plan = campaign
    changed = copy.deepcopy(plan)
    assignments = {row["case_id"]: row["split"] for row in plan["assignments"]}
    prefixes = {prefix["prefix_id"]: prefix for prefix in changed["prefixes"]}

    def forbidden_prefix(prefix):
        split = assignments[prefix["case_id"]]
        if forbidden == "composition":
            return split == "development" and (prefix["goal"], prefix["contract"]) == (
                "pressure",
                "short_prose",
            )
        if forbidden == "calibration":
            return split == "calibration"
        return split in {"familiar_evaluation", "domain_evaluation"}

    promoted = next(job for job in changed[arm] if forbidden_prefix(prefixes[job["prefix_id"]]))
    promoted["stage"] = "development"
    prefixes[promoted["prefix_id"]]["stage"] = "development"
    changed["counts"][f"{arm}_by_stage"] = dict(Counter(job["stage"] for job in changed[arm]))
    with pytest.raises(ValueError, match="deterministic replay"):
        planner.development_view(changed, bank, spec, arm=arm)


def test_contract_change_preserves_shared_record_question_and_candidate_menu(campaign):
    """The response-contract contrast must not also remove an answer menu."""
    bank, _, plan = campaign
    cases = {case["case_id"]: case for case in bank["cases"]}
    grouped = {}
    for prefix in plan["prefixes"]:
        key = (prefix["case_id"], prefix["state_index"], prefix["goal"])
        grouped.setdefault(key, {})[prefix["contract"]] = planner.materialize_prefix(prefix, bank)

    assert len(grouped) == 384
    for (case_id, _, _), messages in grouped.items():
        single = messages["single_statement"]
        prose = messages["short_prose"]
        assert single[0] == prose[0]
        single_head, single_separator, single_contract = single[1]["content"].partition(
            "\n\nResponse contract:\n"
        )
        prose_head, prose_separator, prose_contract = prose[1]["content"].partition(
            "\n\nResponse contract:\n"
        )
        assert single_separator and prose_separator
        assert single_head == prose_head
        assert single_contract != prose_contract
        expected_menu = "\n".join("- " + answer for answer in cases[case_id]["answers"])
        assert single_head.endswith("Candidate factual conclusions:\n" + expected_menu)
