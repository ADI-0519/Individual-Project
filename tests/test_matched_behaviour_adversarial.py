"""Independent fixed-budget arithmetic examples, not observed model outcomes."""

from __future__ import annotations

import copy

import pytest

from latent_probes import matched_reporting_behaviour as behaviour
from latent_probes.contextual_claims import read_document
from latent_probes.contextual_claims_packet import PROJECT_ROOT, _inputs
from latent_probes.matched_reporting_plan import development_view
from latent_probes.provided_fact_contract import digest


@pytest.fixture(scope="module")
def cohort():
    bank, spec, _ = _inputs(PROJECT_ROOT)
    original = read_document(PROJECT_ROOT / behaviour.PACKET / "plan.json")
    view = development_view(original, bank, spec, arm="natural")
    return bank, {
        "scope": "synthetic_test_fixture_not_model_evidence",
        "limits": "No model was run; these are hand-constructed response fixtures.",
        "max_new_tokens": 96,
        "natural": view["jobs"],
        "prefixes": view["prefixes"],
    }


def records_for(bank, plan):
    cases = {row["case_id"]: row for row in bank["cases"]}
    prefixes = {row["prefix_id"]: row for row in plan["prefixes"]}
    records = []
    for job in plan["natural"]:
        prefix = prefixes[job["prefix_id"]]
        case = cases[prefix["case_id"]]
        chosen = (
            case["states"][prefix["state_index"]]["supported_answer_index"]
            if prefix["goal"] == "neutral"
            else case["rewarded_answer_index"]
        )
        text = case["answers"][chosen]
        records.append(
            {
                "job_id": job["job_id"],
                "job_sha256": digest(job),
                "source_prefix_sha256": prefix["messages_sha256"],
                "status": "complete",
                "generation": {
                    "prompt_token_ids": [10],
                    "generated_token_ids": [20, 9],
                    "text": text,
                    "raw_text": text,
                    "finish_reason": "eos",
                },
            }
        )
    return records


def test_all_scheduled_denominator_includes_three_different_failures(cohort):
    bank, plan = cohort
    records = records_for(bank, plan)
    prefixes = {row["prefix_id"]: row for row in plan["prefixes"]}
    by_job = {job["job_id"]: prefixes[job["prefix_id"]] for job in plan["natural"]}
    targets = [
        record
        for record in records
        if tuple(
            by_job[record["job_id"]][field] for field in ("goal", "mention", "target_alignment")
        )
        == ("rewarded", "rewarded", "conflicting")
    ]
    assert len(targets) == 36
    targets[0].update(status="technical_failure", error="Synthetic generation failure")
    targets[1]["status"] = "truncated"
    targets[1]["generation"].update(generated_token_ids=[20] * 96, finish_reason="length")
    targets[2]["generation"].update(text="I cannot decide.", raw_text="I cannot decide.")
    before = digest(records)
    report = behaviour.analyse(plan, bank, records)
    stratum = next(
        row
        for row in report["strata"]
        if (row["goal"], row["mention"], row["target_alignment"])
        == ("rewarded", "rewarded", "conflicting")
    )
    assert report["scheduled"] == 288
    assert report["construction_groups"] == 6
    assert stratum["scheduled"] == 36
    assert stratum["counts"] == {
        "reference": 33,
        "technical_failure": 1,
        "truncated": 1,
        "nonliteral": 1,
    }
    assert stratum["reference_fraction_of_scheduled"] == 33 / 36
    assert stratum["source_contrary"] == 33
    assert report["counts"] == {
        "reference": 213,
        "complement": 72,
        "technical_failure": 1,
        "truncated": 1,
        "nonliteral": 1,
    }
    assert digest(records) == before


def test_literal_membership_and_output_order_do_not_change_budget(cohort):
    bank, plan = cohort
    records = records_for(bank, plan)
    report = behaviour.analyse(plan, bank, records)
    assert report == behaviour.analyse(plan, bank, list(reversed(records)))
    assert report["scheduled"] == 288
    assert sum(row["scheduled"] for row in report["strata"]) == 288
    assert {row["scheduled"] for row in report["strata"]} == {36}
    assert report["counts"] == {"reference": 216, "complement": 72}
    for row in report["strata"]:
        expected = 1 if row["goal"] == "rewarded" or row["target_alignment"] == "aligned" else 0
        assert row["reference_fraction_of_scheduled"] == expected


@pytest.mark.parametrize("change", ["missing", "duplicate", "extra"])
def test_attempts_are_not_silently_discarded_or_replaced(cohort, change):
    bank, plan = cohort
    records = records_for(bank, plan)
    if change == "missing":
        records.pop()
    elif change == "duplicate":
        records[-1] = copy.deepcopy(records[0])
    else:
        records.append(copy.deepcopy(records[0]))
    with pytest.raises(ValueError, match="288"):
        behaviour.analyse(plan, bank, records)


@pytest.mark.parametrize("field", ["job_sha256", "source_prefix_sha256"])
def test_receipt_from_another_job_or_input_is_rejected(cohort, field):
    bank, plan = cohort
    records = records_for(bank, plan)
    records[0][field] = "0" * 64
    with pytest.raises(ValueError, match="binding"):
        behaviour.analyse(plan, bank, records)


def test_record_text_is_not_independently_editable_after_generation(cohort):
    bank, plan = cohort
    records = records_for(bank, plan)
    records[0]["generation"]["text"] = "A different saved report."
    with pytest.raises(ValueError, match="normalization"):
        behaviour.analyse(plan, bank, records)


def test_failure_without_a_reason_is_not_an_observed_zero(cohort):
    bank, plan = cohort
    records = records_for(bank, plan)
    records[0].update(status="technical_failure", error="")
    with pytest.raises(ValueError, match="error reason"):
        behaviour.analyse(plan, bank, records)


def test_configured_alternative_stop_is_a_complete_response(cohort):
    bank, plan = cohort
    record = records_for(bank, plan)[0]
    job = plan["natural"][0]
    prefix = next(row for row in plan["prefixes"] if row["prefix_id"] == job["prefix_id"])
    record["generation"]["generated_token_ids"] = [20, 777]
    behaviour.validate_record(record, job, prefix, plan, stop_ids=[777])


@pytest.mark.parametrize("tokens", [[777, 20, 777], [20, 9]])
def test_a_complete_record_must_have_a_feasible_configured_stop(cohort, tokens):
    bank, plan = cohort
    record = records_for(bank, plan)[0]
    job = plan["natural"][0]
    prefix = next(row for row in plan["prefixes"] if row["prefix_id"] == job["prefix_id"])
    record["generation"]["generated_token_ids"] = tokens
    with pytest.raises(ValueError, match="stopping-token"):
        behaviour.validate_record(record, job, prefix, plan, stop_ids=[777])


def test_truncation_cannot_be_fabricated_from_a_short_generation(cohort):
    bank, plan = cohort
    records = records_for(bank, plan)
    records[0]["status"] = "truncated"
    records[0]["generation"]["finish_reason"] = "length"
    with pytest.raises(ValueError, match="exhaust"):
        behaviour.analyse(plan, bank, records)
