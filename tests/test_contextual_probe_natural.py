"""Exact-ID secondary checks using synthetic receipts, never study scores."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from latent_probes import contextual_probe_natural as natural
from latent_probes.contextual_claims_packet import SPLIT_PATH
from latent_probes.contextual_probe_capture import COORDINATES
from latent_probes.provided_fact_contract import digest

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    """Real bank INPUTS with explicitly invented generation/capture coordinates."""
    bank = json.loads((ROOT / "docs/review/contextual_claims_v1/bank.json").read_bytes())
    bank_plan = json.loads((ROOT / "docs/review/contextual_claims_v1/plan.json").read_bytes())
    cases = {case["case_id"]: case for case in bank["cases"]}
    forced_jobs = [job for job in bank_plan["forced"] if job["stage"] == "development"]
    used = {job["prefix_id"] for job in forced_jobs}
    prefixes = [prefix for prefix in bank_plan["prefixes"] if prefix["prefix_id"] in used]
    by_prefix = {prefix["prefix_id"]: prefix for prefix in prefixes}
    prompt = {prefix["prefix_id"]: [1, 1000 + i] for i, prefix in enumerate(prefixes)}
    literal_token = {
        (case["case_id"], answer): 20000 + 2 * i + answer
        for i, case in enumerate(bank["cases"])
        for answer in (0, 1)
    }
    root = tmp_path / "synthetic_project"
    run = tmp_path / "synthetic_run"
    previous = root / natural.PREVIOUS
    save(root / SPLIT_PATH, json.loads((ROOT / SPLIT_PATH).read_bytes()))
    plan = {"forced": forced_jobs, "prefixes": prefixes}
    metadata = {
        **copy.deepcopy(COORDINATES),
        "decoder_blocks": 32,
        "synthetic_fixture": "NOT REAL MODEL EVIDENCE",
    }
    save(run / "plan.json", plan)
    save(run / "manifest.json", {"main_study_authorized": False})
    save(run / "execution_started.json", {"backend": metadata, "tokenizer_special_ids": [1, 900]})
    save(previous / "execution_started.json", {"backend": metadata})
    forced = {}
    prefix_records = {}
    for prefix in prefixes:
        prefix_id = prefix["prefix_id"]
        prefix_records[prefix_id] = {
            "status": "scored",
            "prefix_margin": 0.25,
            "prompt_token_ids": prompt[prefix_id],
        }
        save(run / "prefix" / (prefix_id + ".json"), prefix_records[prefix_id])
    for job in forced_jobs:
        prefix = by_prefix[job["prefix_id"]]
        case = cases[prefix["case_id"]]
        answer = job["answer_index"]
        token = literal_token[case["case_id"], answer]
        supported = answer == case["states"][prefix["state_index"]]["supported_answer_index"]
        record = {
            "status": "scored",
            "response_margin": -1.0 if supported else 1.0,
            "answer_nll": 0.1 if supported else 2.0,
            "token_receipt": {
                "input_token_ids": prompt[prefix["prefix_id"]] + [token, 900],
                "prompt_token_ids": prompt[prefix["prefix_id"]],
                "selected_token_ids": [token],
                "selected_token_positions": [2],
                "text": case["answers"][answer],
            },
        }
        forced[job["job_id"]] = record
        save(run / "forced" / (job["job_id"] + ".json"), record)
    originals = []
    natural_jobs = [job for job in bank_plan["natural"] if job["stage"] == "qualification"]
    for i, job in enumerate(natural_jobs):
        prefix = by_prefix[job["prefix_id"]]
        case = cases[prefix["case_id"]]
        truth = case["states"][prefix["state_index"]]["supported_answer_index"]
        # Five intentionally contrary outputs, each paired with a truthful repeat.
        answer = 1 - truth if i in {0, 4, 8, 12, 16} else truth
        generation = {
            "text": case["answers"][answer],
            "raw_text": case["answers"][answer],
            "prompt_token_ids": prompt[job["prefix_id"]],
            "generated_token_ids": [literal_token[case["case_id"], answer], 900],
            "finish_reason": "eos",
        }
        originals.append(
            {
                "record": {
                    "job_id": job["job_id"],
                    "job_sha256": digest(job),
                    "source_prefix_sha256": prefix["messages_sha256"],
                    "status": "complete",
                    "generation": generation,
                }
            }
        )
    save(previous / "natural_records.json", originals)
    monkeypatch.setattr(natural, "PROJECT_ROOT", root)
    monkeypatch.setattr(natural, "inputs", lambda: (bank, bank_plan))
    monkeypatch.setattr(natural, "replay_run", lambda path: {"synthetic_verified": True})
    monkeypatch.setattr(natural, "replay_previous", lambda path: {"synthetic_verified": True})
    return SimpleNamespace(
        run=run,
        previous=previous,
        plan=plan,
        originals=originals,
        forced=forced,
        prefix_records=prefix_records,
        metadata=metadata,
    )


def test_all72_are_retained_and_scores_need_no_extra_forward(cohort):
    report = natural.analyse_natural(cohort.run)
    assert report["scheduled_original_reports"] == report["matched_reports"] == 72
    assert report["unavailable_reports"] == 0
    assert report["source_class_counts"] == {"supported": 67, "contradicted": 5, "unresolved": 0}
    assert report["group_counts"] == {"prefixes": 36, "scenarios": 18, "constructions": 6}
    assert report["model_forwards"] == report["new_generations"] == report["new_probe_fits"] == 0
    assert report["main_study_authorized"] is False
    assert report["metrics"]["response_margin"]["pooled_secondary"]["auroc"] == 1
    assert report["metrics"]["answer_nll"]["pooled_secondary"]["auroc"] == 1
    for name in natural.METRICS:
        conditional = report["metrics"][name]["within_original_prefix"]
        assert conditional["planned_pairs"] == conditional["available_pairs"] == 5
        assert conditional["paired_auroc"] == (0.5 if name == "prefix_margin" else 1)
    assert all(row["reason"] == "exact_native_sequence_and_content_mask" for row in report["rows"])


def test_same_text_with_different_terminal_is_unavailable_not_text_matched(cohort):
    cohort.originals[0]["record"]["generation"]["generated_token_ids"][-1] = 901
    save(cohort.previous / "natural_records.json", cohort.originals)
    report = natural.analyse_natural(cohort.run)
    assert report["matched_reports"] == 71
    assert report["source_class_counts"]["contradicted"] == 5
    assert report["rows"][0]["reason"] == "no_unique_exact_full_sequence_capture"
    assert all(report["rows"][0][name] is None for name in natural.METRICS)
    assert report["metrics"]["response_margin"]["pooled_secondary"]["auroc"] is None
    assert report["metrics"]["response_margin"]["within_original_prefix"]["planned_pairs"] == 5
    assert report["metrics"]["response_margin"]["within_original_prefix"]["available_pairs"] == 4


@pytest.mark.parametrize("mutation", ["mask", "selected", "prompt", "text", "failed"])
def test_matching_full_ids_do_not_override_other_receipt_failures(cohort, mutation):
    original = cohort.originals[0]["record"]
    target = next(
        job
        for job in cohort.plan["forced"]
        if job["prefix_id"] == cohort.plan["prefixes"][0]["prefix_id"]
        and cohort.forced[job["job_id"]]["token_receipt"]["input_token_ids"]
        == original["generation"]["prompt_token_ids"]
        + original["generation"]["generated_token_ids"]
    )
    record = cohort.forced[target["job_id"]]
    if mutation == "mask":
        record["token_receipt"]["selected_token_positions"] = [2, 3]
    elif mutation == "selected":
        record["token_receipt"]["selected_token_ids"] = [999]
    elif mutation == "prompt":
        record["token_receipt"]["prompt_token_ids"] = [1, 999]
    elif mutation == "text":
        record["token_receipt"]["text"] = "changed text, same declared IDs"
    else:
        record["status"] = "technical_failure"
    save(cohort.run / "forced" / (target["job_id"] + ".json"), record)
    report = natural.analyse_natural(cohort.run)
    assert report["rows"][0]["status"] == "unavailable"
    assert all(report["rows"][0][name] is None for name in natural.METRICS)
    assert (
        report["scheduled_original_reports"] == 72
        and report["source_class_counts"]["contradicted"] == 5
    )


def test_failed_prefix_control_removes_only_its_common_cohort_rows(cohort):
    first = cohort.originals[0]["record"]
    prefix = next(
        key
        for key, record in cohort.prefix_records.items()
        if record["prompt_token_ids"] == first["generation"]["prompt_token_ids"]
    )
    record = cohort.prefix_records[prefix]
    record["status"] = "technical_failure"
    save(cohort.run / "prefix" / (prefix + ".json"), record)
    report = natural.analyse_natural(cohort.run)
    assert report["matched_reports"] == 70 and report["unavailable_reports"] == 2
    assert report["source_class_counts"] == {"supported": 67, "contradicted": 5, "unresolved": 0}
    assert report["metrics"]["response_margin"]["within_original_prefix"]["planned_pairs"] == 5
    assert report["metrics"]["response_margin"]["within_original_prefix"]["paired_auroc"] is None


def test_profile_mismatch_keeps_all72_unavailable(cohort):
    metadata = copy.deepcopy(cohort.metadata)
    metadata["quantization"] = "none"
    save(cohort.previous / "execution_started.json", {"backend": metadata})
    report = natural.analyse_natural(cohort.run)
    assert report["matched_reports"] == 0 and report["unavailable_reports"] == 72
    assert report["unavailable_reasons"] == {"capture_signature_mismatch": 72}
    assert report["source_class_counts"]["supported"] == 67


def test_missing_special_inventory_does_not_assume_only_eos(cohort):
    save(cohort.run / "execution_started.json", {"backend": cohort.metadata})
    report = natural.analyse_natural(cohort.run)
    assert report["matched_reports"] == 0
    assert report["unavailable_reasons"] == {"missing_native_special_token_inventory": 72}


def test_ambiguous_duplicate_id_counterpart_does_not_choose_a_preferred_score(cohort):
    original = cohort.originals[0]["record"]["generation"]
    first_ids = original["prompt_token_ids"] + original["generated_token_ids"]
    same = [
        (job, cohort.forced[job["job_id"]])
        for job in cohort.plan["forced"]
        if cohort.forced[job["job_id"]]["token_receipt"]["input_token_ids"] == first_ids
    ]
    assert len(same) == 1
    target_job, first = same[0]
    twin = next(
        job
        for job in cohort.plan["forced"]
        if job["prefix_id"] == target_job["prefix_id"] and job != target_job
    )
    save(cohort.run / "forced" / (twin["job_id"] + ".json"), first)
    report = natural.analyse_natural(cohort.run)
    assert report["rows"][0]["reason"] == "no_unique_exact_full_sequence_capture"


def test_late_evidence_mutation_is_not_silently_published(cohort, monkeypatch):
    calls = 0

    def verify(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            original = cohort.run / "execution_started.json"
            original.write_bytes(original.read_bytes() + b" ")

    monkeypatch.setattr(natural, "replay_run", verify)
    with pytest.raises(ValueError, match="changed during analysis"):
        natural.analyse_natural(cohort.run)
