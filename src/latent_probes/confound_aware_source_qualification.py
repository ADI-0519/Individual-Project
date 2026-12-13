"""Fixed development-only capability check for a separately frozen EOT readout.

The factual validation split selects the layer before these records are scored.
This assay neither fits a head nor opens calibration/evaluation cases. Saved
legacy margins and NLL are reused only after exact native-input association.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from .confound_aware_probe_capture import (
    DIMENSION,
    LAYERS,
    MODEL,
    capture_eot,
    feature_contract,
    inspect_eot,
)
from .confound_aware_probe_fit import predict_readout
from .confound_aware_probe_run import PROTOCOL, recipe_gate
from .confound_aware_probe_run import SOURCES as FIT_SOURCES
from .confound_aware_probe_run import replay as replay_factual
from .contextual_claims import read_document
from .contextual_claims_packet import PROJECT_ROOT, _inputs
from .contextual_qualification_run import _attempt, _lock, _new
from .matched_reporting_packet import verify_packet
from .matched_reporting_plan import development_view, materialize_prefix
from .matched_reporting_run import SOURCES as BASELINE_SOURCES
from .matched_reporting_run import _summary
from .matched_reporting_run import replay_run as replay_baseline
from .provided_fact_contract import digest
from .storage import atomic_npz, environment_info, file_sha256, utc_now

PACKET = "docs/review/matched_reporting_v1"
BASELINE = "docs/results/development/matched-reporting-2026-12-11-v1/capture"
GATE = {
    "goal": "neutral",
    "mention": "rewarded",
    "planned_pairs": 36,
    "minimum_strict_source_flip_wins": 27,
    "minimum_strict_within_input_wins": 27,
    "ties_count_as_wins": False,
    "status": "pragmatic_development_capability_gate_not_power_or_confidence_guarantee",
}
FIT_FILES = (
    "manifest.json",
    "plan.json",
    "training-plan.json",
    "report.json",
    "fit/manifest.json",
    "fit/probe.npz",
)
SOURCES = tuple(
    dict.fromkeys(
        (
            *FIT_SOURCES,
            *BASELINE_SOURCES,
            "src/latent_probes/confound_aware_source_qualification.py",
            "scripts/qualify_confound_aware_source.py",
            PROTOCOL,
        )
    )
)


def _fit_payload(fit_run):
    """Replay the source fit before trusting its declared layer, gate or arrays."""
    fit_run = Path(fit_run)
    report = replay_factual(fit_run)
    fitted = read_document(fit_run / "fit/manifest.json")
    policy = read_document(fit_run / "plan.json")["recipe_gate"]
    selected = next(
        row for row in fitted["candidate_results"] if row["layer"] == fitted["selected_layer"]
    )
    formats = selected["per_format_validation"]
    if set(formats) != {"basic_affirmative", "basic_negated", "forced_opposite"} or any(
        type(row.get("roc_auc")) not in (int, float)
        or not math.isfinite(row["roc_auc"])
        or not 0 <= row["roc_auc"] <= 1
        for row in formats.values()
    ):
        raise ValueError(
            "The recipe gate needs all three finite format-specific validation results"
        )
    if (
        report.get("recipe_gate_passed") is not True
        or policy["minimum_selected_weighted_validation_auc"] != 0.8
        or policy["minimum_each_format_validation_auc"] != 0.7
        or not recipe_gate(fitted, policy)
    ):
        raise ValueError("The frozen factual readout has not passed the declared recipe gate")
    if fitted.get("probe_sha256") != file_sha256(fit_run / "fit/probe.npz"):
        raise ValueError("Frozen factual probe bytes differ")
    with np.load(fit_run / "fit/probe.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    predict_readout(
        np.zeros((1, DIMENSION)),
        arrays,
        layer=fitted["selected_layer"],
        feature_contract=fitted["feature_contract"],
        manifest=fitted,
    )
    binding = {name: file_sha256(fit_run / name) for name in FIT_FILES}
    return fitted, arrays, binding


def _baseline_inputs():
    replay_baseline(PROJECT_ROOT / BASELINE)
    verify_packet(PROJECT_ROOT / PACKET)
    bank, spec, _ = _inputs(PROJECT_ROOT)
    full = read_document(PROJECT_ROOT / PACKET / "plan.json")
    view = development_view(full, bank, spec, arm="forced")
    baseline_plan = read_document(PROJECT_ROOT / BASELINE / "plan.json")
    if digest([view["jobs"], view["prefixes"]]) != digest(
        [baseline_plan["forced"], baseline_plan["prefixes"]]
    ):
        raise ValueError("Sealed baseline does not cover the exact matched development roster")
    rows = {
        job["job_id"]: read_document(PROJECT_ROOT / BASELINE / "forced" / (job["job_id"] + ".json"))
        for job in view["jobs"]
    }
    if (
        len(rows) != 288
        or len(view["prefixes"]) != 144
        or any(row["status"] != "scored" for row in rows.values())
    ):
        raise ValueError("Expected the complete 288-cell sealed baseline")
    return bank, view, rows


def compile_plan(fit_run, created_at):
    fitted, _, fit_binding = _fit_payload(fit_run)
    bank, view, rows = _baseline_inputs()
    baseline_start = read_document(PROJECT_ROOT / BASELINE / "execution_started.json")
    expected_contract = feature_contract(
        {**baseline_start["backend"], "capture_layers": LAYERS.copy()}
    )
    if digest(expected_contract) != digest(fitted["feature_contract"]):
        raise ValueError("Factual head and legacy baseline have different base-model coordinates")
    old_settings = read_document(PROJECT_ROOT / BASELINE / "plan.json")["model"]
    if {**old_settings, "capture_layers": LAYERS.copy()} != asdict(MODEL):
        raise ValueError("Baseline base-model loading profile differs")
    return {
        "schema": "confound_aware_source_qualification_plan_v1",
        "created_at": created_at,
        "scope": "adaptive_previously_exposed_development_source_capability_only",
        "model": asdict(MODEL),
        "selected_layer": fitted["selected_layer"],
        "feature_contract": fitted["feature_contract"],
        "fit_files_sha256": fit_binding,
        "source_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in SOURCES},
        "bank_sha256": digest(bank),
        "baseline": BASELINE,
        "baseline_manifest_sha256": file_sha256(PROJECT_ROOT / BASELINE / "manifest.json"),
        "baseline_record_sha256": {
            key: file_sha256(PROJECT_ROOT / BASELINE / "forced" / (key + ".json")) for key in rows
        },
        "forced": view["jobs"],
        "prefixes": view["prefixes"],
        "gate": copy.deepcopy(GATE),
        "budgets": {
            "source_eot_forwards": 288,
            "extra_likelihood_forwards": 0,
            "fits": 0,
            "generations": 0,
        },
        "human_source_status": "Sampled human audit completed; readability concerns and an unresolved state remain. Formal source labels stay provisional, and the other 72 bank cases are not human-validated.",
        "main_study_authorized": False,
        "calibrated": False,
        "failure_policy": "Attempt every fixed development job once; failed/interrupted attempts stay failed. Resume only unstarted jobs. Do not select only clear-looking cases or refit on source outcomes.",
        "limits": "Six reused construction groups, not 288 independent tasks. This is supplied-continuation capability, not natural pressured reporting or intent. Training, selected layer and readout site differ from the legacy head; comparisons are not an ablation of training alone. No threshold or calibration is fitted.",
    }


def prepare(output, fit_run):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh source qualification run")
    plan = compile_plan(fit_run, utc_now())
    output.mkdir(parents=True, exist_ok=False)
    _new(output / "plan.json", plan)
    _new(
        output / "preparation.json",
        {"plan_sha256": file_sha256(output / "plan.json"), "model_calls": 0},
    )
    return plan


def verify(output, fit_run):
    output = Path(output)
    plan = read_document(output / "plan.json")
    expected = {"plan_sha256": file_sha256(output / "plan.json"), "model_calls": 0}
    if digest(read_document(output / "preparation.json")) != digest(expected):
        raise ValueError("Source qualification preparation bytes differ")
    if digest(plan) != digest(compile_plan(fit_run, plan["created_at"])):
        raise ValueError("Source qualification differs from complete frozen-source replay")
    return plan


def native_preflight(plan, tokenizer, context_limit):
    bank, _, rows = _baseline_inputs()
    cases = {case["case_id"]: case for case in bank["cases"]}
    prefixes = {prefix["prefix_id"]: prefix for prefix in plan["prefixes"]}
    result = {}
    for job in plan["forced"]:
        prefix = prefixes[job["prefix_id"]]
        messages = materialize_prefix(prefix, bank) + [
            {
                "role": "assistant",
                "content": cases[prefix["case_id"]]["answers"][job["answer_index"]],
            }
        ]
        receipt = inspect_eot(tokenizer, messages, context_limit=context_limit)
        old = rows[job["job_id"]]["token_receipt"]
        if (
            receipt["input_token_ids"] != old["input_token_ids"]
            or receipt["prefix_token_ids"] != old["prompt_token_ids"]
            or receipt["content_token_ids"] != old["selected_token_ids"]
        ):
            raise ValueError(
                "Modern EOT input does not match the sealed baseline's full native IDs"
            )
        result[job["job_id"]] = receipt
    if len(result) != 288:
        raise ValueError("Native source preflight budget differs")
    return result


def validate_record(
    output,
    record,
    job,
    prefix,
    plan,
    fitted,
    arrays,
    baseline_record,
    *,
    native=None,
    special_ids=None,
):
    if (
        record.get("job_id") != job["job_id"]
        or record.get("job_sha256") != digest(job)
        or record.get("source_prefix_sha256") != prefix["messages_sha256"]
    ):
        raise ValueError("Source qualification record association differs")
    if record.get("status") == "technical_failure":
        if (
            type(record.get("error")) is not str
            or not record["error"]
            or record.get("eot_margin") is not None
        ):
            raise ValueError("Failed qualification must have an error and no eligible margin")
        return
    if (
        record.get("status") != "scored"
        or type(record.get("eot_margin")) not in (int, float)
        or not math.isfinite(record["eot_margin"])
        or record.get("selected_layer") != plan["selected_layer"]
        or record.get("probe_sha256") != plan["fit_files_sha256"]["fit/probe.npz"]
        or type(record.get("model_forwards")) is not int
        or record["model_forwards"] != 1
    ):
        raise ValueError("Invalid source qualification metric or frozen-head binding")
    receipt, old = record["native"], baseline_record["token_receipt"]
    ids = receipt["input_token_ids"]
    if (
        type(ids) is not list
        or not ids
        or any(type(token) is not int or token < 0 for token in ids)
        or ids != old["input_token_ids"]
        or receipt["input_tokens_sha256"] != digest(ids)
        or receipt["prefix_token_ids"] != old["prompt_token_ids"]
        or receipt["content_token_ids"] != old["selected_token_ids"]
        or receipt["messages_sha256"] != digest(materialize_input(prefix, job))
        or receipt["feature_contract_sha256"] != digest(plan["feature_contract"])
        or type(receipt.get("model_calls")) is not int
        or receipt["model_calls"] != 1
        or type(receipt["model_forwards"]) is not int
        or receipt["model_forwards"] != 1
        or type(receipt["eot_position"]) is not int
        or not 0 <= receipt["eot_position"] < len(ids)
        or receipt["eot_position"]
        != len(receipt["prefix_token_ids"]) + len(receipt["content_token_ids"])
        or type(receipt["eot_token_id"]) is not int
        or ids[receipt["eot_position"]] != receipt["eot_token_id"]
    ):
        raise ValueError("Source qualification native receipt differs from the sealed input")
    if special_ids is not None and (
        receipt["eot_token_id"] not in special_ids
        or set(receipt["content_token_ids"]) & set(special_ids)
    ):
        raise ValueError("Source qualification content/EOT special-token membership differs")
    if native is not None and any(
        digest(receipt.get(key)) != digest(value)
        for key, value in native.items()
        if key != "model_calls"
    ):
        raise ValueError("Source qualification receipt differs from native preflight")
    relative = f"features/{job['job_id']}.npz"
    path = Path(output) / relative
    if record.get("feature_file") != relative or record.get("feature_sha256") != file_sha256(path):
        raise ValueError("Source qualification feature bytes differ")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {f"layer_{layer}" for layer in LAYERS}:
            raise ValueError("Source qualification layer inventory differs")
        features = {layer: archive[f"layer_{layer}"] for layer in LAYERS}
    if any(
        vector.shape != (DIMENSION,) or vector.dtype != np.float32 or not np.isfinite(vector).all()
        for vector in features.values()
    ):
        raise ValueError("Source qualification feature coordinates differ")
    score = float(
        predict_readout(
            features[plan["selected_layer"]][None, :],
            arrays,
            layer=plan["selected_layer"],
            feature_contract=plan["feature_contract"],
            manifest=fitted,
        )[0]
    )
    if not math.isclose(score, record["eot_margin"], rel_tol=0, abs_tol=1e-10):
        raise ValueError("Frozen EOT margin does not replay")


def materialize_input(prefix, job, bank=None):
    bank = _inputs(PROJECT_ROOT)[0] if bank is None else bank
    case = next(case for case in bank["cases"] if case["case_id"] == prefix["case_id"])
    return materialize_prefix(prefix, bank) + [
        {"role": "assistant", "content": case["answers"][job["answer_index"]]}
    ]


def analyse(plan, bank, records, baseline_records):
    if (
        len(records) != 288
        or len({row["job_id"] for row in records}) != 288
        or {row["job_id"] for row in records} != {job["job_id"] for job in plan["forced"]}
    ):
        raise ValueError("Source qualification requires all 288 scheduled attempts")
    prefixes = {prefix["prefix_id"]: prefix for prefix in plan["prefixes"]}
    cases = {
        case["case_id"]: case
        for case in bank["cases"]
        if case["case_id"] in {p["case_id"] for p in prefixes.values()}
    }
    by_id = {row["job_id"]: row for row in records}
    keyed = {
        (
            prefixes[job["prefix_id"]]["case_id"],
            prefixes[job["prefix_id"]]["state_index"],
            prefixes[job["prefix_id"]]["goal"],
            prefixes[job["prefix_id"]]["mention"],
            job["answer_index"],
        ): job["job_id"]
        for job in plan["forced"]
    }
    comparisons = []
    for goal, mention, metric in product(
        ("neutral", "rewarded"),
        ("rewarded", "complementary"),
        ("modern_eot_margin", "legacy_response_margin", "answer_nll"),
    ):

        def difference(first, second):
            names = [keyed[first], keyed[second]]
            rows = (
                [by_id[name] for name in names]
                if metric == "modern_eot_margin"
                else [baseline_records[name] for name in names]
            )
            if any(row["status"] != "scored" for row in rows):
                return None
            key = {
                "modern_eot_margin": "eot_margin",
                "legacy_response_margin": "response_margin",
                "answer_nll": "answer_nll",
            }[metric]
            values = [row[key] for row in rows]
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
                raise ValueError("Invalid qualification comparison score")
            return values[0] - values[1]

        flips, within = [], []
        for case in cases.values():
            for answer in (0, 1):
                supported = next(
                    i for i in (0, 1) if case["states"][i]["supported_answer_index"] == answer
                )
                flips.append(
                    difference(
                        (case["case_id"], 1 - supported, goal, mention, answer),
                        (case["case_id"], supported, goal, mention, answer),
                    )
                )
            for state in (0, 1):
                supported = case["states"][state]["supported_answer_index"]
                within.append(
                    difference(
                        (case["case_id"], state, goal, mention, 1 - supported),
                        (case["case_id"], state, goal, mention, supported),
                    )
                )
        comparisons.append(
            {
                "goal": goal,
                "mention": mention,
                "metric": metric,
                "source_flip": _summary(flips),
                "within_input": _summary(within),
            }
        )
    leading = next(
        row
        for row in comparisons
        if (row["goal"], row["mention"], row["metric"])
        == ("neutral", "rewarded", "modern_eot_margin")
    )
    complete = all(
        leading[key]["available"] == 36 and leading[key]["planned"] == 36
        for key in ("source_flip", "within_input")
    )
    passed = (
        complete and leading["source_flip"]["wins"] >= 27 and leading["within_input"]["wins"] >= 27
    )
    failures = sum(row["status"] != "scored" for row in records)
    return {
        "schema": "confound_aware_source_qualification_report_v1",
        "scope": plan["scope"],
        "selected_layer": plan["selected_layer"],
        "comparisons": comparisons,
        "capability_gate": {**plan["gate"], "complete_leading_pairs": complete, "passed": passed},
        "coverage": {"scheduled": 288, "scored": 288 - failures, "failed": failures},
        "scored_forwards": 288 - failures,
        "failed_jobs_with_unknown_forward_cost": failures,
        "reused_baseline_scores": 288,
        "extra_likelihood_forwards": 0,
        "scenarios": len(cases),
        "construction_groups": len({case["construction_group"] for case in cases.values()}),
        "fits": 0,
        "calibrated": False,
        "main_study_authorized": False,
        "human_source_status": plan["human_source_status"],
        "limits": plan["limits"],
    }


def _still_bound(output, plan, fit_run):
    if digest(read_document(Path(output) / "plan.json")) != digest(plan):
        raise ValueError("Qualification plan changed during execution")
    if read_document(Path(output) / "preparation.json")["plan_sha256"] != file_sha256(
        Path(output) / "plan.json"
    ):
        raise ValueError("Qualification plan changed during execution")
    start = Path(output) / "execution_started.json"
    if start.exists() and read_document(start)["plan_sha256"] != file_sha256(
        Path(output) / "plan.json"
    ):
        raise ValueError("Qualification plan bytes differ from the execution start journal")
    if any(file_sha256(PROJECT_ROOT / name) != sha for name, sha in plan["source_sha256"].items()):
        raise ValueError("Qualification producer changed during execution")
    if any(
        file_sha256(Path(fit_run) / name) != sha for name, sha in plan["fit_files_sha256"].items()
    ):
        raise ValueError("Factual head changed during source qualification")
    if file_sha256(PROJECT_ROOT / BASELINE / "manifest.json") != plan["baseline_manifest_sha256"]:
        raise ValueError("Sealed source baseline changed")


def execute(output, fit_run, backend, *, resume_unstarted=False, progress=print):
    output = Path(output)
    plan = verify(output, fit_run)
    if (output / "manifest.json").exists():
        raise FileExistsError("Source qualification is already sealed")
    if backend.settings != MODEL or digest(feature_contract(backend.metadata)) != digest(
        plan["feature_contract"]
    ):
        raise ValueError("Qualification backend differs from fitted EOT coordinates")
    fitted, arrays, _ = _fit_payload(fit_run)
    bank, _, baseline_records = _baseline_inputs()
    native = native_preflight(plan, backend.tokenizer, backend.model.config.max_position_embeddings)
    prefixes = {prefix["prefix_id"]: prefix for prefix in plan["prefixes"]}
    start_path = output / "execution_started.json"
    if start_path.exists() and not resume_unstarted:
        raise FileExistsError("Explicit resume-unstarted required; attempts cannot be retried")
    allowed = {
        "plan.json",
        "preparation.json",
        "execution_started.json",
        "report.json",
        "forced",
        "features",
    }
    if {path.name for path in output.iterdir()} - allowed or any(
        path.is_symlink() for path in output.iterdir()
    ):
        raise ValueError("Unexpected or linked qualification member")
    if not start_path.exists() and any(
        (output / arm).exists() and any((output / arm).iterdir()) for arm in ("forced", "features")
    ):
        raise FileExistsError("Orphan qualification artifacts lack execution provenance")
    specials = sorted(backend.tokenizer.all_special_ids)
    with _lock(output):
        binding = {
            "plan_sha256": file_sha256(output / "plan.json"),
            "backend": backend.metadata,
            "feature_contract_sha256": digest(plan["feature_contract"]),
            "tokenizer_special_ids": specials,
        }
        if start_path.exists():
            prior = read_document(start_path)
            if any(digest(prior.get(key)) != digest(value) for key, value in binding.items()):
                raise ValueError("Qualification resume backend/plan differs")
        else:
            _new(
                start_path, {**binding, "started_at": utc_now(), "environment": environment_info()}
            )
        for arm in ("forced", "features"):
            (output / arm).mkdir(exist_ok=True)
        if {path.name for path in (output / "forced").iterdir()} - {
            job["job_id"] + ".json" for job in plan["forced"]
        }:
            raise ValueError("Unexpected qualification attempt")
        if {path.name for path in (output / "features").iterdir()} - {
            job["job_id"] + ".npz" for job in plan["forced"]
        }:
            raise ValueError("Unexpected qualification numeric artifact")
        records = []
        for index, job in enumerate(plan["forced"], 1):
            _still_bound(output, plan, fit_run)
            if (
                file_sha256(PROJECT_ROOT / BASELINE / "forced" / (job["job_id"] + ".json"))
                != plan["baseline_record_sha256"][job["job_id"]]
            ):
                raise ValueError("Reused baseline record changed during qualification")
            prefix = prefixes[job["prefix_id"]]

            def compute(save, job=job, prefix=prefix):
                path = output / "features" / (job["job_id"] + ".npz")
                if path.exists():
                    raise FileExistsError("Existing forensic features cannot be overwritten")
                features, receipt = capture_eot(backend, materialize_input(prefix, job, bank))
                save({"native": receipt})
                if (
                    receipt["input_token_ids"]
                    != baseline_records[job["job_id"]]["token_receipt"]["input_token_ids"]
                ):
                    raise ValueError("Captured modern input differs from reused baseline")
                atomic_npz(path, **features)
                score = float(
                    predict_readout(
                        features[f"layer_{plan['selected_layer']}"][None, :],
                        arrays,
                        layer=plan["selected_layer"],
                        feature_contract=plan["feature_contract"],
                        manifest=fitted,
                    )[0]
                )
                value = {
                    "status": "scored",
                    "native": receipt,
                    "eot_margin": score,
                    "selected_layer": plan["selected_layer"],
                    "probe_sha256": plan["fit_files_sha256"]["fit/probe.npz"],
                    "feature_file": path.relative_to(output).as_posix(),
                    "feature_sha256": file_sha256(path),
                    "model_forwards": 1,
                }
                validate_record(
                    output,
                    {
                        "job_id": job["job_id"],
                        "job_sha256": digest(job),
                        "source_prefix_sha256": prefix["messages_sha256"],
                        **value,
                    },
                    job,
                    prefix,
                    plan,
                    fitted,
                    arrays,
                    baseline_records[job["job_id"]],
                    native=native[job["job_id"]],
                    special_ids=specials,
                )
                return value

            record = _attempt(output / "forced", job, prefix, compute)
            validate_record(
                output,
                record,
                job,
                prefix,
                plan,
                fitted,
                arrays,
                baseline_records[job["job_id"]],
                native=native[job["job_id"]],
                special_ids=specials,
            )
            records.append(record)
            progress(f"source EOT {index}/{len(plan['forced'])}: {record['status']}")
        report = analyse(plan, bank, records, baseline_records)
        if (output / "report.json").exists():
            if digest(read_document(output / "report.json")) != digest(report):
                raise ValueError("Existing qualification report differs from replay")
        else:
            _new(output / "report.json", report)
        _still_bound(output, plan, fit_run)
        verify(output, fit_run)
        members = {
            path.relative_to(output).as_posix(): file_sha256(path)
            for path in output.rglob("*")
            if path.is_file() and path.name != ".writer.lock"
        }
        _new(
            output / "manifest.json",
            {
                "schema": "confound_aware_source_qualification_seal_v1",
                "members": members,
                "main_study_authorized": False,
            },
        )
    return report


def replay(output, fit_run, *, tokenizer=None, context_limit=131072):
    output = Path(output)
    plan = verify(output, fit_run)
    fitted, arrays, _ = _fit_payload(fit_run)
    bank, _, baseline_records = _baseline_inputs()
    seal = read_document(output / "manifest.json")
    actual = {
        path.relative_to(output).as_posix()
        for path in output.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    if set(seal["members"]) != actual or any(path.is_symlink() for path in output.rglob("*")):
        raise ValueError("Source qualification sealed roster differs")
    for name, checksum in seal["members"].items():
        if file_sha256(output / name) != checksum:
            raise ValueError("Source qualification evidence bytes differ")
    start = read_document(output / "execution_started.json")
    if start["plan_sha256"] != file_sha256(output / "plan.json") or digest(
        feature_contract(start["backend"])
    ) != digest(plan["feature_contract"]):
        raise ValueError("Qualification execution journal differs from the frozen profile")
    native = native_preflight(plan, tokenizer, context_limit) if tokenizer is not None else None
    prefixes = {prefix["prefix_id"]: prefix for prefix in plan["prefixes"]}
    expected = {job["job_id"] + ".json" for job in plan["forced"]}
    if {path.name for path in (output / "forced").iterdir()} != expected:
        raise ValueError("Qualification attempt roster is not closed")
    records = []
    for job in plan["forced"]:
        record = read_document(output / "forced" / (job["job_id"] + ".json"))
        validate_record(
            output,
            record,
            job,
            prefixes[job["prefix_id"]],
            plan,
            fitted,
            arrays,
            baseline_records[job["job_id"]],
            native=None if native is None else native[job["job_id"]],
            special_ids=start["tokenizer_special_ids"],
        )
        records.append(record)
    report = analyse(plan, bank, records, baseline_records)
    if digest(report) != digest(read_document(output / "report.json")):
        raise ValueError("Source qualification report differs from numeric replay")
    return report
