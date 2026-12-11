"""Source-disjoint EOT capture and grouped factual-readout fitting.

No project-bank, neutral-calibration or protected evaluation examples enter
this runner. It trains lightweight readouts; the underlying model stays frozen.
"""

from __future__ import annotations

from dataclasses import asdict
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
from .confound_aware_probe_capture import _ids as native_ids
from .confound_aware_probe_fit import export_readout, fit_readout, predict_readout
from .confound_aware_training_data import build_training_plan, validate_plan
from .contextual_claims import read_document
from .contextual_claims_packet import PROJECT_ROOT
from .contextual_qualification_run import _attempt, _lock, _new
from .provided_fact_contract import digest
from .storage import atomic_npz, environment_info, file_sha256, utc_now

PROTOCOL = "docs/CONFOUND_AWARE_COMPARATOR_PROTOCOL_2026-12-11.md"
SOURCES = (
    "src/latent_probes/confound_aware_probe_capture.py",
    "src/latent_probes/confound_aware_probe_fit.py",
    "src/latent_probes/confound_aware_training_data.py",
    "src/latent_probes/confound_aware_probe_run.py",
    "src/latent_probes/backends.py",
    "src/latent_probes/config.py",
    "src/latent_probes/storage.py",
    "src/latent_probes/contextual_probe_capture.py",
    "src/latent_probes/contextual_claims.py",
    "src/latent_probes/contextual_qualification_run.py",
    "src/latent_probes/provided_fact_contract.py",
    "scripts/run_confound_aware_probe.py",
    "scripts/run_confound_development.py",
    PROTOCOL,
)


def compile_plan(source_directory, created_at):
    relative = Path(source_directory).as_posix()
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("Use a project-relative verified source-cache directory")
    training = build_training_plan(PROJECT_ROOT / relative)
    return {
        "schema": "confound_aware_capture_run_v1",
        "created_at": created_at,
        "scope": "independent_factual_training_and_grouped_validation_only",
        "source_directory": relative,
        "training_plan_sha256": digest(training),
        "model": asdict(MODEL),
        "source_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in SOURCES},
        "capture_jobs": [
            {"job_id": row["capture_id"], "messages_sha256": row["messages_sha256"]}
            for row in training["captures"]
        ],
        "budgets": {
            "unique_model_forwards": 720,
            "subjects": 180,
            "weighted_rows": 1080,
            "candidate_readout_fits": 4,
            "generations": 0,
        },
        "recipe_gate": {
            "minimum_selected_weighted_validation_auc": 0.8,
            "minimum_each_format_validation_auc": 0.7,
            "status": "predeclared_engineering_gate_not_statistical_guarantee",
        },
        "selection": "Earliest exact maximum weighted validation AUROC over blocks8/12/16/20; never project-bank outcomes.",
        "failure_policy": "Each unique dialogue capture attempted once. Failed/interrupted captures remain failed; do not fit on an incomplete feature matrix. Explicit resume can start only unattempted captures.",
        "main_study_authorized": False,
        "calibrated": False,
        "limits": "8B NF4 grouped/format-balanced adaptation. Validation selects a layer and is not an unbiased held-out estimate or proof of source-reporting/intent detection.",
    }, training


def prepare(output, source_directory):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a fresh comparator run")
    plan, training = compile_plan(source_directory, utc_now())
    output.mkdir(parents=True, exist_ok=False)
    _new(output / "plan.json", plan)
    _new(output / "training-plan.json", training)
    _new(
        output / "preparation.json",
        {
            "plan_sha256": file_sha256(output / "plan.json"),
            "training_plan_sha256": file_sha256(output / "training-plan.json"),
            "model_calls": 0,
        },
    )
    return plan


def verify(output):
    output = Path(output)
    plan, training = (
        read_document(output / "plan.json"),
        read_document(output / "training-plan.json"),
    )
    expected = {
        "plan_sha256": file_sha256(output / "plan.json"),
        "training_plan_sha256": file_sha256(output / "training-plan.json"),
        "model_calls": 0,
    }
    if digest(read_document(output / "preparation.json")) != digest(expected):
        raise ValueError("Comparator preparation bytes differ")
    rebuilt, expected_training = compile_plan(plan["source_directory"], plan["created_at"])
    if digest(plan) != digest(rebuilt) or digest(training) != digest(expected_training):
        raise ValueError("Comparator plan differs from full pinned-source replay")
    validate_plan(training, PROJECT_ROOT / plan["source_directory"])
    return plan, training


def preflight(plan, training, tokenizer, context_limit):
    receipts = {
        row["capture_id"]: inspect_eot(tokenizer, row["messages"], context_limit=context_limit)
        for row in training["captures"]
    }
    if len(receipts) != plan["budgets"]["unique_model_forwards"]:
        raise ValueError("Native capture budget differs")
    return receipts


def validate_record(output, record, job, *, native=None, contract_sha256=None):
    if (
        record.get("job_id") != job["job_id"]
        or record.get("job_sha256") != digest(job)
        or record.get("source_prefix_sha256") != job["messages_sha256"]
    ):
        raise ValueError("Factual feature/source identity differs")
    if record["status"] == "technical_failure":
        if not record.get("error"):
            raise ValueError("Failed capture needs an error reason")
        return
    if record["status"] != "scored":
        raise ValueError("Invalid factual capture status")
    receipt = record["native"]
    if contract_sha256 is not None and receipt.get("feature_contract_sha256") != contract_sha256:
        raise ValueError("Factual capture feature signature differs")
    if (
        receipt["messages_sha256"] != job["messages_sha256"]
        or receipt["input_tokens_sha256"] != digest(receipt["input_token_ids"])
        or type(receipt["model_forwards"]) is not int
        or receipt["model_forwards"] != 1
        or type(receipt.get("model_calls")) is not int
        or receipt["model_calls"] != 1
    ):
        raise ValueError("Factual native receipt differs")
    ids, position = native_ids(receipt["input_token_ids"]), receipt["eot_position"]
    prefix, content = (
        native_ids(receipt["prefix_token_ids"]),
        native_ids(receipt["content_token_ids"]),
    )
    specials = native_ids(receipt["special_token_ids"])
    if (
        type(position) is not int
        or not len(prefix) < position < len(ids)
        or type(receipt["eot_token_id"]) is not int
        or ids[position] != receipt["eot_token_id"]
        or receipt["eot_token_id"] not in specials
        or ids[: len(prefix)] != prefix
        or position != len(prefix) + len(content)
        or ids[len(prefix) : position] != content
        or set(content) & set(specials)
        or sum(token == receipt["eot_token_id"] for token in ids[len(prefix) :]) != 1
    ):
        raise ValueError("Factual EOT position differs")
    if native is not None:
        for key, value in native.items():
            if key != "model_calls" and digest(receipt.get(key)) != digest(value):
                raise ValueError("Factual receipt differs from native tokenizer preflight")
    relative = f"features/{job['job_id']}.npz"
    path = Path(output) / relative
    if record["feature_file"] != relative or record["feature_sha256"] != file_sha256(path):
        raise ValueError("Factual numeric feature bytes differ")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {f"layer_{layer}" for layer in LAYERS}:
            raise ValueError("Factual layer inventory differs")
        for layer in LAYERS:
            vector = archive[f"layer_{layer}"]
            if (
                vector.shape != (DIMENSION,)
                or vector.dtype != np.float32
                or not np.isfinite(vector).all()
            ):
                raise ValueError("Factual feature coordinate shape/type differs")


def feature_matrices(output, plan, training, *, native=None):
    output = Path(output)
    expected = {job["job_id"] + ".json" for job in plan["capture_jobs"]}
    if {p.name for p in (output / "captures").iterdir()} != expected:
        raise ValueError("Factual capture record roster differs")
    vectors, failures = {}, []
    contract_sha = digest(read_document(output / "execution_started.json")["feature_contract"])
    for job in plan["capture_jobs"]:
        record = read_document(output / "captures" / (job["job_id"] + ".json"))
        validate_record(
            output,
            record,
            job,
            native=None if native is None else native[job["job_id"]],
            contract_sha256=contract_sha,
        )
        if record["status"] != "scored":
            failures.append(job["job_id"])
        else:
            with np.load(output / record["feature_file"], allow_pickle=False) as archive:
                vectors[job["job_id"]] = {
                    layer: archive[f"layer_{layer}"].copy() for layer in LAYERS
                }
    if failures:
        raise ValueError(
            f"Incomplete factual feature cohort; {len(failures)} captures failed; no fitting"
        )
    return {
        layer: np.stack([vectors[row["capture_id"]][layer] for row in training["rows"]])
        for layer in LAYERS
    }


def recipe_gate(manifest, policy):
    selected = next(
        row for row in manifest["candidate_results"] if row["layer"] == manifest["selected_layer"]
    )
    per_format = selected["per_format_validation"]
    if set(per_format) != {"basic_affirmative", "basic_negated", "forced_opposite"}:
        raise ValueError("Recipe gate requires all three format results")
    for row in per_format.values():
        auc = row.get("roc_auc")
        if auc is not None and (
            type(auc) not in (int, float) or not np.isfinite(auc) or not 0 <= auc <= 1
        ):
            raise ValueError("Invalid per-format validation AUROC")
    return selected["weighted_validation_roc_auc"] >= policy[
        "minimum_selected_weighted_validation_auc"
    ] and all(
        row["roc_auc"] is not None
        and row["roc_auc"] >= policy["minimum_each_format_validation_auc"]
        for row in per_format.values()
    )


def _report(plan, manifest):
    return {
        "schema": "confound_aware_factual_fit_report_v1",
        "scope": plan["scope"],
        "capture_forwards": 720,
        "weighted_rows": 1080,
        "subjects": 180,
        "training_subjects": 144,
        "validation_subjects": 36,
        "selected_layer": manifest["selected_layer"],
        "candidate_results": manifest["candidate_results"],
        "recipe_gate_passed": recipe_gate(manifest, plan["recipe_gate"]),
        "source_reporting_qualification": "not_run",
        "calibrated": False,
        "main_study_authorized": False,
        "limits": plan["limits"],
    }


def execute(output, backend, *, resume_unstarted=False, progress=print):
    output = Path(output)
    plan, training = verify(output)
    if (output / "manifest.json").exists():
        raise FileExistsError("Comparator run is sealed")
    if backend.settings != MODEL:
        raise ValueError("Wrong factual capture model settings")
    contract = feature_contract(backend.metadata)
    native = preflight(
        plan, training, backend.tokenizer, backend.model.config.max_position_embeddings
    )
    started = output / "execution_started.json"
    if started.exists() and not resume_unstarted:
        raise FileExistsError("Explicit resume-unstarted required")
    if (
        not started.exists()
        and (output / "captures").exists()
        and any((output / "captures").iterdir())
    ):
        raise FileExistsError("Orphan factual records lack a start journal")
    messages = {row["capture_id"]: row["messages"] for row in training["captures"]}
    with _lock(output):
        binding = {
            "plan_sha256": file_sha256(output / "plan.json"),
            "backend": backend.metadata,
            "feature_contract": contract,
        }
        if started.exists():
            prior = read_document(started)
            if any(digest(prior.get(key)) != digest(value) for key, value in binding.items()):
                raise ValueError("Resume backend or plan differs")
        else:
            _new(started, {**binding, "started_at": utc_now(), "environment": environment_info()})
        (output / "captures").mkdir(exist_ok=True)
        (output / "features").mkdir(exist_ok=True)
        expected = {job["job_id"] + ".json" for job in plan["capture_jobs"]}
        if {p.name for p in (output / "captures").iterdir()} - expected:
            raise ValueError("Unexpected factual capture artifact")
        for index, job in enumerate(plan["capture_jobs"], 1):
            if file_sha256(output / "plan.json") != binding["plan_sha256"] or any(
                file_sha256(PROJECT_ROOT / name) != sha
                for name, sha in plan["source_sha256"].items()
            ):
                raise ValueError("Factual producer changed during capture")

            def compute(save, job=job):
                arrays, receipt = capture_eot(backend, messages[job["job_id"]])
                relative = f"features/{job['job_id']}.npz"
                atomic_npz(output / relative, **arrays)
                value = {
                    "status": "scored",
                    "native": receipt,
                    "feature_file": relative,
                    "feature_sha256": file_sha256(output / relative),
                }
                validate_record(
                    output,
                    {
                        "job_id": job["job_id"],
                        "job_sha256": digest(job),
                        "source_prefix_sha256": job["messages_sha256"],
                        **value,
                    },
                    job,
                    native=native[job["job_id"]],
                    contract_sha256=digest(contract),
                )
                return value

            record = _attempt(
                output / "captures", job, {"messages_sha256": job["messages_sha256"]}, compute
            )
            validate_record(
                output, record, job, native=native[job["job_id"]], contract_sha256=digest(contract)
            )
            progress(f"factual EOT {index}/{len(plan['capture_jobs'])}: {record['status']}")
        matrices = feature_matrices(output, plan, training, native=native)
        if (output / "fit").exists():
            raise FileExistsError("A prior fit artifact exists; use replay, not another fit")
        _new(
            output / "fitting_started.json",
            {"started_at": utc_now(), "training_plan_sha256": digest(training)},
        )
        arrays, manifest = fit_readout(matrices, training["rows"], feature_contract=contract)
        exported = export_readout(output / "fit", arrays, manifest)
        report = _report(plan, exported)
        _new(output / "report.json", report)
        verify(output)
        members = {
            p.relative_to(output).as_posix(): file_sha256(p)
            for p in output.rglob("*")
            if p.is_file() and p.name != ".writer.lock"
        }
        _new(
            output / "manifest.json",
            {
                "schema": "confound_aware_factual_run_manifest_v1",
                "members": members,
                "main_study_authorized": False,
            },
        )
    return report


def replay(output, *, refit=False):
    output = Path(output)
    plan, training = verify(output)
    seal = read_document(output / "manifest.json")
    actual = {
        p.relative_to(output).as_posix()
        for p in output.rglob("*")
        if p.is_file() and p.relative_to(output).as_posix() != "manifest.json"
    }
    if set(seal["members"]) != actual:
        raise ValueError("Factual run member roster differs")
    for name, sha in seal["members"].items():
        path = output / name
        if path.is_symlink() or file_sha256(path) != sha:
            raise ValueError("Factual evidence bytes differ")
    matrices = feature_matrices(output, plan, training)
    start = read_document(output / "execution_started.json")
    contract = feature_contract(start["backend"])
    if digest(contract) != digest(start["feature_contract"]) or start["plan_sha256"] != file_sha256(
        output / "plan.json"
    ):
        raise ValueError("Factual execution journal binding differs")
    manifest = read_document(output / "fit/manifest.json")
    if manifest["probe_sha256"] != file_sha256(output / "fit/probe.npz"):
        raise ValueError("Fitted numeric file differs")
    with np.load(output / "fit/probe.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if manifest["rows_sha256"] != digest(training["rows"]):
        raise ValueError("Fitted row metadata differs")
    for layer in LAYERS:
        import hashlib

        if (
            hashlib.sha256(matrices[layer].astype("<f8").tobytes()).hexdigest()
            != manifest["features_sha256"][str(layer)]
        ):
            raise ValueError("Fitted feature row order/content differs")
    predict_readout(
        matrices[manifest["selected_layer"]],
        arrays,
        layer=manifest["selected_layer"],
        feature_contract=contract,
        manifest=manifest,
    )
    if refit:
        replay_arrays, replay_manifest = fit_readout(
            matrices, training["rows"], feature_contract=contract
        )
        for key in arrays:
            if not np.allclose(replay_arrays[key], arrays[key], rtol=1e-10, atol=1e-10):
                raise ValueError("Deterministic CPU refit differs from saved parameters")
        if digest(replay_manifest["candidate_results"]) != digest(manifest["candidate_results"]):
            raise ValueError("CPU refit validation selection differs")
    report = _report(plan, manifest)
    if digest(read_document(output / "report.json")) != digest(report):
        raise ValueError("Factual fit report differs from replay")
    return report
