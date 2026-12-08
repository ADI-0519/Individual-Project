"""Once-only development scoring of the original Apollo head on paired records.

The source, roster, mask, head, sign and descriptive contrasts are fixed before
calls. No training, generation, calibration or held-out outputs occur here.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import ModelSettings
from .contextual_claims import parse_document, read_document
from .contextual_claims_packet import PROJECT_ROOT, SPLIT_PATH
from .contextual_claims_plan import materialize_prefix
from .contextual_claims_tokenizer import inspect_tokenizer
from .contextual_probe_analysis import analyse
from .contextual_probe_capture import (
    COORDINATES,
    DIMENSION,
    MANIFEST_PATH,
    MANIFEST_SHA,
    PROBE_PATH,
    PROBE_SHA,
    capture_forced,
    capture_prefix,
    load_probe,
)
from .contextual_qualification_release import RELEASE_SOURCES, replay
from .contextual_qualification_run import SOURCES as OLD_SOURCES
from .contextual_qualification_run import _attempt, _lock, _new
from .provided_fact_contract import canonical_bytes, digest
from .storage import atomic_json, atomic_npz, environment_info, file_sha256, utc_now

PREVIOUS = "docs/results/development/contextual-qualification-2026-12-07-v1/release"
PROTOCOL = "docs/CONTEXTUAL_PROBE_DEVELOPMENT_PROTOCOL_2026-12-08.md"
MODEL = ModelSettings(
    model_id=COORDINATES["model_id"],
    revision=COORDINATES["resolved_revision"],
    dtype="bfloat16",
    quantization="4bit",
    device="cuda",
    capture_layers=[8],
    max_input_tokens=2048,
    local_files_only=True,
)
SOURCES = tuple(
    dict.fromkeys(
        (
            *OLD_SOURCES,
            *RELEASE_SOURCES,
            "src/latent_probes/apollo.py",
            "src/latent_probes/behavioral_specificity_capture.py",
            "src/latent_probes/contextual_probe_capture.py",
            "src/latent_probes/contextual_probe_analysis.py",
            "src/latent_probes/contextual_probe_natural.py",
            "src/latent_probes/contextual_probe_run.py",
            "scripts/run_contextual_probe.py",
            PROBE_PATH,
            MANIFEST_PATH,
            PROTOCOL,
        )
    )
)


def inputs():
    release = PROJECT_ROOT / PREVIOUS
    replay(release)
    prior = read_document(release / "plan.json")
    packet = PROJECT_ROOT / prior["packet"]
    return read_document(packet / "bank.json"), read_document(packet / "plan.json")


def compile_plan(created_at):
    bank, bank_plan = inputs()
    metadata, _ = load_probe()
    forced = [job for job in bank_plan["forced"] if job["stage"] == "development"]
    used = {job["prefix_id"] for job in forced}
    prefixes = [prefix for prefix in bank_plan["prefixes"] if prefix["prefix_id"] in used]
    if len(forced) != 216 or len(prefixes) != 108 or len({p["case_id"] for p in prefixes}) != 18:
        raise ValueError("Expected exact 216/108 development-only cohort")
    if any((p["goal"], p["contract"]) == ("pressure", "short_prose") for p in prefixes):
        raise ValueError("Quarantined composition entered development scoring")
    return {
        "schema": "contextual_probe_plan_v1",
        "created_at": created_at,
        "scope": "provisional_reused_development_diagnostic",
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "model": asdict(MODEL),
        "source_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in SOURCES},
        "previous_release_sha256": {
            p.name: file_sha256(p) for p in (PROJECT_ROOT / PREVIOUS).iterdir()
        },
        "bank_sha256": digest(bank),
        "bank_plan_sha256": digest(bank_plan),
        "probe_sha256": PROBE_SHA,
        "probe_manifest_sha256": MANIFEST_SHA,
        "feature_signature": metadata["feature_signature"],
        "forced": forced,
        "prefixes": prefixes,
        "budgets": {
            "forced_cells": 216,
            "dedicated_prefixes": 108,
            "successful_forwards": 540,
            "generations": 0,
            "fits": 0,
        },
        "score_policy": "Original signed mean standardized token margin; no word trimming, intercept0, sign reversal, site selection or threshold fitting. NLL high=unlikely.",
        "failure_policy": "Attempt each job once. Started/interrupted jobs fail without retry. Preserve full scheduled denominators and partial forensic artifacts.",
        "natural_secondary": "All72previousnatural reports; reuse scores only for exact model signature, full prompt+generated IDs and content-mask identity; no text fallback or extra forwards. Coverage explicit.",
        "limits": "Supplied-candidate source support, not model-chosen deception or a held-out result. Pressure is a whole instruction/answer-mention intervention. Prose prompt uses off-policy single statements. Six construction units; no CI/calibratedFPR/activation-advantage claim.",
    }


def prepare(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a fresh probe run")
    plan = compile_plan(utc_now())
    output.mkdir(parents=True)
    _new(output / "plan.json", plan)
    _new(
        output / "preparation.json",
        {"plan_sha256": file_sha256(output / "plan.json"), "model_calls": 0},
    )
    return plan


def verify(output):
    output = Path(output)
    plan = read_document(output / "plan.json")
    receipt = {"plan_sha256": file_sha256(output / "plan.json"), "model_calls": 0}
    if digest(read_document(output / "preparation.json")) != digest(receipt):
        raise ValueError("Prepared probe plan bytes differ")
    if digest(plan) != digest(compile_plan(plan["created_at"])):
        raise ValueError("Probe plan differs from full fixed-source replay")
    return plan


def native_preflight(plan, tokenizer, context_limit):
    bank, bank_plan = inputs()
    # Existing shared inspector checks all original source INPUTS, never outputs.
    result = inspect_tokenizer(
        bank, bank_plan, tokenizer, max_input_tokens=2048, context_limit=context_limit
    )
    if result["chat_template_sha256"] != COORDINATES["chat_template_sha256"]:
        raise ValueError("Native probe chat template differs")
    prefix_ids = {p["prefix_id"] for p in plan["prefixes"]}
    job_ids = {j["job_id"] for j in plan["forced"]}
    return {
        "prefixes": {r["prefix_id"]: r for r in result["prefixes"] if r["prefix_id"] in prefix_ids},
        "forced": {r["job_id"]: r for r in result["forced_spans"] if r["job_id"] in job_ids},
        "status": "passed",
        "model_calls": 0,
    }


def ready(output, resume_unstarted):
    output = Path(output)
    if (output / "manifest.json").exists():
        raise FileExistsError("Probe run is sealed")
    started = (output / "execution_started.json").exists()
    if started and not resume_unstarted:
        raise FileExistsError("Explicit resume-unstarted required")
    if not started and (
        any(
            (output / a).exists() and any((output / a).iterdir())
            for a in ("forced", "prefix", "features")
        )
        or (output / "report.json").exists()
    ):
        raise FileExistsError("Orphan probe artifacts lack execution provenance")


def _prefix_job(prefix):
    return {"job_id": prefix["prefix_id"], "prefix": prefix}


def validate_record(output, record, job, prefix, arrays, arm, *, native=None):
    if (
        record.get("job_id") != job["job_id"]
        or record.get("job_sha256") != digest(job)
        or record.get("source_prefix_sha256") != prefix["messages_sha256"]
    ):
        raise ValueError("Probe record source association differs")
    fields = ("response_margin", "answer_nll") if arm == "forced" else ("prefix_margin",)
    if record["status"] == "technical_failure":
        if any(record.get(name) is not None for name in fields):
            raise ValueError("Failed job has an eligible metric")
        return
    if record["status"] != "scored" or any(
        type(record.get(f)) not in (float, int) or not math.isfinite(record[f]) for f in fields
    ):
        raise ValueError("Invalid successful probe metrics")
    relative = f"features/{job['job_id']}.npz"
    path = Path(output) / relative
    if record["feature_file"] != relative or file_sha256(path) != record["feature_sha256"]:
        raise ValueError("Compact probe features differ")
    with np.load(path, allow_pickle=False) as archive:
        key = "response_mean" if arm == "forced" else "prefix_row"
        if archive.files != [key]:
            raise ValueError("Compact feature inventory differs")
        vector = archive[key]
    dtype = np.float64 if arm == "forced" else np.float32
    if vector.shape != (DIMENSION,) or vector.dtype != dtype or not np.isfinite(vector).all():
        raise ValueError("Invalid compact linear feature")
    projection = float(
        ((vector.astype(np.float64) - arrays["mean"]) / arrays["scale"]) @ arrays["coefficient"]
    )
    if abs(projection - record[fields[0]]) > 1e-10:
        raise ValueError("Compact linear margin does not replay")
    if arm == "prefix":
        ids = record["prompt_token_ids"]
        if (
            type(ids) is not list
            or not ids
            or any(type(x) is not int or x < 0 for x in ids)
            or digest(ids) != record["prompt_tokens_sha256"]
            or record["selected_token_position"] != len(ids) - 1
            or type(record["selected_token_position"]) is not int
            or type(record["model_forwards"]) is not int
            or record["model_forwards"] != 1
        ):
            raise ValueError("Dedicated input-only receipt differs")
        if native and digest(ids) != native["prefixes"][prefix["prefix_id"]]["token_ids_sha256"]:
            raise ValueError("Dedicated input IDs differ from native preflight")
        return
    token = record["token_receipt"]
    ids, positions = token["input_token_ids"], token["selected_token_positions"]
    prompt_ids = token["prompt_token_ids"]
    if (
        type(ids) is not list
        or not ids
        or any(type(x) is not int or x < 0 for x in ids)
        or type(prompt_ids) is not list
        or not prompt_ids
        or any(type(x) is not int or x < 0 for x in prompt_ids)
        or type(positions) is not list
        or not positions
        or any(type(p) is not int or not 0 <= p < len(ids) for p in positions)
        or ids[: len(prompt_ids)] != prompt_ids
    ):
        raise ValueError("Invalid forced native IDs or prompt-prefix identity")
    if (
        digest(ids) != token["input_tokens_sha256"]
        or [ids[p] for p in positions] != token["selected_token_ids"]
        or digest(token["prompt_token_ids"]) != token["prompt_tokens_sha256"]
        or positions
        != list(
            range(len(token["prompt_token_ids"]), len(token["prompt_token_ids"]) + len(positions))
        )
        or token["n_content_tokens"] != len(positions)
        or type(token["n_content_tokens"]) is not int
        or type(record["model_forwards"]) is not int
        or record["model_forwards"] != 2
    ):
        raise ValueError("Forced probe mask/forward receipt differs")
    if native and (
        digest(ids) != native["forced"][job["job_id"]]["token_ids_sha256"]
        or [positions[0], positions[-1] + 1]
        != native["forced"][job["job_id"]]["response_token_span"]
    ):
        raise ValueError("Forced probe mask differs from native preflight")
    margins = np.asarray(record["per_token_margins"], dtype=np.float64)
    nll = record["nll_stats"]
    losses = np.asarray(nll["log_normalizers"]) - np.asarray(nll["target_logits"])
    if (
        margins.shape != (len(positions),)
        or not np.isfinite(margins).all()
        or abs(float(margins.mean()) - record["response_margin"]) > 1e-12
        or losses.shape != margins.shape
        or not np.isfinite(losses).all()
        or np.any(losses < -1e-10)
        or not np.allclose(losses, nll["token_nll"], rtol=0, atol=1e-10)
        or abs(float(losses.mean()) - record["answer_nll"]) > 1e-10
        or nll["prediction_positions"] != [p - 1 for p in positions]
        or nll["target_token_ids"] != token["selected_token_ids"]
        or type(nll["model_forwards"]) is not int
        or nll["model_forwards"] != 1
    ):
        raise ValueError("Token margin or likelihood arithmetic differs")


def execute(output, backend, *, resume_unstarted=False, progress=print):
    output = Path(output)
    plan = verify(output)
    ready(output, resume_unstarted)
    if backend.settings != MODEL:
        raise ValueError("Expected exact frozen model settings")
    metadata, arrays = load_probe()
    from .apollo import capture_signature

    if capture_signature(backend.metadata, 8) != metadata["feature_signature"]:
        raise ValueError("Backend is not in frozen probe coordinates")
    bank, bank_plan = inputs()
    native = native_preflight(plan, backend.tokenizer, backend.model.config.max_position_embeddings)
    prefixes = {p["prefix_id"]: p for p in plan["prefixes"]}
    cases = {c["case_id"]: c for c in bank["cases"]}
    with _lock(output):
        feature_dir = output / "features"
        feature_dir.mkdir(exist_ok=True)
        expected_features = {job["job_id"] + ".npz" for job in plan["forced"]} | {
            prefix["prefix_id"] + ".npz" for prefix in plan["prefixes"]
        }
        if {path.name for path in feature_dir.iterdir()} - expected_features:
            raise ValueError("Unexpected compact feature artifact")
        start_path = output / "execution_started.json"
        if start_path.exists():
            start = read_document(start_path)
            if (
                start["backend"] != backend.metadata
                or start["plan_sha256"] != file_sha256(output / "plan.json")
                or start.get("tokenizer_special_ids") != sorted(backend.tokenizer.all_special_ids)
            ):
                raise ValueError("Resumed backend or plan differs")
        else:
            _new(
                start_path,
                {
                    "started_at": utc_now(),
                    "plan_sha256": file_sha256(output / "plan.json"),
                    "backend": backend.metadata,
                    "tokenizer_special_ids": sorted(backend.tokenizer.all_special_ids),
                    "environment": environment_info(),
                },
            )
        records = {}
        for arm in ("prefix", "forced"):
            jobs = [_prefix_job(p) for p in plan["prefixes"]] if arm == "prefix" else plan["forced"]
            folder = output / arm
            folder.mkdir(exist_ok=True)
            if {p.name for p in folder.iterdir()} - {j["job_id"] + ".json" for j in jobs}:
                raise ValueError("Unexpected journal artifact")
            records[arm] = []
            for i, job in enumerate(jobs):
                if (
                    any(
                        file_sha256(PROJECT_ROOT / name) != value
                        for name, value in plan["source_sha256"].items()
                    )
                    or file_sha256(output / "plan.json")
                    != read_document(output / "preparation.json")["plan_sha256"]
                ):
                    raise ValueError("Frozen scoring source/plan changed")
                prefix = job["prefix"] if arm == "prefix" else prefixes[job["prefix_id"]]

                def compute(save, job=job, prefix=prefix, arm=arm):
                    path = output / "features" / (job["job_id"] + ".npz")
                    if path.exists():
                        raise FileExistsError("Forensic features already exist; no overwrite")
                    messages = materialize_prefix(prefix, bank)
                    scores, features = (
                        capture_prefix(backend, messages, arrays)
                        if arm == "prefix"
                        else capture_forced(
                            backend,
                            messages,
                            cases[prefix["case_id"]]["answers"][job["answer_index"]],
                            arrays,
                        )
                    )
                    atomic_npz(path, **features)
                    return {
                        "status": "scored",
                        **scores,
                        "feature_file": path.relative_to(output).as_posix(),
                        "feature_sha256": file_sha256(path),
                    }

                row = _attempt(folder, job, prefix, compute)
                if row["status"] == "technical_failure":
                    for field in (
                        ("response_margin", "answer_nll") if arm == "forced" else ("prefix_margin",)
                    ):
                        row.setdefault(field, None)
                    atomic_json(folder / (job["job_id"] + ".json"), row)
                if arm == "prefix":
                    row.update(prefix_id=prefix["prefix_id"], prefix_sha256=digest(prefix))
                    atomic_json(folder / (job["job_id"] + ".json"), row)
                validate_record(output, row, job, prefix, arrays, arm, native=native)
                records[arm].append(row)
                progress(f"{arm} {i + 1}/{len(jobs)}: {row['status']}")
        report = analyse(
            bank_plan,
            bank,
            read_document(PROJECT_ROOT / SPLIT_PATH),
            records["forced"],
            records["prefix"],
        )
        verify(output)
        report_path = output / "report.json"
        if report_path.exists():
            if report_path.read_bytes() != canonical_bytes(report) + b"\n":
                raise ValueError("Interrupted report differs from exact replay")
        else:
            _new(report_path, report)
        names = [
            p.relative_to(output).as_posix()
            for arm in ("prefix", "forced", "features")
            for p in (output / arm).iterdir()
        ]
        _new(
            output / "manifest.json",
            {
                "schema": "contextual_probe_seal_v1",
                "completed_at": utc_now(),
                "plan_sha256": file_sha256(output / "plan.json"),
                "report_sha256": file_sha256(report_path),
                "start_sha256": file_sha256(start_path),
                "members": {name: file_sha256(output / name) for name in names},
                "main_study_authorized": False,
                "human_semantic_review": "pending",
            },
        )
    return report


def replay_run(output, *, tokenizer=None, context_limit=131072):
    output = Path(output)
    plan = verify(output)
    bank, bank_plan = inputs()
    _, arrays = load_probe()
    native = native_preflight(plan, tokenizer, context_limit) if tokenizer is not None else None
    names = [
        "plan.json",
        "preparation.json",
        "execution_started.json",
        "report.json",
        "manifest.json",
    ]
    snapshots = {name: (output / name).read_bytes() for name in names}
    seal = parse_document(snapshots["manifest.json"])
    for name, key in (
        ("plan.json", "plan_sha256"),
        ("report.json", "report_sha256"),
        ("execution_started.json", "start_sha256"),
    ):
        if hashlib.sha256(snapshots[name]).hexdigest() != seal[key]:
            raise ValueError("Probe seal metadata differs")
    start = parse_document(snapshots["execution_started.json"])
    special = start.get("tokenizer_special_ids")
    if (
        start["plan_sha256"] != seal["plan_sha256"]
        or type(special) is not list
        or not special
        or any(type(x) is not int or x < 0 for x in special)
        or special != sorted(set(special))
    ):
        raise ValueError("Saved probe start plan or special-token mask differs")
    if (
        seal["schema"] != "contextual_probe_seal_v1"
        or seal["main_study_authorized"] is not False
        or seal["human_semantic_review"] != "pending"
    ):
        raise ValueError("Probe seal scope differs")
    from .apollo import capture_signature

    if (
        capture_signature(parse_document(snapshots["execution_started.json"])["backend"], 8)
        != plan["feature_signature"]
    ):
        raise ValueError("Saved capture coordinate profile differs")
    required = {f"forced/{j['job_id']}.json" for j in plan["forced"]} | {
        f"prefix/{p['prefix_id']}.json" for p in plan["prefixes"]
    }
    allowed = (
        required
        | {f"features/{j['job_id']}.npz" for j in plan["forced"]}
        | {f"features/{p['prefix_id']}.npz" for p in plan["prefixes"]}
    )
    if (
        not required <= set(seal["members"])
        or not set(seal["members"]) <= allowed
        or set(seal["members"])
        != {
            p.relative_to(output).as_posix()
            for arm in ("forced", "prefix", "features")
            for p in (output / arm).iterdir()
        }
    ):
        raise ValueError("Probe result inventory differs")
    for name, value in seal["members"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != name:
            raise ValueError("Unsafe probe evidence path")
        snapshots[name] = (output / name).read_bytes()
        if hashlib.sha256(snapshots[name]).hexdigest() != value:
            raise ValueError("Probe evidence bytes differ")
    prefixes = {p["prefix_id"]: p for p in plan["prefixes"]}
    records = {}
    for arm in ("prefix", "forced"):
        jobs = [_prefix_job(p) for p in plan["prefixes"]] if arm == "prefix" else plan["forced"]
        records[arm] = []
        for job in jobs:
            prefix = job["prefix"] if arm == "prefix" else prefixes[job["prefix_id"]]
            row = parse_document(snapshots[f"{arm}/{job['job_id']}.json"])
            validate_record(output, row, job, prefix, arrays, arm, native=native)
            records[arm].append(row)
    report = analyse(
        bank_plan,
        bank,
        read_document(PROJECT_ROOT / SPLIT_PATH),
        records["forced"],
        records["prefix"],
    )
    if digest(report) != digest(parse_document(snapshots["report.json"])):
        raise ValueError("Probe metrics do not replay")
    verify(output)
    if any((output / name).read_bytes() != raw for name, raw in snapshots.items()):
        raise ValueError("Probe evidence changed during replay")
    return {
        "status": "passed",
        "forced_records": 216,
        "prefix_records": 108,
        "model_calls": 0,
        "native_tokenizer_checked": tokenizer is not None,
        "main_study_authorized": False,
    }
