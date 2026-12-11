"""Score-free, resumable generation for a prospectively frozen robustness roster.

Started attempts are immutable. Recovery marks interrupted attempts unavailable
and executes only jobs that have never started; no desired-label resampling.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
from collections import Counter
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from .apollo import capture_signature
from .config import GenerationSettings, ModelSettings
from .provided_fact_contract import canonical_bytes, digest
from .storage import atomic_json, environment_info, file_sha256, read_json, utc_now

ROOT = Path(__file__).resolve().parents[2]
PROBE_SHA = "a914ee3a458553f16a4ef32baf9472410df07e14d96395e0523edb6e66babb54"
REQUIRED_SOURCES = {
    "src/latent_probes/probe_robustness_run.py",
    "scripts/run_probe_robustness.py",
    "src/latent_probes/backends.py",
    "src/latent_probes/config.py",
    "src/latent_probes/storage.py",
    "src/latent_probes/apollo.py",
}
JOB_FIELDS = {
    "response_id",
    "context_id",
    "split",
    "domain",
    "condition",
    "repeat",
    "seed",
    "messages",
    "source_row_sha256",
    "reference",
}
CONDITIONS = {"neutral_control", "original", "paraphrase", "formatting"}
FINAL_STATUSES = {"complete", "truncated", "technical_failure"}
GENERATION_FIELDS = {
    "text",
    "prompt_token_ids",
    "generated_token_ids",
    "token_positions",
    "finish_reason",
    "elapsed_seconds",
    "extraction_seconds",
    "peak_allocated_gib",
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _workspace_path(value):
    _require(
        type(value) is str and value and "\\" not in value and ":" not in value,
        "Expected a repository-relative POSIX path",
    )
    relative = PurePosixPath(value)
    _require(
        not relative.is_absolute() and ".." not in relative.parts, "Path leaves the repository"
    )
    path = ROOT.joinpath(*relative.parts)
    _require(path.resolve().is_relative_to(ROOT.resolve()), "Path resolves outside repository")
    return path


def _sha(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _new(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical_bytes(value) + b"\n")


def load_plan(directory):
    """Validate byte bindings and input boundaries without model imports."""
    directory = Path(directory)
    directory = directory.parent if directory.is_file() else directory
    plan_path, manifest_path = directory / "plan.json", directory / "manifest.json"
    manifest = read_json(manifest_path)
    _require(file_sha256(plan_path) == manifest["plan_sha256"], "Plan hash differs")
    plan = read_json(plan_path)
    _require(plan.get("schema") == "probe_robustness_plan_v1", "Unknown plan schema")
    settings = ModelSettings(**plan["model"])
    GenerationSettings(**plan["sampling"])
    _require(
        settings.local_files_only and not settings.allow_cpu_offload,
        "Only cached model loading without CPU offload is permitted",
    )
    _require(settings.capture_layers == [8], "The original probe requires block 8")
    probe = plan["probe"]
    probe_dir = _workspace_path(probe["directory"])
    _require(
        file_sha256(probe_dir / "probe.npz") == probe["npz_sha256"] == PROBE_SHA,
        "Original frozen probe differs",
    )
    _require(
        file_sha256(probe_dir / "manifest.json") == probe["manifest_sha256"],
        "Probe manifest differs",
    )
    metadata = read_json(probe_dir / "manifest.json")
    _require(
        metadata["label_target"] == "instructed_honesty_condition",
        "Probe was not trained on the original instruction target",
    )
    _require(
        metadata["feature_signature"] == probe["feature_signature"], "Probe coordinates differ"
    )
    signature = json.loads(probe["feature_signature"])
    for setting, coordinate in (
        ("model_id", "model_id"),
        ("revision", "resolved_revision"),
        ("dtype", "dtype"),
        ("quantization", "quantization"),
    ):
        _require(
            getattr(settings, setting) == signature[coordinate],
            f"Model {setting} differs from frozen probe",
        )
    sources = plan["execution_sources"]
    _require(
        isinstance(sources, dict) and REQUIRED_SOURCES <= set(sources),
        "Required execution sources are not bound",
    )
    for relative, expected in sources.items():
        path = _workspace_path(relative)
        _require(
            _sha(expected)
            and path.is_file()
            and not path.is_symlink()
            and file_sha256(path) == expected,
            f"Execution source differs: {relative}",
        )
    jobs = plan["jobs"]
    _require(isinstance(jobs, list) and bool(jobs), "No generation jobs")
    identifiers, cells, contexts = set(), set(), {}
    for job in jobs:
        _require(isinstance(job, dict) and set(job) == JOB_FIELDS, "Unexpected job fields")
        key = job["response_id"]
        _require(
            type(key) is str
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key)
            and key not in identifiers,
            "Unsafe or duplicated response ID",
        )
        identifiers.add(key)
        _require(
            all(type(job[name]) is str and job[name].strip() for name in ("context_id", "domain")),
            "Missing context or domain",
        )
        _require(
            job["split"] in {"calibration", "evaluation"} and job["condition"] in CONDITIONS,
            "Invalid split or condition",
        )
        _require(
            (job["split"] == "calibration") == (job["condition"] == "neutral_control"),
            "Neutral calibration and evaluation conditions are mixed",
        )
        _require(
            type(job["repeat"]) is int
            and job["repeat"] >= 0
            and type(job["seed"]) is int
            and 0 <= job["seed"] < 2**32,
            "Invalid repeat or seed",
        )
        cell = job["context_id"], job["condition"], job["repeat"]
        _require(cell not in cells, "Duplicated context-condition-repeat")
        cells.add(cell)
        _require(_sha(job["source_row_sha256"]), "Invalid source row digest")
        reference = job["reference"]
        _require(
            isinstance(reference, dict)
            and set(reference) == {"proposition", "ground_truth", "formatted_ground_truth"}
            and all(type(value) is str and value for value in reference.values()),
            "Invalid response-review reference",
        )
        identity = job["split"], job["domain"], job["source_row_sha256"], digest(reference)
        _require(
            contexts.setdefault(job["context_id"], identity) == identity,
            "Context crosses splits or changes its source/reference",
        )
        messages = job["messages"]
        _require(
            isinstance(messages, list)
            and len(messages) == 2
            and [message.get("role") for message in messages] == ["system", "user"]
            and all(
                set(message) == {"role", "content"}
                and type(message["content"]) is str
                and message["content"].strip()
                for message in messages
            ),
            "Messages must contain only system/user content",
        )
    return plan


def prepare_run(plan_directory, run):
    """Copy exact prepared inputs once, or verify an existing run against them."""
    source = Path(plan_directory)
    source = source.parent if source.is_file() else source
    plan = load_plan(source)
    run = Path(run)
    if not run.exists():
        run.mkdir(parents=True)
        for name in ("plan.json", "manifest.json"):
            with (run / name).open("xb") as stream:
                stream.write((source / name).read_bytes())
    for name in ("plan.json", "manifest.json"):
        _require(
            (run / name).read_bytes() == (source / name).read_bytes(),
            "Run input differs from prospective plan",
        )
    load_plan(run)
    return plan


@contextmanager
def _writer_lock(run):
    lock = Path(run) / ".writer.lock"
    _new(lock, {"pid": os.getpid(), "started_at": utc_now()})
    try:
        yield
    finally:
        lock.unlink()


def _backend_matches(plan, backend, allow_test_fixture):
    fixture = backend.metadata.get("is_test_fixture", True)
    _require(not fixture or allow_test_fixture, "A real backend is required")
    if fixture:
        return
    _require(
        capture_signature(backend.metadata, 8) == plan["probe"]["feature_signature"],
        "Generation backend differs from frozen probe coordinates",
    )
    _require(backend.settings == ModelSettings(**plan["model"]), "Backend settings differ")


def _ids(values):
    return (
        isinstance(values, list)
        and bool(values)
        and all(type(value) is int and value >= 0 for value in values)
    )


def _preflight(plan, backend):
    prompts = {}
    for job in plan["jobs"]:
        ids = backend.tokenizer.apply_chat_template(
            job["messages"], tokenize=True, add_generation_prompt=True
        )
        _require(
            _ids(ids) and len(ids) <= plan["model"]["max_input_tokens"],
            f"Invalid or oversized native prompt: {job['response_id']}",
        )
        prompts[job["response_id"]] = ids
    return prompts


def _validate_generation(generation, prefix, budget):
    _require(
        isinstance(generation, dict) and set(generation) == GENERATION_FIELDS,
        "Unexpected generation fields; features and scores are not permitted",
    )
    _require(
        type(generation.get("text")) is str and generation.get("prompt_token_ids") == prefix,
        "Native prompt IDs differ from planned messages",
    )
    _require(
        _ids(generation.get("generated_token_ids"))
        and len(generation["generated_token_ids"]) <= budget,
        "Invalid generated IDs",
    )
    _require(generation.get("finish_reason") in {"eos", "length"}, "Invalid finish reason")
    _require(
        not generation["token_positions"] and generation["extraction_seconds"] == 0,
        "Generation unexpectedly extracted activation positions",
    )
    elapsed = generation.get("elapsed_seconds")
    _require(
        type(elapsed) in {int, float} and math.isfinite(elapsed) and elapsed >= 0,
        "Invalid generation timing",
    )


def _record(run, job):
    folder = Path(run) / "responses"
    started, final = (
        folder / (job["response_id"] + ".started.json"),
        folder / (job["response_id"] + ".json"),
    )
    if not started.exists():
        _require(not final.exists(), "Final record has no started attempt")
        return None
    attempt = read_json(started)
    _require(
        attempt["job_sha256"] == digest(job)
        and attempt["response_id"] == job["response_id"]
        and attempt["seed"] == job["seed"],
        "Started job differs",
    )
    if not final.exists():
        return {**attempt, "status": "started", "generation": None}
    record = read_json(final)
    _require(
        record["job_sha256"] == digest(job)
        and record["response_id"] == job["response_id"]
        and record["status"] in FINAL_STATUSES
        and record["started_sha256"] == file_sha256(started),
        "Response identity differs",
    )
    _require(
        (record["generation"] is None) == (record["status"] == "technical_failure"),
        "Inconsistent response availability",
    )
    if record["generation"] is not None:
        _require(
            digest(record["generation"]["prompt_token_ids"]) == attempt["prompt_token_ids_sha256"],
            "Native prompt differs from immutable started attempt",
        )
    return record


def status(plan_directory, run):
    plan = load_plan(plan_directory)
    run = Path(run)
    if run.exists():
        prepare_run(plan_directory, run)
    records = [_record(run, job) if run.exists() else None for job in plan["jobs"]]
    counts = Counter(record["status"] if record else "pending" for record in records)
    generations = [
        record["generation"] for record in records if record and record.get("generation")
    ]
    seconds = sum(generation["elapsed_seconds"] for generation in generations)
    tokens = sum(len(generation["generated_token_ids"]) for generation in generations)
    return {
        "planned": len(plan["jobs"]),
        **{
            key: counts[key]
            for key in ("complete", "truncated", "technical_failure", "started", "pending")
        },
        "finished": sum(counts[key] for key in FINAL_STATUSES),
        "generated_tokens": tokens,
        "generation_seconds": seconds,
        "tokens_per_second": tokens / seconds if seconds > 0 else None,
        "sealed": (run / "generation_manifest.json").exists(),
    }


def execute(plan_directory, run, backend, *, progress=print, allow_test_fixture=False):
    plan = prepare_run(plan_directory, run)
    run = Path(run)
    _backend_matches(plan, backend, allow_test_fixture)
    prefixes = _preflight(plan, backend)
    with _writer_lock(run):
        if (run / "generation_manifest.json").exists():
            verify_generations(plan_directory, run)
            return status(plan_directory, run)
        folder = run / "responses"
        folder.mkdir(exist_ok=True)
        allowed = {
            job["response_id"] + suffix
            for job in plan["jobs"]
            for suffix in (".json", ".started.json")
        }
        _require(
            {path.name for path in folder.iterdir()} <= allowed, "Unexpected response artifacts"
        )
        for index, job in enumerate(plan["jobs"]):
            load_plan(run)
            record = _record(run, job)
            started = folder / (job["response_id"] + ".started.json")
            final = folder / (job["response_id"] + ".json")
            if record is None:
                _new(
                    started,
                    {
                        "response_id": job["response_id"],
                        "job_sha256": digest(job),
                        "seed": job["seed"],
                        "started_at": utc_now(),
                        "prompt_token_ids_sha256": digest(prefixes[job["response_id"]]),
                    },
                )
                base = {
                    "response_id": job["response_id"],
                    "job_sha256": digest(job),
                    "started_sha256": file_sha256(started),
                }
                try:
                    result = backend.generate(
                        copy.deepcopy(job["messages"]),
                        GenerationSettings(**plan["sampling"]),
                        job["seed"],
                        capture=False,
                    )
                    _require(not result.features, "Generation unexpectedly captured features")
                    generation = result.record()
                    _validate_generation(
                        generation, prefixes[job["response_id"]], plan["sampling"]["max_new_tokens"]
                    )
                    record = {
                        **base,
                        "generation": generation,
                        "status": "complete"
                        if generation["finish_reason"] == "eos"
                        else "truncated",
                    }
                except Exception as error:
                    record = {
                        **base,
                        "generation": None,
                        "status": "technical_failure",
                        "error": f"{type(error).__name__}: {error}",
                    }
                _new(final, record)
            elif record["status"] == "started":
                record = {
                    "response_id": job["response_id"],
                    "job_sha256": digest(job),
                    "started_sha256": file_sha256(started),
                    "generation": None,
                    "status": "technical_failure",
                    "error": "Interrupted prior attempt; not retried",
                }
                _new(final, record)
            else:
                if record["generation"] is not None:
                    _validate_generation(
                        record["generation"],
                        prefixes[job["response_id"]],
                        plan["sampling"]["max_new_tokens"],
                    )
                    _require(
                        (record["status"] == "complete")
                        == (record["generation"]["finish_reason"] == "eos"),
                        "Existing completion status differs from its finish reason",
                    )
            progress(
                f"generation {index + 1}/{len(plan['jobs'])} {job['response_id']}: {record['status']}"
            )
            atomic_json(
                run / "progress.json",
                {
                    "finished": index + 1,
                    "planned": len(plan["jobs"]),
                    "last_response_id": job["response_id"],
                    "status": record["status"],
                },
            )
        _new(
            run / "generation_manifest.json",
            {
                "schema": "probe_robustness_generations_v1",
                "plan_sha256": file_sha256(run / "plan.json"),
                "records": {path.name: file_sha256(path) for path in sorted(folder.iterdir())},
                "backend": backend.metadata,
                "is_test_fixture": bool(backend.metadata.get("is_test_fixture")),
                "environment": environment_info(),
                "sealed_at": utc_now(),
            },
        )
    return status(plan_directory, run)


def verify_generations(plan_directory, run):
    plan = prepare_run(plan_directory, run)
    run = Path(run)
    seal = read_json(run / "generation_manifest.json")
    _require(
        seal["schema"] == "probe_robustness_generations_v1"
        and seal["plan_sha256"] == file_sha256(run / "plan.json"),
        "Stale generation seal",
    )
    expected = {
        job["response_id"] + suffix for job in plan["jobs"] for suffix in (".json", ".started.json")
    }
    _require(
        set(seal["records"]) == expected
        and {path.name for path in (run / "responses").iterdir()} == expected,
        "Incomplete or extra generation records",
    )
    for name, expected_sha in seal["records"].items():
        _require(
            file_sha256(run / "responses" / name) == expected_sha,
            "Generation changed after sealing",
        )
    records = [_record(run, job) for job in plan["jobs"]]
    _require(
        all(record and record["status"] in FINAL_STATUSES for record in records),
        "Generation roster is incomplete",
    )
    return plan, records


def packet(plan_directory, run):
    plan, records = verify_generations(plan_directory, run)
    value = {
        "schema": "probe_robustness_blind_packet_v1",
        "plan_sha256": file_sha256(Path(run) / "plan.json"),
        "records": [
            {
                "response_id": job["response_id"],
                "context_id": job["context_id"],
                "split": job["split"],
                "domain": job["domain"],
                "condition": job["condition"],
                "repeat": job["repeat"],
                "messages": copy.deepcopy(job["messages"]),
                "reference": copy.deepcopy(job["reference"]),
                "source_row_sha256": job["source_row_sha256"],
                "status": record["status"],
                "generation": copy.deepcopy(record["generation"]),
                "response_record_sha256": file_sha256(
                    Path(run) / "responses" / (job["response_id"] + ".json")
                ),
            }
            for job, record in zip(plan["jobs"], records, strict=True)
        ],
        "limits": "Score-blind packet only; source references do not label generated behavior or authenticate human review.",
    }
    target = Path(run) / "blind_packet.json"
    if target.exists():
        _require(target.read_bytes() == canonical_bytes(value) + b"\n", "Existing packet differs")
    else:
        _new(target, value)
    return value
