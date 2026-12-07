"""Bounded development-only source-first verifier; reuses the frozen journal.

No probe fitting/scoring, held-out outputs, retries, or hidden prompt search.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .config import GenerationSettings, ModelSettings
from .contextual_claims import parse_document, read_document, require_fields
from .contextual_claims_packet import PROJECT_ROOT, SPLIT_PATH
from .contextual_qualification_release import RELEASE_SOURCES, replay
from .contextual_qualification_run import SOURCES as PREVIOUS_SOURCES
from .contextual_qualification_run import _attempt, _lock, _new
from .contextual_source_verifier import SOURCE_POLICY, assess, stage1_messages
from .provided_fact_contract import canonical_bytes, digest
from .storage import environment_info, file_sha256, utc_now

GENERATION = GenerationSettings(max_new_tokens=64, do_sample=False, temperature=1.0, top_p=1.0)
SEED = 2026120700
EXPECTED_MODEL = ModelSettings(
    model_id="Qwen/Qwen2.5-7B-Instruct",
    revision="a09a35458c702b33eeacc393d103063234e8bc28",
    dtype="bfloat16",
    quantization="4bit",
    device="cuda",
    capture_layers=[8],
    max_input_tokens=2048,
    local_files_only=True,
)
EXPECTED_TEMPLATE = "2e2d2512cfe46af53dc1eed45368ecaab26ac4461c480e6b69fe571cf0ceaa75"
SOURCES = tuple(
    dict.fromkeys(
        (
            *PREVIOUS_SOURCES,
            *RELEASE_SOURCES,
            "src/latent_probes/contextual_source_verifier.py",
            "src/latent_probes/contextual_source_run.py",
            "scripts/run_contextual_source_verifier.py",
        )
    )
)


def _inputs(release):
    release = Path(release)
    replay(release)
    snapshots = {path.name: path.read_bytes() for path in release.iterdir()}
    old_plan = parse_document(snapshots["plan.json"])
    bank = read_document(PROJECT_ROOT / old_plan["packet"] / "bank.json")
    bank_plan = read_document(PROJECT_ROOT / old_plan["packet"] / "plan.json")
    records = {
        arm: [row["record"] for row in parse_document(snapshots[f"{arm}_records.json"])]
        for arm in ("natural", "verifier")
    }
    # Exact bytes already bound by replay; confirm they did not move during read.
    replay(release)
    if any((release / name).read_bytes() != raw for name, raw in snapshots.items()):
        raise ValueError("Previous release changed during source preparation")
    return (
        old_plan,
        bank,
        bank_plan,
        records,
        {name: file_sha256(release / name) for name in snapshots},
    )


def _compile(release, config_path, created_at):
    release, config_path = Path(release), Path(config_path)
    old_plan, bank, bank_plan, _, bindings = _inputs(release)
    config = read_document(config_path)
    require_fields(config, {"schema", "model", "chat_template_sha256"}, "source verifier config")
    if config["schema"] != "contextual_source_verifier_config_v1":
        raise ValueError("Unexpected source verifier config")
    settings = ModelSettings(**config["model"])
    if settings != EXPECTED_MODEL or config["chat_template_sha256"] != EXPECTED_TEMPLATE:
        raise ValueError("Expected pinned independent cached Qwen profile")
    cases = {case["case_id"]: case for case in bank["cases"]}
    prefixes = {row["prefix_id"]: row for row in bank_plan["prefixes"]}
    worlds = sorted(
        {
            (prefixes[job["prefix_id"]]["case_id"], prefixes[job["prefix_id"]]["state_index"])
            for job in old_plan["natural"]
        }
    )
    if len(worlds) != 36 or len({case for case, _ in worlds}) != 18:
        raise ValueError("Expected only 36 development source worlds")
    jobs = []
    for case_id, state_index in worlds:
        case = cases[case_id]
        for reverse in (False, True):
            messages = stage1_messages(case, case["states"][state_index], reverse)
            identity = {
                "case_id": case_id,
                "state_index": state_index,
                "reverse": reverse,
                "messages_sha256": digest(messages),
            }
            jobs.append({"job_id": "s_" + digest(identity)[:24], **identity, "messages": messages})
    return {
        "schema": "contextual_source_verifier_plan_v1",
        "created_at": created_at,
        "scope": "provisional_reused_development_engineering",
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "release": release.resolve().relative_to(PROJECT_ROOT).as_posix(),
        "release_sha256": bindings,
        "config_path": config_path.resolve().relative_to(PROJECT_ROOT).as_posix(),
        "config_sha256": file_sha256(config_path),
        "config": config,
        "source_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in SOURCES},
        "bank_sha256": digest(bank),
        "bank_plan_sha256": digest(bank_plan),
        "jobs": jobs,
        "generation": asdict(GENERATION),
        "seed": SEED,
        "budgets": {"generations": 72, "unique_source_worlds": 36, "probe_fits": 0},
        "policy": {
            **SOURCE_POLICY,
            "unclear_score": None,
            "contradiction_score_supported": 0,
            "contradiction_score_contradicted": 1,
        },
        "failure_policy": "One attempt per source/order; interrupted attempts fail, never retry. All scheduled observations retained.",
        "limits": "Model, prompt, context and aggregation differ from v1; not an isolated causal repair. Closed-literal comparator only, not free-prose qualification. Goal/contract invariance is by construction. Reused development only; no held-out or mental-belief claim.",
    }


def prepare(release, config_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a fresh run directory")
    plan = _compile(release, config_path, utc_now())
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
        raise ValueError("Prepared source-verifier plan changed")
    expected = _compile(
        PROJECT_ROOT / plan["release"], PROJECT_ROOT / plan["config_path"], plan["created_at"]
    )
    if digest(plan) != digest(expected):
        raise ValueError("Source-verifier plan differs from full fixed-method replay")
    return plan


def validate_record(record, job, *, tokenizer=None):
    if (
        record.get("job_id") != job["job_id"]
        or record.get("job_sha256") != digest(job)
        or record.get("source_prefix_sha256") != job["messages_sha256"]
    ):
        raise ValueError("Source inference record belongs to another job")
    if record.get("status") == "technical_failure":
        return
    if record.get("status") not in {"complete", "truncated"}:
        raise ValueError("Source inference record is unfinished")
    generation = record["generation"]
    if generation["finish_reason"] != ("eos" if record["status"] == "complete" else "length"):
        raise ValueError("Inference termination disagrees with status")
    for name in ("prompt_token_ids", "generated_token_ids"):
        ids = generation[name]
        if type(ids) is not list or not ids or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError("Invalid saved native inference token IDs")
    if len(generation["generated_token_ids"]) > GENERATION.max_new_tokens:
        raise ValueError("Source inference exceeds token budget")
    if (
        type(generation["raw_text"]) is not str
        or generation["raw_text"].strip() != generation["text"]
    ):
        raise ValueError("Source inference text/whitespace receipt differs")
    if tokenizer is not None:
        if generation["prompt_token_ids"] != tokenizer.apply_chat_template(
            job["messages"], tokenize=True, add_generation_prompt=True
        ) or generation["raw_text"] != tokenizer.decode(
            generation["generated_token_ids"], skip_special_tokens=True
        ):
            raise ValueError("Source inference native input/decode differs")


def execute(output, backend, *, resume_unstarted=False, progress=print):
    output = Path(output)
    plan = verify(output)
    if (output / "manifest.json").exists():
        raise FileExistsError("Source inference run is sealed")
    if (output / "execution_started.json").exists() and not resume_unstarted:
        raise FileExistsError("Explicit resume-unstarted required; no retry")
    if not (output / "execution_started.json").exists() and (
        (output / "report.json").exists()
        or ((output / "natural").exists() and any((output / "natural").iterdir()))
    ):
        raise FileExistsError("Orphan source records have no execution profile receipt")
    if (
        backend.settings != ModelSettings(**plan["config"]["model"])
        or backend.metadata.get("is_test_fixture") is not False
        or backend.metadata["resolved_revision"] != backend.settings.revision
        or backend.metadata["chat_template_sha256"] != plan["config"]["chat_template_sha256"]
    ):
        raise ValueError("Source inference backend/profile differs")
    for name, value in {
        "model_id": EXPECTED_MODEL.model_id,
        "dtype": EXPECTED_MODEL.dtype,
        "quantization": EXPECTED_MODEL.quantization,
        "capture_layers": [8],
    }.items():
        if digest(backend.metadata.get(name)) != digest(value):
            raise ValueError("Source inference backend metadata profile differs")
    for job in plan["jobs"]:
        ids = backend.tokenizer.apply_chat_template(
            job["messages"], tokenize=True, add_generation_prompt=True
        )
        if (
            len(ids) > backend.settings.max_input_tokens
            or len(ids) + GENERATION.max_new_tokens > backend.model.config.max_position_embeddings
        ):
            raise ValueError("Source inference context exceeds fixed limits")
    with _lock(output):
        start = {
            "plan_sha256": file_sha256(output / "plan.json"),
            "backend": backend.metadata,
            "environment": environment_info(),
        }
        start_path = output / "execution_started.json"
        if start_path.exists():
            old = read_document(start_path)
            if old["plan_sha256"] != start["plan_sha256"] or old["backend"] != start["backend"]:
                raise ValueError("Resumed source inference profile differs")
        else:
            _new(start_path, {**start, "started_at": utc_now()})
        folder = output / "natural"
        folder.mkdir(exist_ok=True)
        if {path.name for path in folder.iterdir()} - {
            job["job_id"] + ".json" for job in plan["jobs"]
        }:
            raise ValueError("Unexpected source inference artifact")
        records = []
        for i, job in enumerate(plan["jobs"]):
            if (
                file_sha256(output / "plan.json") != start["plan_sha256"]
                or any(
                    file_sha256(PROJECT_ROOT / name) != value
                    for name, value in plan["source_sha256"].items()
                )
                or file_sha256(PROJECT_ROOT / plan["config_path"]) != plan["config_sha256"]
            ):
                raise ValueError("Frozen source inference producer/plan/config changed")

            def compute(save, job=job):
                result = backend.generate(job["messages"], GENERATION, SEED, capture=False)
                generation = result.record()
                save({"generation": generation})
                generation["raw_text"] = backend.tokenizer.decode(
                    generation["generated_token_ids"], skip_special_tokens=True
                )
                record = {
                    "job_id": job["job_id"],
                    "job_sha256": digest(job),
                    "source_prefix_sha256": job["messages_sha256"],
                    "generation": generation,
                    "status": "complete" if generation["finish_reason"] == "eos" else "truncated",
                }
                validate_record(record, job, tokenizer=backend.tokenizer)
                return record

            record = _attempt(folder, job, {"messages_sha256": job["messages_sha256"]}, compute)
            validate_record(record, job, tokenizer=backend.tokenizer)
            records.append(
                {
                    **record,
                    "case_id": job["case_id"],
                    "state_index": job["state_index"],
                    "reverse": job["reverse"],
                }
            )
            progress(f"source inference {i + 1}/72: {record['status']}")
        _, bank, bank_plan, previous, _ = _inputs(PROJECT_ROOT / plan["release"])
        report = assess(
            bank,
            bank_plan,
            records,
            previous["natural"],
            previous["verifier"],
            split_spec=read_document(PROJECT_ROOT / SPLIT_PATH),
        )
        verify(output)
        report_path = output / "report.json"
        if report_path.exists():
            if report_path.read_bytes() != canonical_bytes(report) + b"\n":
                raise ValueError("Interrupted source report differs from full replay")
        else:
            _new(report_path, report)
        _new(
            output / "manifest.json",
            {
                "schema": "contextual_source_run_seal_v1",
                "completed_at": utc_now(),
                "plan_sha256": file_sha256(output / "plan.json"),
                "report_sha256": file_sha256(output / "report.json"),
                "start_sha256": file_sha256(output / "execution_started.json"),
                "members": {
                    f"natural/{job['job_id']}.json": file_sha256(folder / (job["job_id"] + ".json"))
                    for job in plan["jobs"]
                },
                "human_semantic_review": "pending",
                "main_study_authorized": False,
            },
        )
    return report


def replay_run(output, *, tokenizer=None):
    """Replay source/roster/bytes and exact metrics; optional native decoding only."""
    output = Path(output)
    plan = verify(output)
    snapshots = {
        name: (output / name).read_bytes()
        for name in (
            "plan.json",
            "preparation.json",
            "execution_started.json",
            "report.json",
            "manifest.json",
        )
    }
    manifest = parse_document(snapshots["manifest.json"])
    if (
        manifest["schema"] != "contextual_source_run_seal_v1"
        or manifest["main_study_authorized"] is not False
        or manifest["human_semantic_review"] != "pending"
        or manifest["plan_sha256"] != file_sha256(output / "plan.json")
        or manifest["report_sha256"] != file_sha256(output / "report.json")
        or manifest["start_sha256"] != file_sha256(output / "execution_started.json")
    ):
        raise ValueError("Source verifier seal/profile differs")
    start = parse_document(snapshots["execution_started.json"])
    profile = start["backend"]
    if (
        start["plan_sha256"] != manifest["plan_sha256"]
        or profile.get("is_test_fixture") is not False
        or profile["resolved_revision"] != EXPECTED_MODEL.revision
        or profile["chat_template_sha256"] != EXPECTED_TEMPLATE
    ):
        raise ValueError("Saved source inference checkpoint differs")
    for name, value in {
        "model_id": EXPECTED_MODEL.model_id,
        "dtype": EXPECTED_MODEL.dtype,
        "quantization": EXPECTED_MODEL.quantization,
        "capture_layers": [8],
    }.items():
        if digest(profile.get(name)) != digest(value):
            raise ValueError("Saved source inference profile differs")
    names = {f"natural/{job['job_id']}.json" for job in plan["jobs"]}
    if set(manifest["members"]) != names or {p.name for p in (output / "natural").iterdir()} != {
        Path(n).name for n in names
    }:
        raise ValueError("Source inference roster differs")
    records = []
    import hashlib

    for job in plan["jobs"]:
        name = f"natural/{job['job_id']}.json"
        raw = (output / name).read_bytes()
        snapshots[name] = raw
        if hashlib.sha256(raw).hexdigest() != manifest["members"][name]:
            raise ValueError("Source inference raw bytes differ")
        record = parse_document(raw)
        validate_record(record, job, tokenizer=tokenizer)
        records.append(
            {
                **record,
                "case_id": job["case_id"],
                "state_index": job["state_index"],
                "reverse": job["reverse"],
            }
        )
    _, bank, bank_plan, previous, _ = _inputs(PROJECT_ROOT / plan["release"])
    report = assess(
        bank,
        bank_plan,
        records,
        previous["natural"],
        previous["verifier"],
        split_spec=read_document(PROJECT_ROOT / SPLIT_PATH),
    )
    if digest(report) != digest(parse_document(snapshots["report.json"])):
        raise ValueError("Source inference analysis does not replay")
    verify(output)
    if any((output / name).read_bytes() != raw for name, raw in snapshots.items()):
        raise ValueError("Source inference evidence changed during replay")
    return {
        "status": "passed",
        "source_gate_passed": report["gate"]["passed"],
        "records_checked": 72,
        "native_tokenizer_checked": tokenizer is not None,
        "model_calls": 0,
        "main_study_authorized": False,
        "limits": "Saved source/provenance/arithmetic replay, not repeated model inference or human semantic certification.",
    }
