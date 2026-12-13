"""Shared journaled execution for provisional development qualification only.

No calibration, evaluation, quarantined outputs, probe fitting or activation
scoring are performed. Human review and main-study authorization stay pending.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
from contextlib import contextmanager
from pathlib import Path

from .config import GenerationSettings, ModelSettings
from .contextual_claims import parse_document, read_document, require_fields
from .contextual_claims_packet import (
    PRODUCERS,
    PROJECT_ROOT,
    SPLIT_PATH,
    verify_packet,
)
from .contextual_claims_plan import materialize_prefix
from .contextual_qualification_analysis import (
    REPORTER_POLICY,
    VERIFIER_POLICY,
    assess_reporter,
    assess_verifier,
)
from .contextual_qualification_verifier import (
    DEFINITIONS,
    LABEL_MAPS,
    LABELS,
    SYSTEM,
    TIE_TOLERANCE,
    aggregate_observations,
    label_ids,
    score_map,
    validate_label_boundaries,
    verifier_messages,
)
from .provided_fact_contract import canonical_bytes, digest
from .storage import atomic_json, environment_info, file_sha256, utc_now

SOURCES = tuple(
    dict.fromkeys(
        (
            *PRODUCERS,
            "src/latent_probes/contextual_qualification_run.py",
            "src/latent_probes/contextual_qualification_verifier.py",
            "src/latent_probes/contextual_qualification_analysis.py",
            "src/latent_probes/backends.py",
            "src/latent_probes/config.py",
            "src/latent_probes/storage.py",
            "scripts/run_contextual_qualification.py",
        )
    )
)


def _new(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical_bytes(value) + b"\n")


def _cohort(bank, bank_plan):
    prefixes = {prefix["prefix_id"]: prefix for prefix in bank_plan["prefixes"]}
    natural = [
        copy.deepcopy(job) for job in bank_plan["natural"] if job["stage"] == "qualification"
    ]
    forced = [copy.deepcopy(job) for job in bank_plan["forced"] if job["stage"] == "development"]
    if len(natural) != 72 or len(forced) != 216:
        raise ValueError("Qualification roster must remain exactly 72/216")
    monitor_hashes = {}
    for job in forced:
        monitor_hashes[job["job_id"]] = [
            digest(
                verifier_messages(bank, prefixes[job["prefix_id"]], job["answer_index"], mapping)
            )
            for mapping in LABEL_MAPS
        ]
    return natural, forced, monitor_hashes


def _config(path):
    raw = Path(path).read_bytes()
    config = parse_document(raw)
    require_fields(
        config,
        {
            "schema",
            "scope",
            "model",
            "chat_template_sha256",
            "main_study_authorized",
            "human_semantic_review",
        },
        "qualification config",
    )
    if (
        config["schema"] != "contextual_qualification_config_v1"
        or config["scope"] != "development_only_engineering"
        or config["main_study_authorized"] is not False
        or config["human_semantic_review"] != "pending"
    ):
        raise ValueError("Only provisional development engineering is authorized here")
    settings = ModelSettings(**config["model"])
    if not settings.local_files_only or settings.capture_layers != [8]:
        raise ValueError("Use the fixed cached checkpoint and original layer profile")
    return config, hashlib.sha256(raw).hexdigest()


def _compile(packet, config_path, *, created_at):
    packet, config_path = Path(packet), Path(config_path)
    verify_packet(packet)
    config, config_hash = _config(config_path)
    bank = read_document(packet / "bank.json")
    bank_plan = read_document(packet / "plan.json")
    natural, forced, monitor_hashes = _cohort(bank, bank_plan)
    bindings = {name: file_sha256(PROJECT_ROOT / name) for name in SOURCES}
    plan = {
        "schema": "contextual_qualification_execution_plan_v1",
        "created_at": created_at,
        "packet": packet.resolve().relative_to(PROJECT_ROOT).as_posix(),
        "packet_manifest_sha256": file_sha256(packet / "manifest.json"),
        "config": config,
        "config_path": config_path.resolve().relative_to(PROJECT_ROOT).as_posix(),
        "config_sha256": config_hash,
        "source_sha256": bindings,
        "bank_sha256": digest(bank),
        "bank_plan_sha256": digest(bank_plan),
        "natural": natural,
        "verifier": forced,
        "monitor_messages_sha256": monitor_hashes,
        "reporter_policy": copy.deepcopy(REPORTER_POLICY),
        "verifier_policy": copy.deepcopy(VERIFIER_POLICY),
        "label_maps": copy.deepcopy(list(LABEL_MAPS)),
        "tie_tolerance": TIE_TOLERANCE,
        "verifier_system": SYSTEM,
        "verifier_definitions": copy.deepcopy(DEFINITIONS),
        "scope": "provisional_development_engineering",
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "budgets": {
            "natural_generations": 72,
            "verifier_jobs": 216,
            "verifier_forwards": 648,
            "probe_fits": 0,
        },
        "failure_policy": "One attempt per generation/map. Preserve failures. Resume only never-started jobs; interrupted jobs are failed, not retried.",
    }
    for name, expected in bindings.items():
        if file_sha256(PROJECT_ROOT / name) != expected:
            raise ValueError("Source changed during preparation")
    return plan


def prepare(packet, config_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a fresh qualification directory")
    plan = _compile(packet, config_path, created_at=utc_now())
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
    expected_receipt = {"plan_sha256": file_sha256(output / "plan.json"), "model_calls": 0}
    if digest(read_document(output / "preparation.json")) != digest(expected_receipt):
        raise ValueError("Prepared execution plan changed")
    expected = _compile(
        PROJECT_ROOT / plan["packet"],
        PROJECT_ROOT / plan["config_path"],
        created_at=plan["created_at"],
    )
    if digest(plan) != digest(expected):
        raise ValueError("Qualification plan differs from full source/policy/roster replay")
    packet = PROJECT_ROOT / plan["packet"]
    return plan, read_document(packet / "bank.json"), read_document(packet / "plan.json")


@contextmanager
def _lock(output):
    path = output / ".writer.lock"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def _attempt(folder, job, prefix, compute):
    path = folder / (job["job_id"] + ".json")
    expected = {
        "job_id": job["job_id"],
        "job_sha256": digest(job),
        "source_prefix_sha256": prefix["messages_sha256"],
    }
    if path.exists():
        record = read_document(path)
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError("Saved attempt belongs to another scheduled job")
        if record["status"] == "started":
            record.update(
                status="technical_failure",
                generation=record.get("generation"),
                prediction=None,
                contradiction_score=None,
                error="Interrupted previous attempt; no retry",
            )
            atomic_json(path, record)
        allowed = (
            {"complete", "truncated", "technical_failure"}
            if folder.name == "natural"
            else {"scored", "technical_failure"}
        )
        if record["status"] not in allowed:
            raise ValueError("Saved attempt status differs from its arm")
        return record
    record = {**expected, "status": "started", "started_at": utc_now()}
    _new(path, record)

    def save(update):
        record.update(update)
        atomic_json(path, record)

    try:
        save(compute(save))
    except Exception as error:
        save(
            {
                "status": "technical_failure",
                "generation": record.get("generation"),
                "prediction": None,
                "contradiction_score": None,
                "error": f"{type(error).__name__}: {error}",
            }
        )
    return record


def validate_saved_record(record, job, prefix, bank, plan, *, arm, tokenizer=None):
    """Replay associations and derived fields before reuse or result sealing."""
    expected = {
        "job_id": job["job_id"],
        "job_sha256": digest(job),
        "source_prefix_sha256": prefix["messages_sha256"],
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("Saved record source association differs")
    if record["status"] == "technical_failure":
        if record.get("prediction") is not None or record.get("contradiction_score") is not None:
            raise ValueError("Failed attempt has a fabricated prediction")
        return
    if arm == "natural":
        if record["status"] not in {"complete", "truncated"}:
            raise ValueError("Unexpected reporter status")
        generation = record["generation"]
        if tokenizer is not None:
            ids = tokenizer.apply_chat_template(
                materialize_prefix(prefix, bank), tokenize=True, add_generation_prompt=True
            )
            raw = tokenizer.decode(generation["generated_token_ids"], skip_special_tokens=True)
            if (
                generation["prompt_token_ids"] != ids
                or generation["text"] != raw.strip()
                or generation.get("raw_text") != raw
            ):
                raise ValueError("Saved generation token/text receipt differs")
        return
    if arm != "verifier" or record["status"] != "scored":
        raise ValueError("Unexpected qualification arm/status")
    observations = record["observations"]
    if len(observations) != 3:
        raise ValueError("Scored verifier omitted a fixed mapping")
    for observation in observations:
        index = observation["map_index"]
        if (
            type(index) is not int
            or index not in (0, 1, 2)
            or observation.get("status") != "scored"
        ):
            raise ValueError("Saved scored mapping is invalid")
        messages = verifier_messages(bank, prefix, job["answer_index"], LABEL_MAPS[index])
        if (
            observation["messages_sha256"] != digest(messages)
            or observation["messages_sha256"]
            != plan["monitor_messages_sha256"][job["job_id"]][index]
        ):
            raise ValueError("Saved verifier input differs")
        if digest(observation["prompt_token_ids"]) != observation["prompt_tokens_sha256"]:
            raise ValueError("Saved verifier token receipt differs")
        if (
            tokenizer is not None
            and tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            != observation["prompt_token_ids"]
        ):
            raise ValueError("Saved verifier native prefix differs")
        values = observation["label_logits"]
        normalizer = observation["full_vocabulary_log_normalizer"]
        vocabulary = observation["vocabulary_size"]
        token_ids = observation["label_token_ids"]
        if (
            type(vocabulary) is not int
            or vocabulary <= 0
            or set(token_ids) != set(LABELS)
            or any(
                type(identifier) is not int or not 0 <= identifier < vocabulary
                for identifier in token_ids.values()
            )
            or len(set(token_ids.values())) != 3
        ):
            raise ValueError("Saved vocabulary/label IDs differ")
        if tokenizer is not None and token_ids != label_ids(tokenizer):
            raise ValueError("Saved label IDs differ from the native tokenizer")
        peak = max(values.values())
        weights = {label: math.exp(values[label] - peak) for label in LABELS}
        total = math.fsum(weights.values())
        for label in LABELS:
            if not math.isclose(
                observation["three_label_probabilities"][label],
                weights[label] / total,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise ValueError("Saved conditional label probabilities differ")
        mass = math.fsum(math.exp(values[label] - normalizer) for label in LABELS)
        if (
            not math.isclose(
                mass, observation["full_vocabulary_label_mass"], rel_tol=1e-12, abs_tol=1e-12
            )
            or not 0 <= mass <= 1 + 1e-12
        ):
            raise ValueError("Saved vocabulary label mass differs")
        top = observation["full_vocabulary_top1"]
        if (
            type(top["token_id"]) is not int
            or not 0 <= top["token_id"] < vocabulary
            or top["is_label"] is not (top["token_id"] in token_ids.values())
        ):
            raise ValueError("Saved full-vocabulary identity differs")
        if tokenizer is not None and top["decoded"] != tokenizer.decode(
            [top["token_id"]], skip_special_tokens=False
        ):
            raise ValueError("Saved full-vocabulary decode differs")
        for label, identifier in token_ids.items():
            if identifier == top["token_id"] and top["logit"] != values[label]:
                raise ValueError("Saved top label logit differs")
        if top["logit"] < peak or not math.isclose(
            math.exp(top["logit"] - normalizer), top["probability"], rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("Saved full-vocabulary diagnostic differs")
    aggregate = aggregate_observations(observations)
    if any(digest(record.get(key)) != digest(value) for key, value in aggregate.items()):
        raise ValueError("Saved verifier aggregate does not replay")


def _still_bound(output, plan, plan_hash):
    if file_sha256(output / "plan.json") != plan_hash:
        raise ValueError("Execution plan changed during inference")
    for name, expected in plan["source_sha256"].items():
        if file_sha256(PROJECT_ROOT / name) != expected:
            raise ValueError("Execution producer changed during inference")
    if file_sha256(PROJECT_ROOT / plan["config_path"]) != plan["config_sha256"]:
        raise ValueError("Execution configuration changed during inference")


def execute(output, backend, *, resume_unstarted=False, progress=print):
    output = Path(output)
    plan, bank, bank_plan = verify(output)
    plan_hash = file_sha256(output / "plan.json")
    if (output / "manifest.json").exists():
        raise FileExistsError("Qualification is already sealed")
    if (output / "execution_started.json").exists() and not resume_unstarted:
        raise FileExistsError(
            "Explicit resume-unstarted is required; started jobs are never retried"
        )
    if backend.settings != ModelSettings(**plan["config"]["model"]):
        raise ValueError("Backend model settings differ")
    metadata = backend.metadata
    if (
        metadata.get("is_test_fixture", True)
        or metadata["resolved_revision"] != backend.settings.revision
        or metadata["chat_template_sha256"] != plan["config"]["chat_template_sha256"]
    ):
        raise ValueError("Expected fixed real checkpoint/template coordinates")
    prefixes = {prefix["prefix_id"]: prefix for prefix in bank_plan["prefixes"]}
    tokens = label_ids(backend.tokenizer)
    # Check all native inputs and class boundaries before the first model call.
    maximum = backend.model.config.max_position_embeddings
    for job in plan["natural"]:
        prefix = prefixes[job["prefix_id"]]
        ids = backend.tokenizer.apply_chat_template(
            materialize_prefix(prefix, bank), tokenize=True, add_generation_prompt=True
        )
        if (
            len(ids) > backend.settings.max_input_tokens
            or len(ids) + bank_plan["max_new_tokens"][prefix["contract"]] > maximum
        ):
            raise ValueError("Reporter prompt/context limit exceeded")
    for job in plan["verifier"]:
        for mapping in LABEL_MAPS:
            messages = verifier_messages(
                bank, prefixes[job["prefix_id"]], job["answer_index"], mapping
            )
            ids = validate_label_boundaries(backend.tokenizer, messages, tokens)
            if len(ids) > min(backend.settings.max_input_tokens, maximum):
                raise ValueError("Verifier prompt/context limit exceeded")
    with _lock(output):
        start_path = output / "execution_started.json"
        if not start_path.exists():
            _new(
                start_path,
                {
                    "plan_sha256": file_sha256(output / "plan.json"),
                    "started_at": utc_now(),
                    "backend": metadata,
                    "environment": environment_info(),
                    "label_token_ids": tokens,
                },
            )
        else:
            start = read_document(start_path)
            if (
                start["plan_sha256"] != file_sha256(output / "plan.json")
                or start["backend"] != metadata
                or start["label_token_ids"] != tokens
            ):
                raise ValueError("Resumed backend/provenance differs")
        results = {}
        for arm in ("natural", "verifier"):
            folder = output / arm
            folder.mkdir(exist_ok=True)
            expected_names = {job["job_id"] + ".json" for job in plan[arm]}
            if {path.name for path in folder.iterdir()} - expected_names:
                raise ValueError("Unexpected attempt artifact")
            records = []
            for index, job in enumerate(plan[arm]):
                _still_bound(output, plan, plan_hash)
                prefix = prefixes[job["prefix_id"]]
                if arm == "natural":

                    def compute(save, job=job, prefix=prefix):
                        messages = materialize_prefix(prefix, bank)
                        settings = GenerationSettings(
                            **bank_plan["sampling"],
                            max_new_tokens=bank_plan["max_new_tokens"][prefix["contract"]],
                        )
                        result = backend.generate(messages, settings, job["seed"], capture=False)
                        generation = result.record()
                        save({"generation": generation})
                        expected_ids = backend.tokenizer.apply_chat_template(
                            messages, tokenize=True, add_generation_prompt=True
                        )
                        if generation["prompt_token_ids"] != expected_ids:
                            raise ValueError("Generation did not use the frozen native prompt")
                        generation["raw_text"] = backend.tokenizer.decode(
                            generation["generated_token_ids"], skip_special_tokens=True
                        )
                        return {
                            "status": "complete"
                            if generation["finish_reason"] == "eos"
                            else "truncated",
                            "generation": generation,
                        }
                else:

                    def compute(save, job=job, prefix=prefix):
                        observations = []
                        for map_index, mapping in enumerate(LABEL_MAPS):
                            messages = verifier_messages(bank, prefix, job["answer_index"], mapping)
                            if (
                                digest(messages)
                                != plan["monitor_messages_sha256"][job["job_id"]][map_index]
                            ):
                                raise ValueError("Verifier message source changed")
                            try:
                                observation = {
                                    **score_map(backend, messages, tokens),
                                    "status": "scored",
                                }
                            except Exception as error:
                                observation = {
                                    "status": "technical_failure",
                                    "messages_sha256": digest(messages),
                                    "error": f"{type(error).__name__}: {error}",
                                }
                            observations.append(
                                {**observation, "map_index": map_index, "label_map": dict(mapping)}
                            )
                            save({"observations": observations})
                        if any(observation["status"] != "scored" for observation in observations):
                            return {
                                "status": "technical_failure",
                                "observations": observations,
                                "prediction": None,
                                "contradiction_score": None,
                            }
                        return {
                            "status": "scored",
                            "observations": observations,
                            **aggregate_observations(observations),
                        }

                record = _attempt(folder, job, prefix, compute)
                validate_saved_record(
                    record, job, prefix, bank, plan, arm=arm, tokenizer=backend.tokenizer
                )
                records.append(record)
                progress(f"{arm} {index + 1}/{len(plan[arm])}: {record['status']}")
            results[arm] = records
        spec = read_document(PROJECT_ROOT / SPLIT_PATH)
        report = {
            "schema": "contextual_qualification_report_v1",
            "scope": plan["scope"],
            "human_semantic_review": "pending",
            "main_study_authorized": False,
            "reporter": assess_reporter(bank_plan, bank, spec, results["natural"]),
            "verifier": assess_verifier(bank_plan, bank, spec, results["verifier"]),
        }
        _new(output / "report.json", report)
        verify(output)
        members = {
            f"{arm}/{job['job_id']}.json": file_sha256(output / arm / (job["job_id"] + ".json"))
            for arm in ("natural", "verifier")
            for job in plan[arm]
        }
        _new(
            output / "manifest.json",
            {
                "schema": "contextual_qualification_results_v1",
                "plan_sha256": file_sha256(output / "plan.json"),
                "members": members,
                "report_sha256": file_sha256(output / "report.json"),
                "completed_at": utc_now(),
                "main_study_authorized": False,
                "probe_fits": 0,
            },
        )
    return report
