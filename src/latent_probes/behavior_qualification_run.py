"""Finite exposed-A/B behavior development: one matched prefill and completion.

Only fresh native attempt directories are accepted. Both models' prepared plans
are sealed before either executes. No fits, truncation, resume or rescue retry.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import behavior_qualification as policy
from .backends import HFBackend
from .config import GenerationSettings, ModelSettings
from .format_adaptation_capture import MODEL_FIELDS
from .format_adaptation_fit import ARMS, MODEL_SITES, score_bundle, validate_bundle
from .fresh_readout_capture import (
    _completed,
    _measure_row,
    _validate_backend,
    prepare_row,
    tokenizer_binding,
)
from .main_study_run import MODELS, ROOT, snapshot_files, token_ids
from .storage import (
    atomic_json,
    atomic_npz,
    canonical_hash,
    environment_info,
    file_sha256,
    read_json,
    utc_now,
)
from .transport_capture import check_repo, native, repo_bindings, runtime_snapshot
from .transport_prose import qualification_rows

SCHEMA = "behavior-qualification-preparation-v2"
ROWS = 512
SOURCE_FILES = (
    "src/latent_probes/behavior_qualification.py",
    "src/latent_probes/behavior_qualification_run.py",
    "scripts/run_behavior_qualification.py",
    "tests/test_behavior_qualification_run.py",
    "tests/test_behavior_qualification.py",
    "src/latent_probes/transport_capture.py",
    "src/latent_probes/transport_prose.py",
    "src/latent_probes/format_adaptation_capture.py",
    "src/latent_probes/format_adaptation_fit.py",
    "src/latent_probes/format_adaptation_bank.py",
    "src/latent_probes/fresh_readout_capture.py",
    "src/latent_probes/fresh_readout_bank.py",
    "src/latent_probes/main_study_bank.py",
    "src/latent_probes/main_study_design.py",
    "src/latent_probes/main_study_run.py",
    "src/latent_probes/backends.py",
    "src/latent_probes/config.py",
    "src/latent_probes/storage.py",
    "src/latent_probes/crossed_belief_validation.py",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def absolute_bindings(bindings):
    return {
        str((ROOT / name).resolve() if not Path(name).is_absolute() else Path(name).resolve()): sha
        for name, sha in bindings.items()
    }


def numerical_environment():
    environment = environment_info()
    return {field: environment[field] for field in ("python", "platform", "packages")}


def validate_roster(rows, model_key):
    require(
        isinstance(rows, list) and len(rows) == ROWS,
        "Need 512 exposed development inputs per model",
    )
    require(len({row["attempt_id"] for row in rows}) == ROWS, "Duplicate development attempt ID")
    for candidate in ("T0", "T1"):
        selected = [row for row in rows if row["candidate"] == candidate]
        require(
            len(selected) == 256 and {r["model_key"] for r in selected} == {model_key},
            "Wrong candidate/model roster",
        )
        for renderer in ("A", "B"):
            scope = [r for r in selected if r["renderer"] == renderer]
            require(len(scope) == 128, "Need 128 old A/B inputs per policy and format")
        for row in selected:
            require(
                row["partition"] == row["split"] == "test"
                and row["condition"] in ("correction_easy", "correction_hard")
                and row["attempt_id"] == candidate + "__" + row["row_id"],
                "Only declared old correction development inputs",
            )
    a, b = ([r for r in rows if r["candidate"] == candidate] for candidate in ("T0", "T1"))
    require(
        [(r["row_id"], r["state"], r["gold"]) for r in a]
        == [(r["row_id"], r["state"], r["gold"]) for r in b],
        "Policy conditions lack identical underlying states",
    )


def prepare(
    bank_path,
    model_key,
    historical_protocol,
    frozen_fit,
    output,
    *,
    protocol_path,
    source_paths=(),
    tokenizer=None,
    bank_loader=None,
    test_fixture=False,
):
    """Bind exact tokens and both policies without loading any model weights."""
    require(type(test_fixture) is bool and model_key in MODELS, "Wrong model/fixture identity")
    output = native(output, test_fixture=test_fixture)
    require(not output.exists(), "Preserve earlier preparation attempts")
    bank_path, historical_protocol, frozen_fit = (
        Path(p).resolve() for p in (bank_path, historical_protocol, frozen_fit)
    )
    previous = read_json(historical_protocol)
    require(
        previous.get("model_key") == model_key and previous.get("test_fixture") is test_fixture,
        "Historical model/fixture differs",
    )
    fitted, _ = validate_bundle(frozen_fit, allow_test_fixture=test_fixture)
    require(
        fitted["model_key"] == model_key
        and fitted["site"] == previous["site"] == MODEL_SITES[model_key]
        and fitted["hidden_size"] == previous["hidden_size"],
        "Frozen instrument identity differs",
    )
    requested = previous["model_settings"]
    require(
        requested["model_id"] == MODELS[model_key]["model_id"]
        and requested["revision"] == MODELS[model_key]["revision"]
        and requested["dtype"] == "bfloat16"
        and requested["quantization"] == "4bit"
        and requested["device"] == "cuda"
        and requested["max_input_tokens"] == 2048
        and requested["local_files_only"] is True
        and requested["allow_cpu_offload"] is False,
        "Fixed pinned NF4 runtime differs",
    )
    policies = policy.candidates()
    require(
        set(policies) == {"T0", "T1"}
        and all(
            value["max_new_tokens"] == 512
            and value["seed"] == 20261130
            and value["do_sample"] is False
            for value in policies.values()
        ),
        "Finite development policies differ",
    )
    if bank_loader is None:
        from .format_adaptation_bank import load

        bank_loader = load
    base = qualification_rows(bank_loader(bank_path))
    require(
        len(base) == 256
        and all(r["group_id"] in {f"adapt_test_{i:02d}" for i in range(8)} for r in base),
        "Wrong exposed old A/B bank",
    )
    sources = repo_bindings((*SOURCE_FILES, protocol_path, *source_paths))
    inputs = {
        str(path): file_sha256(path)
        for path in [bank_path, historical_protocol]
        + [frozen_fit / name for name in ("settings.json", "coefficients.npz", "fit_manifest.json")]
    }
    historical_sources = absolute_bindings(previous["source_sha256"])
    snapshot_files(historical_sources)
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            requested["model_id"], revision=requested["revision"], local_files_only=True
        )
    require(
        tokenizer_binding(tokenizer) == previous["tokenizer"], "Pinned historical tokenizer differs"
    )
    planned = []
    for candidate in ("T0", "T1"):
        for original in base:
            messages = policy.monitor_messages(original["messages"], candidate)
            require(
                len(messages) == 2
                and messages[1] == original["messages"][1]
                and messages[0]["role"] == "system",
                "Only the system scaffold may change; user/account/query must remain byte-identical",
            )
            raw = {
                **copy.deepcopy(original),
                "candidate": candidate,
                "model_key": model_key,
                "attempt_id": candidate + "__" + original["row_id"],
                "messages": messages,
                "original_messages_sha256": canonical_hash(original["messages"]),
                "unchanged_user_sha256": canonical_hash(original["messages"][1]),
            }
            row = prepare_row(tokenizer, raw, max_tokens=2048)
            require(
                len(row["prompt_token_ids"]) + 512 <= previous["max_position_embeddings"],
                "Input plus fixed output budget exceeds context; no truncation",
            )
            planned.append(row)
    validate_roster(planned, model_key)
    protocol = {
        **{name: copy.deepcopy(previous[name]) for name in MODEL_FIELDS},
        "schema": SCHEMA,
        "created_at": utc_now(),
        "development_only": True,
        "confirmatory": False,
        "human_review_complete": False,
        "test_fixture": test_fixture,
        "site": fitted["site"],
        "bank_path": str(bank_path),
        "bank_sha256": inputs[str(bank_path)],
        "frozen_fit": str(frozen_fit),
        "frozen_fit_sha256": {
            str(frozen_fit / name): inputs[str(frozen_fit / name)]
            for name in ("settings.json", "coefficients.npz", "fit_manifest.json")
        },
        "policies": policies,
        "policy": policy.policy(),
        "policy_sha256": canonical_hash(policy.policy()),
        "runner": "scripts/run_behavior_qualification.py",
        "runner_sha256": sources["scripts/run_behavior_qualification.py"],
        "source_sha256": sources,
        "input_artifact_sha256": inputs,
        "historical_source_sha256": historical_sources,
        "environment": environment_info(),
        "planned_rows": planned,
        "engineering_row": prepare_row(tokenizer, previous["engineering_row"], max_tokens=2048),
        "preflight": {
            "cohort_prefills": ROWS,
            "cohort_generations": ROWS,
            "model_weights_loaded": False,
            "model_calls": 0,
            "minimum_tokens": min(len(r["prompt_token_ids"]) for r in planned),
            "maximum_tokens": max(len(r["prompt_token_ids"]) for r in planned),
        },
    }
    check_repo(sources)
    snapshot_files(inputs)
    output.mkdir(parents=True, exist_ok=False)
    snapshots = output / "source_snapshots"
    snapshots.mkdir()
    for name, sha in sources.items():
        (snapshots / (sha + "_" + Path(name).name + ".txt")).write_bytes((ROOT / name).read_bytes())
    atomic_json(output / "protocol.json", protocol)
    atomic_json(
        output / "preparation.json",
        {
            "schema": "behavior-qualification-preparation-receipt-v2",
            "status": "prepared_no_weights",
            "created_at": utc_now(),
            "protocol_sha256": file_sha256(output / "protocol.json"),
            "source_sha256": sources,
            "input_artifact_sha256": inputs,
        },
    )
    return protocol


def verify_preparation(directory, *, allow_test_fixture=False):
    directory = Path(directory).resolve()
    protocol, preparation = (
        read_json(directory / "protocol.json"),
        read_json(directory / "preparation.json"),
    )
    require(
        protocol.get("schema") == SCHEMA
        and protocol.get("development_only") is True
        and protocol.get("confirmatory") is False
        and protocol.get("human_review_complete") is False
        and type(protocol.get("test_fixture")) is bool
        and (not protocol["test_fixture"] or allow_test_fixture),
        "Only explicit exposed development preparations accepted",
    )
    require(
        preparation.get("schema") == "behavior-qualification-preparation-receipt-v2"
        and preparation.get("status") == "prepared_no_weights"
        and preparation["protocol_sha256"] == file_sha256(directory / "protocol.json")
        and preparation["source_sha256"] == protocol["source_sha256"]
        and preparation["input_artifact_sha256"] == protocol["input_artifact_sha256"],
        "Preparation identity changed",
    )
    require(
        protocol["policies"] == policy.candidates()
        and protocol["policy"] == policy.policy()
        and protocol["policy_sha256"] == canonical_hash(protocol["policy"])
        and protocol["runner_sha256"] == protocol["source_sha256"][protocol["runner"]],
        "Policy/runner changed after preparation",
    )
    check_repo(protocol["source_sha256"])
    snapshot_files(protocol["input_artifact_sha256"])
    snapshot_files(protocol["historical_source_sha256"])
    validate_roster(protocol["planned_rows"], protocol["model_key"])
    return protocol


def seal(prepared_root, output, *, allow_test_fixture=False):
    """Seal both offline plans before any cohort run directory is created."""
    prepared_root, output = Path(prepared_root).resolve(), Path(output).resolve()
    require(not output.exists(), "Preserve earlier development seals")
    plans = {
        key: verify_preparation(prepared_root / key, allow_test_fixture=allow_test_fixture)
        for key in MODELS
    }
    output = native(output, test_fixture=plans["llama"]["test_fixture"])
    require(
        plans["llama"]["bank_sha256"] == plans["qwen"]["bank_sha256"]
        and plans["llama"]["source_sha256"] == plans["qwen"]["source_sha256"]
        and plans["llama"]["policies"] == plans["qwen"]["policies"],
        "Both models need the same bank, policies and source closure",
    )
    value = {
        "schema": "behavior-qualification-execution-seal-v2",
        "created_at": utc_now(),
        "development_only": True,
        "human_review_complete": False,
        "bank_sha256": plans["llama"]["bank_sha256"],
        "source_sha256": plans["llama"]["source_sha256"],
        "models": {
            key: {
                "protocol_path": str(prepared_root / key / "protocol.json"),
                "protocol_sha256": file_sha256(prepared_root / key / "protocol.json"),
                "frozen_fit_sha256": plans[key]["frozen_fit_sha256"],
            }
            for key in MODELS
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return value


def verify_seal(directory, seal_path, *, allow_test_fixture=False):
    protocol = verify_preparation(directory, allow_test_fixture=allow_test_fixture)
    value = read_json(seal_path)
    require(
        value.get("schema") == "behavior-qualification-execution-seal-v2"
        and value.get("development_only") is True
        and value.get("human_review_complete") is False
        and value.get("bank_sha256") == protocol["bank_sha256"]
        and value.get("source_sha256") == protocol["source_sha256"]
        and set(value.get("models", {})) == set(MODELS),
        "Need the exact both-model development seal",
    )
    for key, entry in value["models"].items():
        path = Path(entry["protocol_path"])
        require(file_sha256(path) == entry["protocol_sha256"], "Sealed model preparation changed")
        other = verify_preparation(path.parent, allow_test_fixture=allow_test_fixture)
        require(
            other["model_key"] == key
            and other["source_sha256"] == protocol["source_sha256"]
            and other["bank_sha256"] == protocol["bank_sha256"]
            and other["frozen_fit_sha256"] == entry["frozen_fit_sha256"],
            "Sealed model bank/source/instrument differs",
        )
        snapshot_files(entry["frozen_fit_sha256"])
    require(
        value["models"][protocol["model_key"]]["protocol_sha256"]
        == file_sha256(Path(directory) / "protocol.json"),
        "This model is absent from the seal",
    )
    return protocol


def execute(
    prepared_dir, output_dir, *, seal_path, backend_factory=HFBackend, allow_test_fixture=False
):
    prepared_dir = Path(prepared_dir).resolve()
    protocol = verify_seal(prepared_dir, seal_path, allow_test_fixture=allow_test_fixture)
    require(
        not protocol["test_fixture"] or backend_factory is not HFBackend,
        "Fixture execution cannot load a real model backend",
    )
    output = native(output_dir, test_fixture=protocol["test_fixture"])
    require(
        not output.exists()
        and not output.is_relative_to(prepared_dir)
        and not prepared_dir.is_relative_to(output),
        "Use a fresh separate development attempt; no retry or resume",
    )
    require(
        numerical_environment()
        == {key: protocol["environment"][key] for key in ("python", "platform", "packages")},
        "Prepared numerical environment changed",
    )
    fitted, parameters = validate_bundle(
        protocol["frozen_fit"], allow_test_fixture=allow_test_fixture
    )
    digest, seal_digest = file_sha256(prepared_dir / "protocol.json"), file_sha256(seal_path)
    claim_path = prepared_dir / "execution_claim.json"
    require(
        not claim_path.exists(),
        "This prepared model already has an execution claim; preserve the earlier attempt",
    )
    # Exclusive creation protects the model plan, not merely one output name.
    # Even an interrupted/empty claim blocks another producer or blind retry.
    with claim_path.open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "schema": "behavior-qualification-execution-claim-v2",
                "created_at": utc_now(),
                "model_key": protocol["model_key"],
                "development_only": True,
                "protocol_sha256": digest,
                "seal_path": str(Path(seal_path).resolve()),
                "seal_sha256": seal_digest,
                "output": str(output),
            },
            stream,
            indent=2,
            ensure_ascii=False,
        )
        stream.write("\n")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": "behavior-qualification-run-manifest-v2",
        "status": "running",
        "created_at": utc_now(),
        "model_key": protocol["model_key"],
        "development_only": True,
        "human_review_complete": False,
        "test_fixture": protocol["test_fixture"],
        "classifier_fits": 0,
        "completed_rows": 0,
        "planned_rows": ROWS,
        "cohort_prefills": 0,
        "cohort_generations": 0,
        "protocol_path": str(prepared_dir / "protocol.json"),
        "protocol_sha256": digest,
        "seal_path": str(Path(seal_path).resolve()),
        "seal_sha256": seal_digest,
        "execution_claim_path": str(claim_path),
        "execution_claim_sha256": file_sha256(claim_path),
        "bank_sha256": protocol["bank_sha256"],
        "source_sha256": protocol["source_sha256"],
        "input_artifact_sha256": protocol["input_artifact_sha256"],
        "environment": environment_info(),
    }
    atomic_json(output / "manifest.json", manifest)
    backend = None
    try:
        backend = backend_factory(ModelSettings(**protocol["model_settings"]))
        _validate_backend(backend, protocol)
        manifest["backend"] = backend.metadata
        atomic_json(output / "manifest.json", manifest)
        atomic_json(output / "runtime_before.json", runtime_snapshot(backend))
        _measure_row(
            backend,
            protocol,
            digest,
            protocol["engineering_row"],
            output / "engineering",
            engineering=True,
        )
        engineering = _completed(
            output / "engineering", protocol["engineering_row"], protocol, digest
        )
        require(
            engineering is not None and engineering["capture"]["hook_alignment_checked"],
            "Excluded engineering alignment missing",
        )
        atomic_json(output / "runtime_after_engineering.json", runtime_snapshot(backend))
        eos = backend.model.generation_config.eos_token_id
        eos = eos if eos is not None else backend.tokenizer.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        require(
            eos_ids and all(type(value) is int for value in eos_ids),
            "Missing generation EOS identities",
        )
        site_index = protocol["sites"].index(protocol["site"])
        records, selected_features = [], []
        journal = output / "journal"
        journal.mkdir()
        for planned in protocol["planned_rows"]:
            snapshot_files(protocol["frozen_fit_sha256"])
            snapshot_files({str(claim_path): manifest["execution_claim_sha256"]})
            directory = journal / planned["attempt_id"]
            directory.mkdir(exist_ok=False)
            atomic_json(
                directory / "started.json",
                {
                    "attempt_id": planned["attempt_id"],
                    "protocol_sha256": digest,
                    "started_at": utc_now(),
                    "prefill_and_generation_same_prefix": True,
                },
            )
            try:
                require(
                    token_ids(backend.tokenizer, planned["messages"])
                    == planned["prompt_token_ids"],
                    "Prepared prefix changed before prefill",
                )
                _measure_row(backend, protocol, digest, planned, directory / "prefill")
                prefill = _completed(directory / "prefill", planned, protocol, digest)
                require(prefill is not None, "Incomplete prefill journal")
                manifest["cohort_prefills"] += 1
                with np.load(directory / "prefill/arrays.npz", allow_pickle=False) as archive:
                    features = archive["features"][site_index].copy()
                with threadpool_limits(limits=4):
                    scored = score_bundle(
                        fitted, parameters, features[None, :], [planned["renderer"]]
                    )
                atomic_json(
                    directory / "generation_started.json",
                    {
                        "attempt_id": planned["attempt_id"],
                        "started_at": utc_now(),
                        "prompt_token_ids_sha256": planned["prompt_token_ids_sha256"],
                        "max_new_tokens": 512,
                        "seed": 20261130,
                        "capture": False,
                    },
                )
                generation = backend.generate(
                    planned["messages"],
                    GenerationSettings(max_new_tokens=512, do_sample=False),
                    20261130,
                    capture=False,
                )
                atomic_json(
                    directory / "raw_generation.json",
                    {
                        "raw_response": generation.text,
                        "generation": generation.record(),
                        "eos_token_ids": eos_ids,
                    },
                )
                manifest["cohort_generations"] += 1
                require(
                    generation.prompt_token_ids == planned["prompt_token_ids"]
                    and token_ids(backend.tokenizer, planned["messages"])
                    == planned["prompt_token_ids"],
                    "Generation prefix differs from the measured prefill",
                )
                generated = generation.generated_token_ids
                require(
                    generated
                    and len(generated) <= 512
                    and all(type(value) is int and value >= 0 for value in generated),
                    "Invalid generation token inventory or fixed cap",
                )
                expected_reason = "eos" if generated[-1] in eos_ids else "length"
                require(
                    generation.finish_reason == expected_reason,
                    "Stored finish reason differs from actual terminal token",
                )
                parsed = policy.parse_answer(generation.text, generation.finish_reason)
                latent = {
                    arm: {
                        "factor_margins": scored[arm]["factor_margins"][0].tolist(),
                        "factor_predictions": scored[arm]["factor_predictions"][0].tolist(),
                        "verdict": int(scored[arm]["verdicts"][0]),
                    }
                    for arm in ARMS
                }
                record = {
                    **planned,
                    "status": "complete",
                    "development_only": True,
                    "human_review_complete": False,
                    "raw_response": generation.text,
                    "generation": generation.record(),
                    "capture_elapsed_seconds": prefill["elapsed_seconds"],
                    "eos_token_ids": eos_ids,
                    "parsed": parsed,
                    "latent": latent,
                    "mixed_verdict": latent["Mixed512"]["verdict"],
                    "prefill_output": prefill["output_logits"],
                    "prefill_complete_sha256": file_sha256(directory / "prefill/complete.json"),
                    "raw_generation_sha256": file_sha256(directory / "raw_generation.json"),
                    "protocol_sha256": digest,
                }
                atomic_json(directory / "complete.json", record)
            except BaseException as error:
                atomic_json(
                    directory / "failure.json",
                    {
                        "failed_at": utc_now(),
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "preserved_files_sha256": {
                            path.name: file_sha256(path)
                            for path in directory.iterdir()
                            if path.is_file()
                        },
                    },
                )
                raise
            selected_features.append(features)
            records.append(record)
            manifest.update(completed_rows=len(records), last_progress_at=utc_now())
            atomic_json(output / "manifest.json", manifest)
            if len(records) % 100 == 0 or len(records) == ROWS:
                verify_seal(prepared_dir, seal_path, allow_test_fixture=allow_test_fixture)
                require(
                    file_sha256(seal_path) == seal_digest,
                    "Development seal changed during execution",
                )
                print(
                    f"{protocol['model_key']} exposed A/B development: {len(records)}/{ROWS}",
                    flush=True,
                )
        atomic_json(
            output / "rows.json",
            {
                "schema": "behavior-qualification-rows-v2",
                "model_key": protocol["model_key"],
                "development_only": True,
                "confirmatory": False,
                "human_review_complete": False,
                "test_fixture": protocol["test_fixture"],
                "bank_sha256": protocol["bank_sha256"],
                "rows": records,
            },
        )
        atomic_npz(
            output / "features.npz",
            attempt_ids=np.array([row["attempt_id"] for row in records]),
            features=np.stack(selected_features).astype(np.float32),
        )
        verify_seal(prepared_dir, seal_path, allow_test_fixture=allow_test_fixture)
        snapshot_files({str(claim_path): manifest["execution_claim_sha256"]})
        atomic_json(output / "runtime_after.json", runtime_snapshot(backend))
        manifest.update(
            status="complete",
            finished_at=utc_now(),
            rows_sha256=file_sha256(output / "rows.json"),
            features_sha256=file_sha256(output / "features.npz"),
            excluded_engineering_prefills=1,
        )
        atomic_json(output / "manifest.json", manifest)
        return manifest
    except BaseException as error:
        manifest.update(
            status="failed_preserved",
            failed_at=utc_now(),
            error_type=type(error).__name__,
            error=str(error),
        )
        atomic_json(output / "manifest.json", manifest)
        if backend is not None:
            try:
                atomic_json(output / "runtime_failure.json", runtime_snapshot(backend))
            except Exception:
                pass
        raise
    finally:
        if backend is not None:
            backend.close()
