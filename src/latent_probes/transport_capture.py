"""Prospectively bound capture of fresh contexts with frozen readouts.

Preparation loads tokenizers only. Real capture is exclusively created, requires
the both-model authorization, preserves every started forward, and never resumes
or retries. The original measurement and fitted instruments remain unchanged.
"""

from __future__ import annotations

import copy
import platform
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .backends import HFBackend
from .config import ModelSettings
from .format_adaptation_capture import MODEL_FIELDS
from .format_adaptation_fit import MODEL_SITES, validate_bundle, validate_state
from .fresh_readout_capture import (
    _completed,
    _measure_row,
    _validate_backend,
    panel_sites,
    prepare_row,
    tokenizer_binding,
)
from .main_study_run import MODELS, ROOT, snapshot_files
from .storage import (
    atomic_json,
    atomic_npz,
    canonical_hash,
    environment_info,
    file_sha256,
    read_json,
    utc_now,
)

SCHEMA = "transport-capture-protocol-v1"
STATUS = "prospectively_fixed_agent_audited_exploratory"
EXPECTED_ROWS = 14976
POLICY_FILES = (
    "src/latent_probes/transport_capture.py",
    "scripts/run_transport_capture.py",
    "src/latent_probes/format_adaptation_capture.py",
    "src/latent_probes/format_adaptation_fit.py",
    "src/latent_probes/fresh_readout_capture.py",
    "src/latent_probes/backends.py",
    "src/latent_probes/config.py",
    "src/latent_probes/main_study_run.py",
    "src/latent_probes/crossed_belief_validation.py",
    "src/latent_probes/storage.py",
)
PRIMARY = "llama/C/correction_hard/Mixed512_minus_A512"
CALL_POLICY = "no_cohort_call_before_authorization; preserve_unknown_attempts"


def require(value, message):
    if not value:
        raise ValueError(message)


def native(path, *, test_fixture=False):
    path = Path(path).resolve()
    if not test_fixture:
        require(
            platform.system() == "Linux" and not str(path).startswith("/mnt/"),
            "Real capture requires native Linux storage",
        )
    require(not path.is_relative_to(ROOT), "Capture storage must be outside the checkout")
    return path


def repo_bindings(paths):
    result = {}
    for name in paths:
        path = Path(name)
        path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
        require(path.is_relative_to(ROOT), "Scientific source must be inside the repository")
        result[path.relative_to(ROOT).as_posix()] = file_sha256(path)
    require(bool(result), "Missing scientific source bindings")
    return result


def check_repo(bindings):
    require(isinstance(bindings, dict) and bindings, "Missing scientific source bindings")
    for name, sha in bindings.items():
        path = (ROOT / name).resolve()
        require(not Path(name).is_absolute() and path.is_relative_to(ROOT), "Unsafe source path")
        require(path.is_file() and file_sha256(path) == sha, "Changed source: " + name)


def validate_rows(rows, *, test_fixture=False, fitting_groups=()):
    require(isinstance(rows, list) and rows, "Need a nonempty fresh test inventory")
    require(len({r.get("row_id") for r in rows}) == len(rows), "Duplicate row identity")
    states, groups = defaultdict(dict), Counter()
    for row in rows:
        require(row.get("partition") == "test" and row.get("split") == "test", "Only test rows")
        require(row.get("renderer") in ("A", "B", "C"), "Unknown renderer")
        require(row.get("group_id") not in fitting_groups, "Fitting context in confirmation")
        validate_state(row)
        key = row["group_id"], row["condition"], canonical_hash(row["state"])
        renderer = row["renderer"]
        require(renderer not in states[key], "Repeated formal state and renderer")
        states[key][renderer] = row["gold"]
        groups[row["group_id"]] += 1
    require(
        all(set(v) == {"A", "B", "C"} and len(set(v.values())) == 1 for v in states.values()),
        "Every formal state needs three matched renderers",
    )
    if not test_fixture:
        require(
            len(rows) == EXPECTED_ROWS and len(groups) == 48 and set(groups.values()) == {312},
            "Wrong fixed 48-context / 14976-row inventory",
        )


def prepare(
    bank_path,
    model_key,
    old_protocol,
    frozen_fit,
    output,
    *,
    protocol_path,
    source_paths=(),
    tokenizer=None,
    bank_loader=None,
    row_builder=None,
    test_fixture=False,
):
    """Prepare all exact prefixes; no model weights, forwards, scoring or fitting."""
    require(type(test_fixture) is bool and model_key in MODELS, "Invalid fixture/model identity")
    output = native(output, test_fixture=test_fixture)
    require(not output.exists(), "Preparation needs a fresh directory")
    bank_path, old_protocol, frozen_fit = (
        Path(p).resolve() for p in (bank_path, old_protocol, frozen_fit)
    )
    previous = read_json(old_protocol)
    require(previous.get("model_key") == model_key, "Historical model differs")
    require(previous.get("test_fixture") is test_fixture, "Historical fixture identity differs")
    require(previous["site"] == MODEL_SITES[model_key], "Historical frozen site differs")
    require(previous["sites"] == panel_sites(model_key), "Historical panel differs")
    settings, _ = validate_bundle(frozen_fit, allow_test_fixture=test_fixture)
    require(settings["model_key"] == model_key, "Frozen instrument model differs")
    require(settings["site"] == previous["site"], "Frozen instrument site differs")
    require(settings["hidden_size"] == previous["hidden_size"], "Frozen instrument width differs")
    expected_model = MODELS[model_key]
    requested = previous["model_settings"]
    require(
        requested["model_id"] == expected_model["model_id"]
        and requested["revision"] == expected_model["revision"]
        and requested["dtype"] == "bfloat16"
        and requested["quantization"] == "4bit"
        and requested["device"] == "cuda"
        and requested["allow_cpu_offload"] is False
        and requested["local_files_only"] is True
        and requested["max_input_tokens"] == 2048,
        "Historical checkpoint/runtime differs from the fixed NF4 policy",
    )
    if bank_loader is None or row_builder is None:
        from .transport_bank import iter_rows, load_bank

        bank_loader, row_builder = bank_loader or load_bank, row_builder or iter_rows
    bank = bank_loader(bank_path)
    rows = list(row_builder(bank))
    validate_rows(rows, test_fixture=test_fixture, fitting_groups=settings["training_group_ids"])
    sources = repo_bindings((*POLICY_FILES, protocol_path, *source_paths))
    inputs = {
        str(path): file_sha256(path)
        for path in [bank_path, old_protocol]
        + [frozen_fit / name for name in ("settings.json", "coefficients.npz", "fit_manifest.json")]
    }
    snapshot_files(previous["source_sha256"])
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            requested["model_id"], revision=requested["revision"], local_files_only=True
        )
    require(tokenizer_binding(tokenizer) == previous["tokenizer"], "Historical tokenizer changed")
    planned = [prepare_row(tokenizer, row, max_tokens=2048) for row in rows]
    engineering = prepare_row(tokenizer, previous["engineering_row"], max_tokens=2048)
    protocol = {
        **{name: copy.deepcopy(previous[name]) for name in MODEL_FIELDS},
        "schema": SCHEMA,
        "created_at": utc_now(),
        "test_fixture": test_fixture,
        "research_status": STATUS,
        "human_review_complete": False,
        "site": previous["site"],
        "bank_path": str(bank_path),
        "bank_sha256": inputs[str(bank_path)],
        "frozen_fit": str(frozen_fit),
        "frozen_fit_sha256": {
            str(frozen_fit / n): inputs[str(frozen_fit / n)]
            for n in ("settings.json", "coefficients.npz", "fit_manifest.json")
        },
        "source_sha256": sources,
        "input_artifact_sha256": inputs,
        "historical_source_sha256": previous["source_sha256"],
        "environment": environment_info(),
        "planned_rows": planned,
        "engineering_row": engineering,
        "preflight": {
            "rows": len(planned),
            "contexts": len({r["group_id"] for r in planned}),
            "minimum_tokens": min(len(r["prompt_token_ids"]) for r in planned),
            "maximum_tokens": max(len(r["prompt_token_ids"]) for r in planned),
            "model_weights_loaded": False,
            "cohort_forwards": 0,
            "fitting_calls": 0,
        },
    }
    check_repo(sources)
    snapshot_files(inputs)
    output.mkdir(parents=True, exist_ok=False)
    snapshots = output / "source_snapshots"
    snapshots.mkdir()
    for relative, sha in sources.items():
        (snapshots / (sha + "_" + Path(relative).name + ".txt")).write_bytes(
            (ROOT / relative).read_bytes()
        )
    atomic_json(output / "protocol.json", protocol)
    atomic_json(
        output / "preparation.json",
        {
            "schema": "transport-preparation-v1",
            "status": "prepared_no_weights",
            "created_at": utc_now(),
            "protocol_sha256": file_sha256(output / "protocol.json"),
            "source_sha256": sources,
            "input_artifact_sha256": inputs,
        },
    )
    return protocol


def verify_authorization(prepared_dir, authorization_path, *, allow_test_fixture=False):
    directory = Path(prepared_dir).resolve()
    path = directory / "protocol.json"
    protocol, preparation = read_json(path), read_json(directory / "preparation.json")
    require(protocol.get("schema") == SCHEMA, "Wrong capture protocol")
    require(
        type(protocol.get("test_fixture")) is bool
        and (not protocol["test_fixture"] or allow_test_fixture),
        "Native capture rejects fixture protocol",
    )
    require(
        preparation.get("schema") == "transport-preparation-v1"
        and preparation.get("status") == "prepared_no_weights",
        "Invalid preparation",
    )
    require(preparation["protocol_sha256"] == file_sha256(path), "Prepared protocol changed")
    require(
        preparation["source_sha256"] == protocol["source_sha256"]
        and preparation["input_artifact_sha256"] == protocol["input_artifact_sha256"],
        "Preparation bindings differ",
    )
    check_repo(protocol["source_sha256"])
    snapshot_files(protocol["input_artifact_sha256"])
    snapshot_files(protocol["historical_source_sha256"])
    auth = read_json(authorization_path)
    require(
        auth.get("schema") == "transport-execution-authorization-v1"
        and auth.get("bank_sha256") == protocol["bank_sha256"],
        "Invalid authorization bank/schema",
    )
    require(
        auth.get("human_review_complete") is False
        and auth.get("research_status") == STATUS
        and auth.get("primary") == PRIMARY
        and auth.get("model_call_policy") == CALL_POLICY
        and auth.get("fixed_inventory_per_model") == EXPECTED_ROWS,
        "Authorization scientific policy differs",
    )
    require(
        auth.get("source_sha256") == protocol["source_sha256"],
        "Authorization source closure differs",
    )
    require(set(auth.get("models", {})) == {"llama", "qwen"}, "Both models must be authorized")
    for key, entry in auth["models"].items():
        other = directory.parent / key / "protocol.json"
        require(
            other.is_file() and file_sha256(other) == entry.get("prepared_protocol_sha256"),
            "Both-model prepared protocol changed",
        )
        other_protocol = read_json(other)
        require(
            other_protocol["model_key"] == key
            and other_protocol["bank_sha256"] == protocol["bank_sha256"]
            and other_protocol["source_sha256"] == protocol["source_sha256"],
            "Both-model protocol bank/source differs",
        )
        snapshot_files(other_protocol["frozen_fit_sha256"])
    reviews = auth.get("review_receipt_sha256")
    check_repo(reviews)
    accepted = False
    for name in reviews:
        review = read_json(ROOT / name)
        if review.get("schema") == "transport-semantic-review-v1":
            require(
                review.get("status") == "pass"
                and review.get("human_review_complete") is False
                and review.get("bank_sha256") == protocol["bank_sha256"],
                "Semantic review failed or mismatched",
            )
            # A passing status is insufficient if its underlying annotations or
            # packet changed after the reviewer receipt was issued.
            check_repo(review.get("input_sha256"))
            accepted = True
    require(accepted, "Missing passing semantic review aggregation")
    return protocol, auth


def runtime_snapshot(backend):
    torch = backend.torch
    devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            devices.append(
                {
                    "index": index,
                    "name": props.name,
                    "total_bytes": total,
                    "free_bytes": free,
                    "allocated_bytes": torch.cuda.memory_allocated(index),
                    "reserved_bytes": torch.cuda.memory_reserved(index),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(index),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(index),
                }
            )
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        shared_gpu = {
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except (OSError, subprocess.SubprocessError) as error:
        shared_gpu = {"unavailable": type(error).__name__}
    return {
        "created_at": utc_now(),
        "torch_version": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "devices": devices,
        "nvidia_smi": shared_gpu,
    }


def capture(
    prepared_dir,
    output_dir,
    *,
    authorization_path,
    backend_factory=HFBackend,
    allow_test_fixture=False,
):
    """Capture once into an exclusive directory. A failed attempt is never resumed."""
    prepared_dir = Path(prepared_dir).resolve()
    protocol, _ = verify_authorization(
        prepared_dir, authorization_path, allow_test_fixture=allow_test_fixture
    )
    output = native(output_dir, test_fixture=protocol["test_fixture"])
    require(not output.exists(), "Capture attempt already exists; preserve it without retry")
    require(
        not output.is_relative_to(prepared_dir) and not prepared_dir.is_relative_to(output),
        "Separate preparation and capture directories",
    )
    current = environment_info()
    require(
        all(current[k] == protocol["environment"][k] for k in ("python", "platform", "packages")),
        "Prepared runtime environment changed",
    )
    rows = protocol["planned_rows"]
    fit_settings, _ = validate_bundle(protocol["frozen_fit"], allow_test_fixture=allow_test_fixture)
    validate_rows(
        rows,
        test_fixture=protocol["test_fixture"],
        fitting_groups=fit_settings["training_group_ids"],
    )
    digest = file_sha256(prepared_dir / "protocol.json")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": "transport-capture-manifest-v1",
        "status": "running",
        "partition": "test",
        "model_key": protocol["model_key"],
        "test_fixture": protocol["test_fixture"],
        "research_status": STATUS,
        "human_review_complete": False,
        "started_at": utc_now(),
        "completed_rows": 0,
        "planned_rows": len(rows),
        "bank_sha256": protocol["bank_sha256"],
        "protocol_path": str(prepared_dir / "protocol.json"),
        "protocol_sha256": digest,
        "authorization_path": str(Path(authorization_path).resolve()),
        "authorization_sha256": file_sha256(authorization_path),
        "site": protocol["site"],
        "source_sha256": protocol["source_sha256"],
        "frozen_fit_sha256": protocol["frozen_fit_sha256"],
        "input_artifact_sha256": protocol["input_artifact_sha256"],
        "environment": current,
    }
    atomic_json(output / "manifest.json", manifest)
    backend = None
    try:
        backend = backend_factory(ModelSettings(**protocol["model_settings"]))
        _validate_backend(backend, protocol)
        atomic_json(output / "runtime_before.json", runtime_snapshot(backend))
        engineering = _measure_row(
            backend,
            protocol,
            digest,
            protocol["engineering_row"],
            output / "engineering",
            engineering=True,
        )
        require(
            engineering["capture"]["hook_alignment_checked"],
            "Excluded engineering alignment missing",
        )
        require(
            _completed(output / "engineering", protocol["engineering_row"], protocol, digest)
            is not None,
            "Engineering row incomplete",
        )
        atomic_json(output / "runtime_after_engineering.json", runtime_snapshot(backend))
        index = protocol["sites"].index(protocol["site"])
        selected, margins, strict, completed = [], [], [], []
        (output / "journal").mkdir()
        for planned in rows:
            row_dir = output / "journal" / planned["row_id"]
            _measure_row(backend, protocol, digest, planned, row_dir)
            record = _completed(row_dir, planned, protocol, digest)
            require(record is not None, "Captured row incomplete")
            with np.load(row_dir / "arrays.npz", allow_pickle=False) as data:
                selected.append(data["features"][index].copy())
            completed.append(record)
            margins.append(record["output_logits"]["yes_minus_no"])
            candidate = protocol["tokenizer"]["answer_token_ids"]["YES" if record["gold"] else "NO"]
            strict.append(record["output_logits"]["argmax_token_id"] == candidate)
            manifest.update(completed_rows=len(completed), last_progress_at=utc_now())
            atomic_json(output / "manifest.json", manifest)
            if len(completed) % 100 == 0 or len(completed) == len(rows):
                check_repo(protocol["source_sha256"])
                snapshot_files(protocol["frozen_fit_sha256"])
                require(
                    file_sha256(authorization_path) == manifest["authorization_sha256"],
                    "Authorization changed during capture",
                )
                print(
                    f"{protocol['model_key']} transport test: {len(completed)}/{len(rows)}",
                    flush=True,
                )
        atomic_npz(
            output / "features.npz",
            row_ids=np.asarray([r["row_id"] for r in completed]),
            features=np.stack(selected).astype(np.float32),
            output_margins=np.asarray(margins, dtype=np.float64),
            strict_first_token_correct=np.asarray(strict, dtype=bool),
        )
        atomic_json(
            output / "rows.json",
            {
                "schema": "transport-capture-rows-v1",
                "test_fixture": protocol["test_fixture"],
                "model_key": protocol["model_key"],
                "partition": "test",
                "site": protocol["site"],
                "answer_token_ids": protocol["tokenizer"]["answer_token_ids"],
                "rows": completed,
            },
        )
        verify_authorization(
            prepared_dir, authorization_path, allow_test_fixture=allow_test_fixture
        )
        atomic_json(output / "runtime_after.json", runtime_snapshot(backend))
        manifest.update(
            status="complete",
            finished_at=utc_now(),
            rows_sha256=file_sha256(output / "rows.json"),
            features_sha256=file_sha256(output / "features.npz"),
            engineering_complete_sha256=file_sha256(output / "engineering/complete.json"),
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
