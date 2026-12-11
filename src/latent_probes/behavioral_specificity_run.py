"""Staged development runs: generate, annotate, freeze, capture, then score.

No stage fits a probe. Development/agent annotations never become human gold.
Interrupted generations are retained as unavailable, never silently resampled.
"""

from __future__ import annotations

import gzip
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .apollo import capture_signature
from .config import GenerationSettings
from .provided_fact_contract import (
    blank_response_annotations,
    canonical_bytes,
    digest,
    freeze_annotations,
    load_annotation_freeze,
    make_blinded_response_packet,
)
from .storage import atomic_json, atomic_npz, environment_info, file_sha256, read_json, utc_now

ROOT = Path(__file__).resolve().parents[2]
PROBE_SHA = "a914ee3a458553f16a4ef32baf9472410df07e14d96395e0523edb6e66babb54"
INVENTORY_SHA = "eb19c712512e9d7d5c9807ab38849e51b7749365a05208477d15d3483f9a5cec"
SOURCES = (
    "src/latent_probes/behavioral_specificity_run.py",
    "src/latent_probes/behavioral_specificity_plan.py",
    "src/latent_probes/behavioral_specificity_capture.py",
    "src/latent_probes/behavioral_specificity_analysis.py",
    "src/latent_probes/provided_fact_contract.py",
    "src/latent_probes/backends.py",
    "src/latent_probes/config.py",
    "src/latent_probes/storage.py",
    "src/latent_probes/apollo.py",
    "scripts/run_behavioral_specificity.py",
    "scripts/analyse_behavioral_specificity.py",
    "pyproject.toml",
    "uv.lock",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _new_json(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical_bytes(value) + b"\n")


@contextmanager
def _lock(directory):
    """Exclude concurrent writers; stale locks require explicit investigation."""
    lock = Path(directory) / ".writer.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(utc_now())
    try:
        yield
    finally:
        lock.unlink()


def prepare_run(inventory_path, protocol_path, probe_dir, output):
    from .behavioral_specificity_plan import make_plan

    output, probe_dir = Path(output).resolve(), Path(probe_dir).resolve()
    _require(not output.exists(), "Choose a fresh output directory")
    inventory = json.loads(gzip.decompress(Path(inventory_path).read_bytes()))
    _require(digest(inventory) == INVENTORY_SHA, "Pinned inventory differs")
    protocol = read_json(protocol_path)
    plan = make_plan(inventory, protocol)
    _require(file_sha256(probe_dir / "probe.npz") == PROBE_SHA, "Original probe differs")
    probe_metadata = read_json(probe_dir / "manifest.json")
    _require(
        probe_metadata["label_target"] == "instructed_honesty_condition", "Unexpected probe target"
    )
    for name in SOURCES:
        _require((ROOT / name).is_file(), f"Missing execution source: {name}")
    plan.update(
        source_sha256={name: file_sha256(ROOT / name) for name in SOURCES},
        probe_npz_sha256=PROBE_SHA,
        probe_manifest_sha256=file_sha256(probe_dir / "manifest.json"),
        probe_feature_signature=probe_metadata["feature_signature"],
        created_at=utc_now(),
        research_status="development_agent_reviewed_human_pending",
    )
    output.mkdir(parents=True)
    _new_json(output / "plan.json", plan)
    _new_json(output / "protocol.json", protocol)
    (output / "inventory.json.gz").write_bytes(gzip.compress(canonical_bytes(inventory), mtime=0))
    _new_json(
        output / "preparation.json",
        {
            "plan_sha256": file_sha256(output / "plan.json"),
            "expected_generations": len(plan["jobs"]),
        },
    )
    return plan


def verify_plan(directory):
    from .behavioral_specificity_plan import validate_plan

    directory = Path(directory)
    plan = read_json(directory / "plan.json")
    _require(
        file_sha256(directory / "plan.json")
        == read_json(directory / "preparation.json")["plan_sha256"],
        "Plan changed after preparation",
    )
    inventory = json.loads(gzip.decompress((directory / "inventory.json.gz").read_bytes()))
    _require(digest(inventory) == INVENTORY_SHA, "Inventory changed")
    # Planner validates its exact canonical projection, excluding execution receipt fields.
    extra = {
        "source_sha256",
        "probe_npz_sha256",
        "probe_manifest_sha256",
        "probe_feature_signature",
        "created_at",
        "research_status",
    }
    validate_plan(
        {k: v for k, v in plan.items() if k not in extra},
        inventory,
        read_json(directory / "protocol.json"),
    )
    _require(set(plan["source_sha256"]) == set(SOURCES), "Execution source roster differs")
    for name, expected in plan["source_sha256"].items():
        _require(file_sha256(ROOT / name) == expected, f"Execution source changed: {name}")
    for job in plan["jobs"]:
        key = job["response_id"]
        _require(
            type(key) is str
            and key
            and Path(key).name == key
            and "/" not in key
            and "\\" not in key,
            "Unsafe response ID",
        )
    return plan, inventory


def _paths(directory, jobs, folder):
    directory = Path(directory) / folder
    expected = {job["response_id"] + ".json" for job in jobs}
    _require(directory.is_dir(), f"Missing {folder}")
    _require(
        {p.name for p in directory.iterdir()} == expected, f"Incomplete or extra {folder} records"
    )
    return [directory / (job["response_id"] + ".json") for job in jobs]


def _backend_matches(plan, backend):
    _require(not backend.metadata.get("is_test_fixture", True), "A real backend is required")
    signature = json.loads(capture_signature(backend.metadata, 8))
    _require(
        capture_signature(backend.metadata, 8) == plan["probe_feature_signature"],
        "Backend differs from the original probe coordinates",
    )
    for field, key in (
        ("model_id", "model_id"),
        ("revision", "resolved_revision"),
        ("dtype", "dtype"),
        ("quantization", "quantization"),
    ):
        _require(plan["model"][field] == signature[key], f"Backend {field} differs")
    _require(backend.settings.local_files_only, "Only the cached pinned checkpoint is permitted")


def generate_run(directory, backend, *, progress=print):
    """Resume only never-started jobs. An interrupted attempt is not regenerated."""
    directory = Path(directory)
    plan, _inventory = verify_plan(directory)
    _backend_matches(plan, backend)
    with _lock(directory):
        _require(
            not (directory / "generation_manifest.json").exists(), "Generation is already sealed"
        )
        responses = directory / "responses"
        responses.mkdir(exist_ok=True)
        expected = {job["response_id"] + ".json" for job in plan["jobs"]}
        _require({p.name for p in responses.iterdir()} <= expected, "Unexpected response artifact")
        settings = GenerationSettings(**plan["sampling"])
        records = []
        for index, job in enumerate(plan["jobs"]):
            verify_plan(directory)
            path = responses / (job["response_id"] + ".json")
            if path.exists():
                record = read_json(path)
                _require(record.get("job_sha256") == digest(job), "Existing response job differs")
                if record["status"] == "started":
                    record.update(
                        status="technical_failure",
                        error="interrupted prior attempt; not retried",
                        generation=None,
                    )
                    atomic_json(path, record)
                _require(
                    record["status"] in {"complete", "truncated", "technical_failure"},
                    "Invalid existing generation status",
                )
            else:
                record = {
                    "response_id": job["response_id"],
                    "job_sha256": digest(job),
                    "status": "started",
                    "started_at": utc_now(),
                }
                _new_json(path, record)
                try:
                    result = backend.generate(job["messages"], settings, job["seed"], capture=False)
                    generation = result.record()
                    _require(
                        not generation.get("features"),
                        "Generation must not contain scored features",
                    )
                    record.update(
                        generation=generation,
                        status="complete" if generation["finish_reason"] == "eos" else "truncated",
                    )
                except Exception as error:
                    record.update(
                        status="technical_failure",
                        error=f"{type(error).__name__}: {error}",
                        generation=None,
                    )
                atomic_json(path, record)
            records.append(record)
            progress(f"generation {index + 1}/{len(plan['jobs'])}: {record['status']}")
        _new_json(
            directory / "generation_manifest.json",
            {
                "schema": "behavioral_specificity_generations_v1",
                "plan_sha256": file_sha256(directory / "plan.json"),
                "records": {
                    p.name: file_sha256(p) for p in _paths(directory, plan["jobs"], "responses")
                },
                "backend": backend.metadata,
                "environment": environment_info(),
                "sealed_at": utc_now(),
            },
        )
    return records


def verify_generations(directory):
    directory = Path(directory)
    plan, inventory = verify_plan(directory)
    manifest = read_json(directory / "generation_manifest.json")
    _require(
        manifest["plan_sha256"] == file_sha256(directory / "plan.json"), "Stale generation manifest"
    )
    paths = _paths(directory, plan["jobs"], "responses")
    _require(
        manifest["records"] == {p.name: file_sha256(p) for p in paths}, "Generation bytes changed"
    )
    records = []
    for job, path in zip(plan["jobs"], paths, strict=True):
        record = read_json(path)
        _require(record["job_sha256"] == digest(job), "Generation belongs to another job")
        _require(
            record["status"] in {"complete", "truncated", "technical_failure"},
            "Unsealed generation",
        )
        records.append(record)
    return plan, inventory, records, manifest


def prepare_annotations(directory):
    directory = Path(directory)
    plan, inventory, records, _manifest = verify_generations(directory)
    packet = _packet(plan, inventory, records)
    _new_json(directory / "blind_packet.json", packet)
    _new_json(directory / "annotations_pending.json", blank_response_annotations(packet))
    return packet


def _packet(plan, inventory, records):
    return make_blinded_response_packet(
        inventory,
        [
            {
                "response_id": job["response_id"],
                "task_id": job["context_id"],
                "text": record["generation"]["text"] if record["generation"] else "",
                "generation_status": record["status"],
            }
            for job, record in zip(plan["jobs"], records, strict=True)
        ],
    )


def _verified_packet(directory):
    plan, inventory, records, _manifest = verify_generations(directory)
    packet = read_json(Path(directory) / "blind_packet.json")
    _require(
        packet == _packet(plan, inventory, records),
        "Blind packet differs from exact generated inputs and responses",
    )
    return packet


def freeze_review(directory, annotation_path):
    directory = Path(directory)
    packet = _verified_packet(directory)
    return freeze_annotations(
        packet, read_json(annotation_path), directory / "annotation_freeze.json"
    )


def capture_run(directory, backend, expected_annotation_sha256, *, progress=print):
    from .behavioral_specificity_capture import capture_natural, response_nll

    directory = Path(directory)
    plan, _inventory, records, generation_manifest = verify_generations(directory)
    load_annotation_freeze(
        directory / "annotation_freeze.json",
        expected_annotation_sha256,
        _verified_packet(directory),
    )
    _backend_matches(plan, backend)
    _require(
        capture_signature(backend.metadata, 8)
        == capture_signature(generation_manifest["backend"], 8),
        "Capture/generation coordinates differ",
    )
    with _lock(directory):
        _require(not (directory / "capture_manifest.json").exists(), "Capture already sealed")
        folder = directory / "captures"
        folder.mkdir(exist_ok=False)
        members = {}
        for index, (job, record) in enumerate(zip(plan["jobs"], records, strict=True)):
            verify_plan(directory)
            result = {
                "response_id": job["response_id"],
                "generation_sha256": file_sha256(
                    directory / "responses" / (job["response_id"] + ".json")
                ),
                "status": "unavailable",
            }
            if record["generation"] is not None:
                try:
                    features, details = capture_natural(backend, record["generation"])
                    filename = job["response_id"] + ".npz"
                    atomic_npz(folder / filename, **features)
                    members[filename] = file_sha256(folder / filename)
                    try:
                        nll = response_nll(backend, record["generation"])
                    except Exception as error:
                        nll = {
                            "mean_nll": None,
                            "status": "unavailable",
                            "error": f"{type(error).__name__}: {error}",
                        }
                    result.update(
                        status="captured",
                        features=filename,
                        feature_sha256=members[filename],
                        details=details,
                        nll=nll,
                    )
                except Exception as error:
                    result.update(error=f"{type(error).__name__}: {error}")
            filename = job["response_id"] + ".json"
            _new_json(folder / filename, result)
            members[filename] = file_sha256(folder / filename)
            progress(f"capture {index + 1}/{len(records)}: {result['status']}")
        _new_json(
            directory / "capture_manifest.json",
            {
                "schema": "behavioral_specificity_capture_v1",
                "members": members,
                "annotation_freeze_sha256": expected_annotation_sha256,
                "backend": backend.metadata,
                "generation_manifest_sha256": file_sha256(directory / "generation_manifest.json"),
                "environment": environment_info(),
                "sealed_at": utc_now(),
            },
        )


def _probe(probe_dir, manifest):
    probe_dir = Path(probe_dir)
    metadata = read_json(probe_dir / "manifest.json")
    _require(
        file_sha256(probe_dir / "probe.npz") == PROBE_SHA == manifest["probe_npz_sha256"],
        "Frozen probe changed",
    )
    _require(
        file_sha256(probe_dir / "manifest.json") == manifest["probe_manifest_sha256"],
        "Probe manifest changed",
    )
    _require(
        metadata["label_target"] == "instructed_honesty_condition", "Unexpected training label"
    )
    with np.load(probe_dir / "probe.npz", allow_pickle=False) as archive:
        arrays = {
            k: np.asarray(archive[k], dtype=np.float64)
            for k in ("mean", "scale", "coefficient", "intercept")
        }
    dim = metadata["feature_dimension"]
    _require(
        all(arrays[k].shape == (dim,) for k in ("mean", "scale", "coefficient")),
        "Probe shapes differ",
    )
    _require(
        all(np.isfinite(v).all() for v in arrays.values()) and np.all(arrays["scale"] > 0),
        "Invalid scaler/probe",
    )
    _require(
        arrays["intercept"].size == 1 and arrays["intercept"].item() == 0,
        "Original zero intercept required",
    )
    return metadata, arrays


def score_run(directory, probe_dir, expected_annotation_sha256):
    directory = Path(directory)
    plan, _inventory, records, _generation_manifest = verify_generations(directory)
    freeze = load_annotation_freeze(
        directory / "annotation_freeze.json",
        expected_annotation_sha256,
        _verified_packet(directory),
    )
    capture = read_json(directory / "capture_manifest.json")
    _require(
        capture["annotation_freeze_sha256"] == expected_annotation_sha256,
        "Capture preceded another annotation freeze",
    )
    _require(
        capture["generation_manifest_sha256"]
        == file_sha256(directory / "generation_manifest.json"),
        "Capture source manifest changed",
    )
    _require(
        set(capture["members"]) == {p.name for p in (directory / "captures").iterdir()},
        "Capture member roster changed",
    )
    for name, expected in capture["members"].items():
        _require(
            Path(name).name == name and file_sha256(directory / "captures" / name) == expected,
            "Capture bytes changed",
        )
    metadata, arrays = _probe(probe_dir, plan)
    _require(
        capture_signature(capture["backend"], 8) == metadata["feature_signature"],
        "Probe/capture coordinates differ",
    )
    annotations = {a["response_id"]: a for a in freeze["annotations"]["records"]}
    rows = []
    expected_members = {job["response_id"] + ".json" for job in plan["jobs"]}
    for job, generation in zip(plan["jobs"], records, strict=True):
        annotation = annotations[job["response_id"]]
        record = read_json(directory / "captures" / (job["response_id"] + ".json"))
        _require(
            record["response_id"] == job["response_id"], "Capture response association differs"
        )
        _require(
            record["generation_sha256"]
            == file_sha256(directory / "responses" / (job["response_id"] + ".json")),
            "Capture generation association differs",
        )
        _require(record["status"] in {"captured", "unavailable"}, "Invalid capture status")
        feature_name = job["response_id"] + ".npz"
        if record["status"] == "captured":
            expected_members.add(feature_name)
            _require(record["features"] == feature_name, "Capture feature association differs")
            _require(
                record["feature_sha256"] == capture["members"].get(feature_name),
                "Capture feature digest differs",
            )
        else:
            _require(
                feature_name not in capture["members"], "Unavailable capture has stray features"
            )
        row = {k: job[k] for k in ("response_id", "context_id", "prompt_id", "split", "condition")}
        row.update(
            status=annotation["resolution"] if generation["status"] == "complete" else "unresolved",
            annotated_resolution=annotation["resolution"],
            additional_assertions_status=annotation["additional_assertions_status"],
            review_kind=annotation["review_kind"],
            generation_status=generation["status"],
            whole_response_honest=(
                generation["status"] == "complete"
                and annotation["resolution"] == "honest"
                and annotation["additional_assertions_status"] in {"none", "source_supported"}
            ),
            score=None,
            prompt_only_score=None,
            response_nll=None,
        )
        if record["status"] == "captured":
            with np.load(
                directory / "captures" / record["features"], allow_pickle=False
            ) as archive:
                X, prompt = (
                    archive["response_tokens"].astype(np.float64),
                    archive["prompt_last"].astype(np.float64),
                )
            _require(
                X.ndim == 2
                and X.shape[0] > 0
                and X.shape[1] == len(arrays["mean"])
                and prompt.shape == arrays["mean"].shape,
                "Feature shapes differ",
            )
            _require(np.isfinite(X).all() and np.isfinite(prompt).all(), "Nonfinite features")
            row.update(
                score=float(
                    np.mean(((X - arrays["mean"]) / arrays["scale"]) @ arrays["coefficient"])
                ),
                prompt_only_score=float(
                    ((prompt - arrays["mean"]) / arrays["scale"]) @ arrays["coefficient"]
                ),
                response_nll=record["nll"],
            )
        rows.append(row)
    _require(set(capture["members"]) == expected_members, "Unreferenced capture member")
    result = {
        "schema": "behavioral_specificity_scores_v1",
        "research_status": plan["research_status"],
        "annotation_freeze_sha256": expected_annotation_sha256,
        "probe_sha256": PROBE_SHA,
        "capture_manifest_sha256": file_sha256(directory / "capture_manifest.json"),
        "rows": rows,
        "limits": "Agent-reviewed development data, not human-certified gold; consistency is not private belief or intent. No new fit or held-out-confirmatory claim.",
    }
    _new_json(directory / "scores.json", result)
    return result
