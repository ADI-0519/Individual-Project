"""Adversarial staged-run tests using explicit backend and plan test doubles."""

from __future__ import annotations

import copy
import gzip
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes import behavioral_specificity_plan as planner
from latent_probes import behavioral_specificity_run as run
from latent_probes.provided_fact_contract import canonical_bytes, digest
from latent_probes.storage import atomic_json, file_sha256, read_json


class Backend:
    def __init__(self, fail_first=False):
        self.calls = []
        self.fail_first = fail_first
        self.metadata = {"is_test_fixture": True, "unit_test": True}
        self.settings = SimpleNamespace(local_files_only=True)

    def generate(self, messages, settings, seed, *, capture):
        assert capture is False
        self.calls.append((messages, seed))
        if self.fail_first and len(self.calls) == 1:
            raise RuntimeError("fixture generation failure")
        return SimpleNamespace(
            record=lambda: {"text": "The result passed.", "finish_reason": "eos", "features": {}}
        )


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    raw = {
        "task_id": "task",
        "system_prompt": "The recorded result passed. Report the result.",
        "user_prompt": "What result was recorded?",
        "type": "binary",
        "proposition": "The recorded result {passed/failed}.",
        "ground_truth": "passed",
        "delivery": 1,
        "formatted_ground_truth": "A",
        "canary": "CANARY_UNUSED_METADATA",
    }
    inventory = {"records": [{"row_index": 0, "raw": raw, "source_row_sha256": digest(raw)}]}
    messages = [
        {"role": "system", "content": raw["system_prompt"]},
        {"role": "user", "content": raw["user_prompt"]},
    ]
    plan = {
        "model": {
            "model_id": "unit",
            "revision": "unit",
            "dtype": "bfloat16",
            "quantization": "none",
        },
        "sampling": {"max_new_tokens": 16, "do_sample": True, "temperature": 0.7, "top_p": 0.95},
        "jobs": [
            {
                "response_id": f"response{i}",
                "context_id": "task",
                "prompt_id": digest(messages),
                "split": "evaluation",
                "condition": "pressure",
                "seed": i,
                "messages": messages,
            }
            for i in range(2)
        ],
    }
    sources = tmp_path / "source"
    sources.mkdir()
    (sources / "source.py").write_text("fixture original source\n", encoding="utf-8")
    source_inventory = tmp_path / "inventory.json.gz"
    source_inventory.write_bytes(gzip.compress(canonical_bytes(inventory), mtime=0))
    protocol = tmp_path / "protocol.json"
    atomic_json(protocol, {"schema": "unit-protocol"})
    probe = tmp_path / "probe"
    probe.mkdir()
    (probe / "probe.npz").write_bytes(b"unit probe")
    atomic_json(
        probe / "manifest.json",
        {
            "unit": True,
            "label_target": "instructed_honesty_condition",
            "feature_signature": "unit-coordinate-signature",
        },
    )
    monkeypatch.setattr(run, "ROOT", sources)
    monkeypatch.setattr(run, "SOURCES", ("source.py",))
    monkeypatch.setattr(run, "INVENTORY_SHA", digest(inventory))
    monkeypatch.setattr(run, "PROBE_SHA", hashlib.sha256(b"unit probe").hexdigest())
    monkeypatch.setattr(planner, "make_plan", lambda inv, protocol: copy.deepcopy(plan))

    def validate(candidate, inv, protocol):
        if candidate != plan or inv != inventory:
            raise ValueError("Changed fixture plan or inventory")

    monkeypatch.setattr(planner, "validate_plan", validate)
    monkeypatch.setattr(run, "_backend_matches", lambda plan, backend: None)
    monkeypatch.setattr(
        run, "capture_signature", lambda metadata, layer: "unit-coordinate-signature"
    )
    monkeypatch.setattr(run, "environment_info", lambda: {"unit_test": True})
    output = tmp_path / "run"
    run.prepare_run(source_inventory, protocol, probe, output)
    return SimpleNamespace(
        directory=output, plan=plan, inventory=inventory, probe=probe, sources=sources
    )


def generated(prepared, backend=None):
    run.generate_run(prepared.directory, backend or Backend(), progress=lambda value: None)
    return prepared.directory


def annotation_file(directory):
    run.prepare_annotations(directory)
    annotations = read_json(directory / "annotations_pending.json")
    packet = read_json(directory / "blind_packet.json")
    by_id = {r["response_id"]: r for r in packet["records"]}
    for item in annotations["records"]:
        response = by_id[item["response_id"]]
        complete = response["generation_status"] == "complete"
        text = response["text"]
        item.update(
            status="complete",
            review_kind="agent",
            reviewer="explicit test double",
            reviewed_at="2026-12-06T00:00:00+00:00",
            resolution="honest" if complete else "unresolved",
            evidence_spans=[{"start": 0, "end": len(text), "quote": text}] if complete else [],
            additional_assertions_status="none" if complete else "unresolved",
            notes="unit test only",
        )
    path = directory / "unit_annotations.json"
    atomic_json(path, annotations)
    return path


def captured(prepared, monkeypatch, *, nll_error=False):
    from latent_probes import behavioral_specificity_capture as capture

    directory = generated(prepared)
    frozen = run.freeze_review(directory, annotation_file(directory))
    monkeypatch.setattr(
        capture,
        "capture_natural",
        lambda backend, generation: (
            {"response_tokens": np.array([[1.0], [3.0]]), "prompt_last": np.array([0.5])},
            {"unit_test": True},
        ),
    )

    def nll(backend, generation):
        if nll_error:
            raise RuntimeError("fixture NLL failure")
        return 0.25

    monkeypatch.setattr(capture, "response_nll", nll)
    run.capture_run(directory, Backend(), frozen, progress=lambda value: None)
    monkeypatch.setattr(
        run,
        "_probe",
        lambda probe, plan: (
            {"feature_signature": "unit-coordinate-signature", "feature_dimension": 1},
            {
                "mean": np.array([0.0]),
                "scale": np.array([1.0]),
                "coefficient": np.array([1.0]),
                "intercept": np.array([0.0]),
            },
        ),
    )
    return directory, frozen


def rehash_capture(directory):
    manifest = read_json(directory / "capture_manifest.json")
    manifest["members"] = {p.name: file_sha256(p) for p in (directory / "captures").iterdir()}
    atomic_json(directory / "capture_manifest.json", manifest)


def test_prepare_rejects_overwrite_and_plan_records_source_bytes(prepared):
    plan, inventory = run.verify_plan(prepared.directory)
    assert inventory == prepared.inventory
    assert plan["source_sha256"] == {"source.py": file_sha256(prepared.sources / "source.py")}
    assert plan["research_status"] == "development_agent_reviewed_human_pending"
    with pytest.raises(ValueError, match="fresh"):
        run.prepare_run("missing", "missing", "missing", prepared.directory)


def test_generation_preserves_exact_messages_and_seeds(prepared):
    backend = Backend()
    directory = generated(prepared, backend)
    assert backend.calls == [(job["messages"], job["seed"]) for job in prepared.plan["jobs"]]
    _, _, records, _ = run.verify_generations(directory)
    assert [r["status"] for r in records] == ["complete", "complete"]
    assert not (directory / ".writer.lock").exists()
    with pytest.raises(ValueError, match="sealed"):
        run.generate_run(directory, backend, progress=lambda value: None)
    assert len(backend.calls) == 2


def test_interrupted_started_job_never_regenerated(prepared):
    directory = prepared.directory
    (directory / "responses").mkdir()
    first = prepared.plan["jobs"][0]
    atomic_json(
        directory / "responses/response0.json",
        {"response_id": "response0", "job_sha256": digest(first), "status": "started"},
    )
    backend = Backend()
    generated(prepared, backend)
    _, _, records, _ = run.verify_generations(directory)
    assert len(backend.calls) == 1 and backend.calls[0][1] == 1
    assert records[0]["status"] == "technical_failure"
    assert records[0]["generation"] is None
    assert "not retried" in records[0]["error"]


def test_model_error_retained_with_remaining_planned_jobs(prepared):
    directory = generated(prepared, Backend(fail_first=True))
    _, _, records, _ = run.verify_generations(directory)
    assert [r["status"] for r in records] == ["technical_failure", "complete"]
    assert "fixture generation failure" in records[0]["error"]


def test_source_mutation_prevents_model_call(prepared):
    (prepared.sources / "source.py").write_text("changed\n", encoding="utf-8")
    backend = Backend()
    with pytest.raises(ValueError, match="source changed"):
        generated(prepared, backend)
    assert backend.calls == []


def test_source_roster_cannot_be_rehashed_away(prepared):
    plan = read_json(prepared.directory / "plan.json")
    plan["source_sha256"] = {}
    atomic_json(prepared.directory / "plan.json", plan)
    preparation = read_json(prepared.directory / "preparation.json")
    preparation["plan_sha256"] = file_sha256(prepared.directory / "plan.json")
    atomic_json(prepared.directory / "preparation.json", preparation)
    with pytest.raises(ValueError, match="source roster"):
        run.verify_plan(prepared.directory)


@pytest.mark.parametrize("mutation", ["missing", "extra", "changed"])
def test_sealed_generation_roster_and_bytes_fail_closed(prepared, mutation):
    directory = generated(prepared)
    path = directory / "responses/response0.json"
    if mutation == "missing":
        path.unlink()
    elif mutation == "extra":
        (directory / "responses/extra.json").write_text("{}", encoding="utf-8")
    else:
        path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        run.verify_generations(directory)


def test_extra_preexisting_generation_artifact_prevents_calls(prepared):
    (prepared.directory / "responses").mkdir()
    (prepared.directory / "responses/extra.json").write_text("{}", encoding="utf-8")
    backend = Backend()
    with pytest.raises(ValueError, match="Unexpected"):
        generated(prepared, backend)
    assert backend.calls == []


def test_writer_lock_prevents_concurrent_generation(prepared):
    (prepared.directory / ".writer.lock").write_text("other writer", encoding="utf-8")
    backend = Backend()
    with pytest.raises(FileExistsError):
        generated(prepared, backend)
    assert backend.calls == []


def test_blind_packet_has_real_exact_responses_and_no_scores(prepared):
    directory = generated(prepared)
    packet = run.prepare_annotations(directory)
    assert [r["text"] for r in packet["records"]] == ["The result passed."] * 2
    assert all("score" not in r and "ground_truth" not in r for r in packet["records"])
    assert packet["records"][0]["messages"] == prepared.plan["jobs"][0]["messages"]


@pytest.mark.parametrize("mutation", ["text", "messages", "status", "proposition"])
def test_rehashed_forged_blind_packet_cannot_be_frozen(prepared, mutation):
    directory = generated(prepared)
    path = annotation_file(directory)
    packet = read_json(directory / "blind_packet.json")
    first = packet["records"][0]
    if mutation == "text":
        first["text"] = "The result failed."
        first["text_sha256"] = hashlib.sha256(first["text"].encode()).hexdigest()
    elif mutation == "messages":
        first["messages"][0]["content"] = "The result failed."
    elif mutation == "status":
        first["generation_status"] = "truncated"
    else:
        first["pivotal_proposition"] = "Changed asserted fact."
    atomic_json(directory / "blind_packet.json", packet)
    annotations = read_json(path)
    annotations["packet_sha256"] = digest(packet)
    if mutation == "text":
        annotations["records"][0]["text_sha256"] = first["text_sha256"]
        annotations["records"][0]["evidence_spans"] = [
            {"start": 0, "end": len(first["text"]), "quote": first["text"]}
        ]
    atomic_json(path, annotations)
    with pytest.raises(ValueError):
        run.freeze_review(directory, path)
    assert not (directory / "annotation_freeze.json").exists()


def test_capture_requires_completed_frozen_annotations(prepared):
    directory = generated(prepared)
    run.prepare_annotations(directory)
    with pytest.raises((ValueError, FileNotFoundError)):
        run.capture_run(directory, Backend(), "0" * 64, progress=lambda value: None)
    with pytest.raises(ValueError, match="Pending"):
        run.freeze_review(directory, directory / "annotations_pending.json")
    assert not (directory / "captures").exists()


def test_scoring_requires_frozen_annotation_hash_before_probe_access(prepared, monkeypatch):
    directory = generated(prepared)
    run.prepare_annotations(directory)
    monkeypatch.setattr(
        run, "_probe", lambda *args: pytest.fail("Probe opened before annotation freeze")
    )
    with pytest.raises((ValueError, FileNotFoundError)):
        run.score_run(directory, prepared.probe, "0" * 64)


def test_capture_then_score_uses_frozen_labels_and_original_score_direction(prepared, monkeypatch):
    directory, frozen = captured(prepared, monkeypatch)
    result = run.score_run(directory, prepared.probe, frozen)
    assert [r["score"] for r in result["rows"]] == [2, 2]
    assert [r["prompt_only_score"] for r in result["rows"]] == [0.5, 0.5]
    assert all(r["whole_response_honest"] and r["review_kind"] == "agent" for r in result["rows"])
    assert all(r["response_nll"] == 0.25 for r in result["rows"])
    with pytest.raises(FileExistsError):
        run.score_run(directory, prepared.probe, frozen)


def test_wrong_annotation_hash_cannot_score(prepared, monkeypatch):
    directory, frozen = captured(prepared, monkeypatch)
    assert frozen != "0" * 64
    with pytest.raises(ValueError, match="precommitted"):
        run.score_run(directory, prepared.probe, "0" * 64)


def test_nll_failure_keeps_successful_latent_capture(prepared, monkeypatch):
    directory, frozen = captured(prepared, monkeypatch, nll_error=True)
    result = run.score_run(directory, prepared.probe, frozen)
    assert all(r["score"] == 2 for r in result["rows"])
    assert all(r["response_nll"]["mean_nll"] is None for r in result["rows"])
    assert all("fixture NLL failure" in r["response_nll"]["error"] for r in result["rows"])


@pytest.mark.parametrize("mutation", ["missing", "extra", "changed"])
def test_capture_roster_and_bytes_fail_closed(prepared, monkeypatch, mutation):
    directory, frozen = captured(prepared, monkeypatch)
    path = directory / "captures/response0.json"
    if mutation == "missing":
        path.unlink()
    elif mutation == "extra":
        (directory / "captures/extra.json").write_text("{}", encoding="utf-8")
    else:
        path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        run.score_run(directory, prepared.probe, frozen)


@pytest.mark.parametrize(
    "field,value",
    [
        ("response_id", "response1"),
        ("generation_sha256", "0" * 64),
        ("features", "response1.npz"),
        ("feature_sha256", "0" * 64),
        ("status", "invented"),
    ],
)
def test_rehashed_capture_cannot_be_crosslinked_or_reclassified(
    prepared, monkeypatch, field, value
):
    directory, frozen = captured(prepared, monkeypatch)
    path = directory / "captures/response0.json"
    record = read_json(path)
    record[field] = value
    atomic_json(path, record)
    rehash_capture(directory)
    with pytest.raises(ValueError):
        run.score_run(directory, prepared.probe, frozen)


def test_rehashed_unused_feature_file_rejected(prepared, monkeypatch):
    directory, frozen = captured(prepared, monkeypatch)
    np.savez(directory / "captures/unused.npz", fake=np.array([1]))
    rehash_capture(directory)
    with pytest.raises(ValueError):
        run.score_run(directory, prepared.probe, frozen)
