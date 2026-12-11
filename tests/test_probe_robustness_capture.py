"""Post-annotation replay checks with explicit synthetic, score-free fixtures."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_probe_robustness_run import Backend, execute
from test_probe_robustness_run import prepared as prepared

from latent_probes import probe_robustness_capture as capture
from latent_probes import probe_robustness_run as generation
from latent_probes.storage import atomic_json, file_sha256, read_json


class CaptureBackend(Backend):
    def __init__(self):
        super().__init__()
        self.metadata["hidden_size"] = 2
        self.tokenizer.all_special_ids = [999]
        self.capture_calls = []
        self.nll_calls = []


def setup(prepared, monkeypatch, *, backend=None, freeze=True):
    execute(prepared, backend)
    monkeypatch.setattr(capture, "ROOT", prepared.root)
    monkeypatch.setattr(capture, "CAPTURE_SOURCES", ("capture.py",))
    (prepared.root / "capture.py").write_text("explicit fixture capture source\n", encoding="utf-8")
    plan, responses = generation.verify_generations(prepared.source, prepared.output)
    ledger = {
        "schema": "probe_robustness_annotations_v1",
        "reviewer_kind": "agent",
        "human_review_status": "not human gold; explicit test fixtures",
        "generation_manifest_sha256": file_sha256(prepared.output / "generation_manifest.json"),
        "records": [
            {
                "response_id": job["response_id"],
                "resolution": ("correct" if index != 2 else "contrary")
                if response["generation"]
                else "unresolved",
                "whole_response_verified": index == 0 and response["status"] == "complete",
                "evidence_quotes": ["passed"] if response["generation"] else [],
                "rationale": "Explicit synthetic label for a software test, never a research result.",
            }
            for index, (job, response) in enumerate(zip(plan["jobs"], responses, strict=True))
        ],
    }
    path = prepared.root / "input_annotations.json"
    atomic_json(path, ledger)

    def fake_capture(backend, saved):
        backend.capture_calls.append(saved)
        prompt, response = saved["prompt_token_ids"], saved["generated_token_ids"]
        ids = prompt + response
        positions = [len(prompt) + index for index, token in enumerate(response) if token != 999]
        return {
            "prompt_last": np.array([0, 1], dtype=np.float32),
            "response_tokens": np.tile(np.array([[2, 4]], dtype=np.float32), (len(positions), 1)),
        }, {
            "selected_token_positions": positions,
            "selected_token_ids": [ids[index] for index in positions],
        }

    def fake_nll(backend, saved):
        backend.nll_calls.append(saved)
        return {"mean_nll": 1.5, "extra_forwards": 1}

    monkeypatch.setattr(capture, "capture_natural", fake_capture)
    monkeypatch.setattr(capture, "response_nll", fake_nll)
    monkeypatch.setattr(
        capture,
        "_load_probe",
        lambda plan: (
            {"feature_signature": plan["probe"]["feature_signature"]},
            {
                "mean": np.array([0, 2]),
                "scale": np.array([1, 2]),
                "coefficient": np.array([1, 1]),
                "intercept": np.array([0]),
            },
        ),
    )
    sha = capture.freeze_annotations(prepared.source, prepared.output, path) if freeze else None
    return SimpleNamespace(path=path, ledger=ledger, sha=sha)


def replay(prepared, annotations, backend=None):
    return capture.capture(
        prepared.source,
        prepared.output,
        backend or CaptureBackend(),
        annotations.sha,
        allow_test_fixture=True,
        progress=lambda value: None,
    )


def score(prepared, annotations, **kwargs):
    return capture.score(
        prepared.source, prepared.output, annotations.sha, allow_test_fixture=True, **kwargs
    )


def threshold(prepared, annotations, value=None):
    from latent_probes.probe_robustness_analysis import calibrate

    score(prepared, annotations)
    path = prepared.output / "threshold.json"
    record = calibrate(
        read_json(prepared.output / "calibration_scores.json"),
        calibration_scores_sha256=file_sha256(prepared.output / "calibration_scores.json"),
    )
    if value is not None:
        record["threshold"] = value
    atomic_json(path, record)
    return path


def test_annotation_completeness_and_literal_evidence(prepared, monkeypatch):
    annotations = setup(prepared, monkeypatch, freeze=False)
    annotations.ledger["records"].pop()
    with pytest.raises(ValueError, match="Every scheduled response"):
        capture.validate_annotations(prepared.source, prepared.output, annotations.ledger)
    annotations.ledger = read_json(annotations.path)
    annotations.ledger["records"][0]["evidence_quotes"] = ["not present in this response"]
    with pytest.raises(ValueError, match="absent from the saved response"):
        capture.validate_annotations(prepared.source, prepared.output, annotations.ledger)


def test_capped_response_cannot_be_whole_verified(prepared, monkeypatch):
    annotations = setup(prepared, monkeypatch, backend=Backend(truncated=True), freeze=False)
    annotations.ledger["records"][0]["whole_response_verified"] = True
    with pytest.raises(ValueError, match="complete correct response"):
        capture.validate_annotations(prepared.source, prepared.output, annotations.ledger)


def test_freeze_is_write_once_and_checks_raw_ledger_and_sources(prepared, monkeypatch):
    annotations = setup(prepared, monkeypatch)
    with pytest.raises(ValueError, match="already exists"):
        capture.freeze_annotations(prepared.source, prepared.output, annotations.path)
    with pytest.raises(ValueError, match="Annotation hash differs"):
        capture.load_freeze(prepared.source, prepared.output, "0" * 64)
    (prepared.root / "capture.py").write_text("changed source\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Capture source changed"):
        capture.load_freeze(prepared.source, prepared.output, annotations.sha)


def test_raw_capture_and_original_margin_projection(prepared, monkeypatch):
    annotations = setup(prepared, monkeypatch)
    backend = CaptureBackend()
    result = replay(prepared, annotations, backend)
    assert result["captured"] == 3 and len(backend.capture_calls) == len(backend.nll_calls) == 3
    values = score(prepared, annotations)
    assert values["scope"] == "calibration" and len(values["rows"]) == 1
    assert values["rows"][0]["score"] == 3.0
    assert values["rows"][0]["response_nll"] == 1.5
    assert values["rows"][0]["eligible_correct"] is True
    assert not (prepared.output / "evaluation_scores.json").exists()


def test_missing_capture_does_not_remove_correct_response_eligibility(prepared, monkeypatch):
    annotations = setup(prepared, monkeypatch)
    original = capture.capture_natural

    def missing_first(backend, saved):
        if not backend.capture_calls:
            backend.capture_calls.append(saved)
            raise RuntimeError("explicit fixture capture failure")
        return original(backend, saved)

    monkeypatch.setattr(capture, "capture_natural", missing_first)
    result = replay(prepared, annotations)
    assert result["unavailable"] == 1 and result["captured"] == 2
    row = score(prepared, annotations)["rows"][0]
    assert row["eligible_correct"] is True and row["score"] is None
    assert row["response_nll"] == 1.5


def test_evaluation_requires_threshold_before_loading_probe(prepared, monkeypatch):
    annotations = setup(prepared, monkeypatch)
    replay(prepared, annotations)
    monkeypatch.setattr(
        capture, "_load_probe", lambda plan: pytest.fail("Probe opened before threshold check")
    )
    with pytest.raises(ValueError, match="previously frozen threshold"):
        score(prepared, annotations, scope="evaluation")


def test_unavailable_threshold_allows_evaluation_scores_but_is_immutable(prepared, monkeypatch):
    annotations = setup(prepared, monkeypatch)
    replay(prepared, annotations)
    path = threshold(prepared, annotations, None)
    values = score(prepared, annotations, scope="evaluation", threshold=path)
    assert len(values["rows"]) == 2
    assert values["threshold_sha256"] == file_sha256(path)
    assert values["rows"][1]["eligible_contrary"] is True
    changed = read_json(path)
    changed["threshold"] = 123.0
    atomic_json(path, changed)
    with pytest.raises(ValueError, match="Threshold changed"):
        score(prepared, annotations, scope="evaluation", threshold=path)


def test_forged_bound_cutoff_rejected_before_freeze_or_probe_access(prepared, monkeypatch):
    annotations = setup(prepared, monkeypatch)
    replay(prepared, annotations)
    path = threshold(prepared, annotations, 99.0)
    monkeypatch.setattr(
        capture,
        "_load_probe",
        lambda plan: pytest.fail("Probe opened before calibration reproduction"),
    )
    with pytest.raises(ValueError, match="declared calibration rule"):
        score(prepared, annotations, scope="evaluation", threshold=path)
    assert not (prepared.output / "threshold_freeze.json").exists()
    assert not (prepared.output / "evaluation_scores.json").exists()


def test_interrupted_capture_preserves_orphan_without_retrying(prepared, monkeypatch):
    annotations = setup(prepared, monkeypatch)
    original_nll = capture.response_nll

    def interrupted(backend, saved):
        raise KeyboardInterrupt("interrupted after feature write")

    monkeypatch.setattr(capture, "response_nll", interrupted)
    with pytest.raises(KeyboardInterrupt):
        replay(prepared, annotations)
    started = prepared.output / "captures/response-0.started.json"
    before = started.read_bytes()
    monkeypatch.setattr(capture, "response_nll", original_nll)
    backend = CaptureBackend()
    result = replay(prepared, annotations, backend)
    assert result["unavailable"] == 1 and result["captured"] == 2
    assert len(backend.capture_calls) == 2 and started.read_bytes() == before
    record = read_json(prepared.output / "captures/response-0.json")
    assert record["orphan_features"] == "response-0.npz"
    assert score(prepared, annotations)["rows"][0]["score"] is None


def test_sealed_features_tamper_and_fixture_scores_rejected(prepared, monkeypatch):
    annotations = setup(prepared, monkeypatch)
    replay(prepared, annotations)
    with pytest.raises(ValueError, match="Fixture captures"):
        capture.score(prepared.source, prepared.output, annotations.sha)
    (prepared.output / "captures/response-0.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Sealed capture changed"):
        score(prepared, annotations)


def test_cli_only_capture_phase_constructs_a_backend_once(prepared, monkeypatch, capsys):
    annotations = setup(prepared, monkeypatch)
    path = Path(__file__).resolve().parents[1] / "scripts/capture_probe_robustness.py"
    spec = importlib.util.spec_from_file_location("probe_robustness_capture_test_cli", path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    instances = []

    def factory(settings):
        backend = CaptureBackend()
        instances.append(backend)
        return backend

    common = ["--plan", str(prepared.source), "--run", str(prepared.output)]
    assert cli.main(["status", *common], backend_factory=factory) == 0
    assert instances == []
    args = [*common, "--annotation-sha256", annotations.sha]
    assert cli.main(["capture", *args], backend_factory=factory, allow_test_fixture=True) == 0
    assert len(instances) == 1 and instances[0].closed == 1
    assert cli.main(["capture", *args], backend_factory=factory) == 0
    assert cli.main(["score", *args], backend_factory=factory, allow_test_fixture=True) == 0
    assert len(instances) == 1
    assert '"rows": 1' in capsys.readouterr().out
