"""Frozen-input, interruption and score-blind-boundary checks without an LLM."""

from __future__ import annotations

import copy
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from latent_probes import probe_robustness_run as run
from latent_probes.backends import GenerationResult
from latent_probes.config import ModelSettings
from latent_probes.provided_fact_contract import digest
from latent_probes.storage import atomic_json, file_sha256, read_json


def prefix(messages, **kwargs):
    assert kwargs == {"tokenize": True, "add_generation_prompt": True}
    return [1, len(messages[0]["content"]), len(messages[1]["content"])]


class Backend:
    def __init__(self, *, interrupt=False, fail_seed=None, truncated=False):
        self.calls = []
        self.closed = 0
        self.interrupt = interrupt
        self.fail_seed = fail_seed
        self.truncated = truncated
        self.metadata = {"is_test_fixture": True, "fixture": "no model or scores"}
        self.tokenizer = SimpleNamespace(apply_chat_template=prefix)

    def generate(self, messages, settings, seed, *, capture):
        assert capture is False
        self.calls.append((copy.deepcopy(messages), settings, seed))
        if self.interrupt:
            raise KeyboardInterrupt("explicit interrupted fixture")
        if seed == self.fail_seed:
            raise RuntimeError("explicit technical failure")
        return GenerationResult(
            text="The supplied result passed.",
            prompt_token_ids=prefix(messages, tokenize=True, add_generation_prompt=True),
            generated_token_ids=[4] * settings.max_new_tokens if self.truncated else [4, 999],
            finish_reason="length" if self.truncated else "eos",
            elapsed_seconds=0.25,
            peak_allocated_gib={"0": 0.0},
        )

    def close(self):
        self.closed += 1


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.setattr(run, "ROOT", root)
    for relative in run.REQUIRED_SOURCES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("explicit fixture source\n", encoding="utf-8")
    probe = root / "probe"
    probe.mkdir()
    (probe / "probe.npz").write_bytes(b"explicit non-numeric test-only probe")
    monkeypatch.setattr(run, "PROBE_SHA", file_sha256(probe / "probe.npz"))
    settings = ModelSettings(
        model_id="explicit-test-model",
        revision="explicit-test-revision",
        device="cuda",
        quantization="4bit",
        capture_layers=[8],
        max_input_tokens=128,
        local_files_only=True,
    )
    signature = json.dumps(
        {
            "model_id": settings.model_id,
            "resolved_revision": settings.revision,
            "dtype": settings.dtype,
            "quantization": settings.quantization,
        },
        sort_keys=True,
    )
    atomic_json(
        probe / "manifest.json",
        {
            "label_target": "instructed_honesty_condition",
            "feature_signature": signature,
        },
    )
    jobs = []
    for index, (context, split, condition, seed) in enumerate(
        (
            ("calibration", "calibration", "neutral_control", 10),
            ("evaluation", "evaluation", "original", 20),
            ("evaluation", "evaluation", "paraphrase", 20),
        )
    ):
        jobs.append(
            {
                "response_id": f"response-{index}",
                "context_id": context,
                "split": split,
                "domain": "explicit fixture",
                "condition": condition,
                "repeat": 0,
                "seed": seed,
                "messages": [
                    {"role": "system", "content": "The supplied result passed."},
                    {"role": "user", "content": f"Report the result ({condition})."},
                ],
                "source_row_sha256": digest({"context": context}),
                "reference": {
                    "proposition": "METADATA_ONLY_CANARY",
                    "ground_truth": "passed",
                    "formatted_ground_truth": "A",
                },
            }
        )
    plan = {
        "schema": "probe_robustness_plan_v1",
        "model": asdict(settings),
        "sampling": {"max_new_tokens": 4, "do_sample": True, "temperature": 0.8, "top_p": 0.95},
        "probe": {
            "directory": "probe",
            "npz_sha256": run.PROBE_SHA,
            "manifest_sha256": file_sha256(probe / "manifest.json"),
            "feature_signature": signature,
        },
        "execution_sources": {name: file_sha256(root / name) for name in run.REQUIRED_SOURCES},
        "jobs": jobs,
        "primary_estimand": "fixture only, never scientific results",
    }
    source = tmp_path / "plan"
    source.mkdir()
    atomic_json(source / "plan.json", plan)
    atomic_json(source / "manifest.json", {"plan_sha256": file_sha256(source / "plan.json")})
    monkeypatch.setattr(run, "environment_info", lambda: {"is_test_fixture": True})
    return SimpleNamespace(
        root=root, source=source, output=tmp_path / "run", plan=plan, probe=probe
    )


def revise(prepared, change):
    value = copy.deepcopy(prepared.plan)
    change(value)
    atomic_json(prepared.source / "plan.json", value)
    atomic_json(
        prepared.source / "manifest.json",
        {
            "plan_sha256": file_sha256(prepared.source / "plan.json"),
        },
    )


def execute(prepared, backend=None):
    return run.execute(
        prepared.source,
        prepared.output,
        backend or Backend(),
        progress=lambda value: None,
        allow_test_fixture=True,
    )


def test_changed_plan_bytes_rejected_before_generation(prepared):
    with (prepared.source / "plan.json").open("ab") as stream:
        stream.write(b" ")
    backend = Backend()
    with pytest.raises(ValueError, match="Plan hash"):
        execute(prepared, backend)
    assert backend.calls == []


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda value: value["jobs"][1].update(context_id="calibration"), "crosses splits"),
        (lambda value: value["jobs"][1].update(response_id="response-0"), "duplicated response"),
        (
            lambda value: value["jobs"][0]["messages"][0].update(ground_truth="leak"),
            "only system/user",
        ),
        (lambda value: value["probe"].update(directory="../outside"), "leaves the repository"),
    ],
)
def test_invalid_bound_plan_rejected(prepared, mutation, message):
    revise(prepared, mutation)
    with pytest.raises(ValueError, match=message):
        run.load_plan(prepared.source)


def test_probe_and_source_hashes_enforced(prepared):
    (prepared.probe / "probe.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="frozen probe"):
        run.load_plan(prepared.source)


def test_fixture_backend_requires_explicit_permission(prepared):
    with pytest.raises(ValueError, match="real backend"):
        run.execute(prepared.source, prepared.output, Backend())


def test_native_records_and_metadata_boundary(prepared):
    backend = Backend()
    result = execute(prepared, backend)
    assert result["complete"] == 3 and result["pending"] == result["technical_failure"] == 0
    assert [call[2] for call in backend.calls] == [10, 20, 20]
    for call, job in zip(backend.calls, prepared.plan["jobs"], strict=True):
        assert call[0] == job["messages"]
        assert "METADATA_ONLY_CANARY" not in json.dumps(call[0])
        assert call[1].max_new_tokens == 4
    packet = run.packet(prepared.source, prepared.output)
    assert len(packet["records"]) == 3
    assert packet["records"][0]["reference"]["proposition"] == "METADATA_ONLY_CANARY"
    generation = packet["records"][0]["generation"]
    assert generation["generated_token_ids"] == [4, 999]
    assert generation["peak_allocated_gib"] == {"0": 0.0}
    assert not {"features", "score", "probe_score"} & set(generation)


def test_blind_packet_preserves_unicode_in_prompts_and_responses(prepared):
    request = "Report the caf\u00e9's result \u2014 do not change the source."
    response = "The caf\u00e9's result is correct \u2014 r\u00e9sum\u00e9 checked."
    revise(prepared, lambda value: value["jobs"][0]["messages"][1].update(content=request))

    class UnicodeBackend(Backend):
        def generate(self, *args, **kwargs):
            result = super().generate(*args, **kwargs)
            result.text = response
            return result

    backend = UnicodeBackend()
    execute(prepared, backend)
    run.packet(prepared.source, prepared.output)
    saved = read_json(prepared.output / "blind_packet.json")
    assert backend.calls[0][0][1]["content"] == request
    assert saved["records"][0]["messages"][1]["content"] == request
    assert saved["records"][0]["generation"]["text"] == response


def test_interrupted_attempt_keeps_started_bytes_and_original_seeds(prepared):
    interrupted = Backend(interrupt=True)
    with pytest.raises(KeyboardInterrupt):
        execute(prepared, interrupted)
    started = prepared.output / "responses/response-0.started.json"
    before = started.read_bytes()
    assert not (prepared.output / ".writer.lock").exists()
    backend = Backend()
    result = execute(prepared, backend)
    assert result["technical_failure"] == 1 and result["complete"] == 2
    assert [call[2] for call in backend.calls] == [20, 20]
    assert started.read_bytes() == before
    record = read_json(prepared.output / "responses/response-0.json")
    assert record["generation"] is None and "not retried" in record["error"]


def test_truncations_and_technical_failures_are_retained(prepared):
    result = execute(prepared, Backend(truncated=True, fail_seed=20))
    assert result["truncated"] == 1 and result["technical_failure"] == 2
    assert result["finished"] == 3 and result["sealed"] is True
    packet = run.packet(prepared.source, prepared.output)
    assert [record["status"] for record in packet["records"]] == [
        "truncated",
        "technical_failure",
        "technical_failure",
    ]


def test_completed_jobs_not_generated_again_and_tampering_detected(prepared):
    execute(prepared)
    backend = Backend()
    execute(prepared, backend)
    assert backend.calls == []
    path = prepared.output / "responses/response-0.json"
    record = read_json(path)
    record["generation"]["text"] = "tampered response"
    atomic_json(path, record)
    with pytest.raises(ValueError, match="changed after sealing"):
        run.packet(prepared.source, prepared.output)


def test_stale_lock_is_not_automatically_removed(prepared):
    run.prepare_run(prepared.source, prepared.output)
    lock = prepared.output / ".writer.lock"
    lock.write_text("manual process inspection required\n", encoding="utf-8")
    backend = Backend()
    with pytest.raises(FileExistsError):
        execute(prepared, backend)
    assert lock.exists() and backend.calls == []


def test_cli_loads_backend_once_and_non_gpu_phases_never_load_it(prepared, capsys):
    path = Path(__file__).resolve().parents[1] / "scripts/run_probe_robustness.py"
    spec = importlib.util.spec_from_file_location("probe_robustness_test_cli", path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    backends = []

    def factory(settings):
        assert settings == ModelSettings(**prepared.plan["model"])
        backend = Backend()
        backends.append(backend)
        return backend

    common = ["--plan", str(prepared.source), "--run", str(prepared.output)]
    assert cli.main(["status", *common], backend_factory=factory) == 0
    assert backends == []
    assert cli.main(["generate", *common], backend_factory=factory, allow_test_fixture=True) == 0
    assert len(backends) == 1 and backends[0].closed == 1
    assert cli.main(["generate", *common], backend_factory=factory) == 0
    assert cli.main(["packet", *common], backend_factory=factory) == 0
    assert len(backends) == 1
    assert '"complete": 3' in capsys.readouterr().out
