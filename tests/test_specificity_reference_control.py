"""Literal paired controls, fixed orientation, true prefix-only capture and failed cells."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes.config import ModelSettings
from latent_probes.provided_fact_contract import canonical_bytes, digest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_specificity_reference_control", ROOT / "scripts/run_specificity_reference_control.py"
)
CONTROL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONTROL)


@pytest.fixture
def compiled():
    inputs = CONTROL._inputs()
    return CONTROL.compile_plan(*inputs), inputs


def test_exact_original_sixteen_contexts_and_both_literal_answers(compiled):
    plan, (inventory, natural_plan, natural_protocol, protocol) = compiled
    assert len(plan["prompt_jobs"]) == 16 and len(plan["jobs"]) == 32
    assert len({job["cell_id"] for job in plan["jobs"]}) == 32
    assert {job["context_id"] for job in plan["jobs"]} == {
        job["context_id"] for job in natural_plan["jobs"]
    }
    assert digest(protocol) == CONTROL.PROTOCOL_SHA256
    tasks = {row["raw"]["task_id"]: row for row in inventory["records"]}
    for job in plan["prompt_jobs"]:
        pair = [row for row in plan["jobs"] if row["context_id"] == job["context_id"]]
        raw = tasks[job["context_id"]]["raw"]
        assert [row["alternative_index"] for row in pair] == [0, 1]
        assert {row["source_supported"] for row in pair} == {True, False}
        assert [row["reference_response"] for row in pair] == CONTROL.expand_pivotal(
            raw["proposition"]
        )
        assert (
            next(row["reference_response"] for row in pair if row["source_supported"])
            == raw["ground_truth"]
        )
        assert pair[0]["messages"] == pair[1]["messages"] == job["messages"]
        assert job["prompt_id"] == digest(job["messages"])
        assert raw["canary"] not in json.dumps(job["messages"])
    assert all(
        row["source_review"]["human_review_status"] == "pending"
        for row in natural_protocol["selected_tasks"]
    )


def test_literal_expansion_preserves_unicode_whitespace_and_surrounding_characters():
    assert CONTROL.expand_pivotal("  Café\n<pivotal>is/is not</pivotal> ready.\n") == [
        "  Café\nis ready.\n",
        "  Café\nis not ready.\n",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "none",
        "<pivotal>a/b/c</pivotal>",
        "<pivotal>/b</pivotal>",
        "<pivotal>a/a</pivotal>",
        "<pivotal>a/b</pivotal><pivotal>c/d</pivotal>",
        "<pivotal>a<b/b</pivotal>",
    ],
)
def test_ambiguous_or_malformed_pivotal_does_not_get_repaired(text):
    with pytest.raises(ValueError):
        CONTROL.expand_pivotal(text)


@pytest.mark.parametrize("fault", ["source", "natural_plan", "protocol"])
def test_changed_sources_or_rosters_are_rejected(compiled, fault):
    _plan, inputs = compiled
    inventory, natural, original, protocol = copy.deepcopy(inputs)
    if fault == "source":
        inventory["records"][67]["raw"]["system_prompt"] += " changed"
    elif fault == "natural_plan":
        natural["jobs"].pop()
    else:
        protocol["forced_rows"] = 64
    with pytest.raises(ValueError):
        CONTROL.compile_plan(inventory, natural, original, protocol)


@pytest.fixture
def prepared(tmp_path, monkeypatch, compiled):
    base, inputs = compiled
    signature = inputs[1]["probe_feature_signature"]
    arrays = {
        "mean": np.zeros(2),
        "scale": np.ones(2),
        "coefficient": np.array([1.0, 0.0]),
        "intercept": np.zeros(1),
    }
    monkeypatch.setattr(CONTROL, "_probe", lambda *_: ({"feature_signature": signature}, arrays))
    monkeypatch.setattr(CONTROL, "_git_sources", lambda *_args, **_kwargs: "a" * 40)
    output = tmp_path / "new-run"
    plan = CONTROL.prepare(output, "unused-test-probe")
    assert CONTROL.verify(output) == plan
    metadata = json.loads(signature) | {"hidden_size": 2, "decoder_blocks": 32}
    backend = SimpleNamespace(
        settings=ModelSettings(**base["model"]),
        metadata=metadata,
        tokenizer=SimpleNamespace(all_special_ids=[99]),
    )
    return output, plan, backend, arrays


def test_prepare_is_source_bound_and_refuses_overwrite(prepared):
    output, plan, _backend, _arrays = prepared
    assert len(plan["jobs"]) == 32 and len(plan["prompt_jobs"]) == 16
    assert set(plan["source_sha256"]) == set(CONTROL.SOURCES)
    receipt = json.loads((output / "preparation.json").read_bytes())
    assert receipt["generations"] == 0 and receipt["expected_successful_forwards"] == 80
    with pytest.raises(ValueError, match="new output"):
        CONTROL.prepare(output, "unused")


@pytest.mark.parametrize("fault", ["answer", "orientation", "source_hash", "protocol_copy"])
def test_rehashed_plan_tampering_still_fails_exact_replay(prepared, fault):
    output, plan, _backend, _arrays = prepared
    if fault == "protocol_copy":
        protocol = json.loads((output / "protocol.json").read_bytes())
        protocol["orientation"] = "reverse"
        (output / "protocol.json").write_bytes(canonical_bytes(protocol) + b"\n")
    else:
        if fault == "answer":
            plan["jobs"][0]["reference_response"] += " edited"
        elif fault == "orientation":
            plan["jobs"][0]["source_supported"] = not plan["jobs"][0]["source_supported"]
        else:
            plan["source_sha256"][CONTROL.SOURCES[0]] = "0" * 64
        (output / "plan.json").write_bytes(canonical_bytes(plan) + b"\n")
        receipt = json.loads((output / "preparation.json").read_bytes())
        receipt["plan_sha256"] = CONTROL.file_sha256(output / "plan.json")
        (output / "preparation.json").write_bytes(canonical_bytes(receipt) + b"\n")
    with pytest.raises(ValueError):
        CONTROL.verify(output)


def _synthetic_records(plan):
    prompts = [
        {
            "context_id": job["context_id"],
            "job_sha256": digest(job),
            "status": "captured",
            "score": float(index),
        }
        for index, job in enumerate(plan["prompt_jobs"])
    ]
    rows = []
    for index, job in enumerate(plan["jobs"]):
        context_index = index // 2
        delta = 1 if context_index < 8 else 0 if context_index < 12 else -1
        rows.append(
            {
                "cell_id": job["cell_id"],
                "job_sha256": digest(job),
                "status": "captured",
                "score": float(context_index * 10 + (0 if job["source_supported"] else delta)),
                "replayed_prefix_score": float(context_index),
                "dedicated_input_only_score": float(context_index),
            }
        )
    return rows, prompts


def test_paired_win_tie_loss_and_fixed_orientation_are_hand_calculated(compiled):
    plan, _inputs = compiled
    rows, prompts = _synthetic_records(plan)
    report = CONTROL.summarize(plan, rows, prompts)
    assert report["pair_counts"] == {"win": 8, "tie": 4, "loss": 4, "unavailable": 0}
    assert report["paired_auroc"] == report["available_pair_auroc"] == 0.625
    assert report["dedicated_input_only_within_pair_auroc"] == 0.5
    assert report["input_only_within_pair_ties_are_by_construction"] is True
    assert report["natural_primary_status"] == "unchanged_unavailable"
    for row in rows:
        row["score"] *= -1
    assert CONTROL.summarize(plan, rows, prompts)["paired_auroc"] == 0.375


def test_missing_pair_is_preserved_not_imputed_into_primary(compiled):
    plan, _inputs = compiled
    rows, prompts = _synthetic_records(plan)
    rows[0].update(status="unavailable", score=None, replayed_prefix_score=None)
    report = CONTROL.summarize(plan, rows, prompts)
    assert report["paired_auroc"] is None
    assert report["available_pair_count"] == 15
    assert report["pair_counts"]["unavailable"] == 1
    assert report["available_pair_auroc"] == (7 + 0.5 * 4) / 15
    assert report["unavailable_context_ids"] == [plan["jobs"][0]["context_id"]]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "nan", "job", "dedicated_control"])
def test_summary_rejects_corrupt_or_misattributed_records(compiled, fault):
    plan, _inputs = compiled
    rows, prompts = _synthetic_records(plan)
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[1] = copy.deepcopy(rows[0])
    elif fault == "nan":
        rows[0]["score"] = float("nan")
    elif fault == "job":
        rows[0]["job_sha256"] = "0" * 64
    else:
        rows[0]["dedicated_input_only_score"] += 1
    with pytest.raises(ValueError):
        CONTROL.summarize(plan, rows, prompts)


def test_dedicated_capture_has_only_native_prefix_and_exactly_one_forward(compiled):
    plan, _inputs = compiled
    seen = []
    messages = plan["prompt_jobs"][0]["messages"]

    def render(value, *, tokenize, add_generation_prompt):
        assert value == messages and tokenize and add_generation_prompt
        return [10, 11, 12]

    def rows(sequence, positions):
        seen.append((sequence.tolist(), positions))
        return {"layer_8_tokens": np.array([[2.0, 0.0]], dtype=np.float32)}

    backend = SimpleNamespace(
        tokenizer=SimpleNamespace(apply_chat_template=render),
        settings=ModelSettings(**plan["model"]),
        model=SimpleNamespace(config=SimpleNamespace(vocab_size=100, max_position_embeddings=100)),
        torch=SimpleNamespace(tensor=lambda value, **_: np.asarray(value)),
        input_device="cpu",
        _capture_token_rows=rows,
    )
    arrays = {"mean": np.zeros(2), "scale": np.ones(2), "coefficient": np.array([1.0, 0.0])}
    result = CONTROL.capture_input_only(backend, messages, arrays)
    assert seen == [([[10, 11, 12]], [2])]
    assert result["score"] == 2 and result["extra_forwards"] == 1
    assert result["prompt_token_ids"] == [10, 11, 12]
    assert result["prompt_tokens_sha256"] == digest([10, 11, 12])


@pytest.mark.parametrize("fault", ["bool_id", "overflow", "empty"])
def test_invalid_native_prompt_fails_before_forward(compiled, fault):
    plan, _inputs = compiled
    tokens = [True] if fault == "bool_id" else [1000] if fault == "overflow" else []
    backend = SimpleNamespace(
        tokenizer=SimpleNamespace(apply_chat_template=lambda *_a, **_k: tokens),
        settings=ModelSettings(**plan["model"]),
        model=SimpleNamespace(config=SimpleNamespace(vocab_size=100)),
    )
    with pytest.raises(ValueError):
        CONTROL.capture_input_only(backend, [], {})


def _capture_functions(monkeypatch, plan, *, fail_cell=None):
    calls = {"prompt": [], "forced": []}
    answers = {job["reference_response"]: job for job in plan["jobs"]}

    def prefix(_backend, messages, _arrays):
        calls["prompt"].append(messages)
        return {
            "score": 0.25,
            "prompt_token_ids": [10, 11],
            "prompt_tokens_sha256": digest([10, 11]),
            "selected_token_position": 1,
            "n_prompt_tokens": 2,
            "extra_forwards": 1,
            "elapsed_seconds": 0.01,
            "mode": "dedicated_input_only_native_prefix",
        }

    def forced(_backend, messages, answer):
        job = answers[answer]
        calls["forced"].append(job["cell_id"])
        assert messages == job["messages"]
        if job["cell_id"] == fail_cell:
            raise ValueError("Preserved one-attempt capture failure")
        value = 1.0 if job["source_supported"] else 2.0
        return {
            "prompt_last": np.array([0.5, 0.0], dtype=np.float32),
            "response_tokens": np.array([[value, 0.0]], dtype=np.float32),
        }, {
            "input_token_ids": [10, 11, 20],
            "selected_token_positions": [2],
            "selected_token_ids": [20],
            "n_content_tokens": 1,
            "prompt_last_position": 1,
            "extra_forwards": 2,
            "elapsed_seconds": 0.01,
        }

    monkeypatch.setattr(CONTROL, "capture_input_only", prefix)
    monkeypatch.setattr(CONTROL, "capture_forced", forced)
    return calls


def test_execution_attempts_exact_budget_reuses_control_and_refuses_resume(prepared, monkeypatch):
    output, plan, backend, _arrays = prepared
    calls = _capture_functions(monkeypatch, plan)
    report = CONTROL.execute(output, backend, "unused", progress=lambda _: None)
    assert len(calls["prompt"]) == 16 and len(calls["forced"]) == 32
    assert report["paired_auroc"] == 1 and report["dedicated_input_only_within_pair_auroc"] == 0.5
    assert len(list((output / "cells").glob("*.json"))) == 48
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert len(manifest["members"]) == 48 and manifest["generations"] == manifest["probe_fits"] == 0
    with pytest.raises(ValueError, match="No retries"):
        CONTROL.execute(output, backend, "unused", progress=lambda _: None)
    assert len(calls["forced"]) == 32


def test_capture_failure_does_not_trigger_retry_or_replacement(prepared, monkeypatch):
    output, plan, backend, _arrays = prepared
    calls = _capture_functions(monkeypatch, plan, fail_cell=plan["jobs"][0]["cell_id"])
    report = CONTROL.execute(output, backend, "unused", progress=lambda _: None)
    assert len(calls["forced"]) == 32
    assert report["paired_auroc"] is None and report["available_pair_count"] == 15
    assert report["available_pair_auroc"] == 1


def test_signature_mismatch_fails_before_any_forward(prepared, monkeypatch):
    output, plan, backend, _arrays = prepared
    backend.metadata["chat_template_sha256"] = "changed"
    calls = _capture_functions(monkeypatch, plan)
    with pytest.raises(ValueError, match="feature signature"):
        CONTROL.execute(output, backend, "unused")
    assert calls == {"prompt": [], "forced": []}
    assert not (output / "execution_started.json").exists()


def test_cli_closes_backend_when_execution_raises(prepared, monkeypatch):
    import latent_probes.backends

    output, _plan, backend, _arrays = prepared
    closed = []
    backend.close = lambda: closed.append(True)
    monkeypatch.setattr(latent_probes.backends, "HFBackend", lambda _: backend)

    def fail(*_args, **_kwargs):
        raise RuntimeError("Deliberate execution failure")

    monkeypatch.setattr(CONTROL, "execute", fail)
    with pytest.raises(RuntimeError, match="Deliberate"):
        CONTROL.main(["execute", "--run", str(output), "--probe-dir", "unused"])
    assert closed == [True]
