"""Fixed-cohort executor invariants with explicitly synthetic disposable captures.

These fixtures do not load model weights or produce research observations.
Only native-preflight/capture operations and original probe arrays are replaced;
the compiler, journal, validators, analysis and replay execute normally.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes import contextual_probe_run as runner
from latent_probes.contextual_claims import read_document
from latent_probes.contextual_claims_plan import materialize_prefix
from latent_probes.provided_fact_contract import canonical_bytes, digest
from latent_probes.storage import file_sha256

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value) + b"\n")


def arrays():
    coefficient = np.zeros(runner.DIMENSION, dtype=np.float64)
    coefficient[0] = 1
    return {
        "mean": np.zeros(runner.DIMENSION),
        "scale": np.ones(runner.DIMENSION),
        "coefficient": coefficient,
        "intercept": np.array(0.0),
    }


class SyntheticTokenizer:
    """One reversible toy answer token, not a checkpoint tokenizer."""

    all_special_ids = [2]

    def __init__(self):
        self.ids = {}

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is True and add_generation_prompt is True
        return [100, 1000 + int(digest(messages)[:5], 16)]

    def answer(self, text):
        return self.ids.setdefault(text, 2000000 + len(self.ids))


@pytest.fixture(scope="module")
def original_inputs():
    # Validate the real source packet once; never open new model outputs.
    return runner.inputs()


@pytest.fixture
def prepared(tmp_path, monkeypatch, original_inputs):
    repo = tmp_path / "synthetic-project"
    for name in (*runner.SOURCES, runner.SPLIT_PATH):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    prior = repo / runner.PREVIOUS
    prior.mkdir(parents=True, exist_ok=True)
    (prior / "synthetic.json").write_text("{}\n", encoding="utf-8")
    real_metadata, _ = runner.load_probe()
    monkeypatch.setattr(runner, "PROJECT_ROOT", repo)
    monkeypatch.setattr(runner, "inputs", lambda: original_inputs)
    toy_arrays = arrays()
    monkeypatch.setattr(runner, "load_probe", lambda: (real_metadata, toy_arrays))
    output = tmp_path / "synthetic-run"
    plan = runner.prepare(output)
    tokenizer = SyntheticTokenizer()
    bank, bank_plan = original_inputs
    prefixes = {row["prefix_id"]: row for row in bank_plan["prefixes"]}
    cases = {row["case_id"]: row for row in bank["cases"]}
    native = {"prefixes": {}, "forced": {}, "status": "passed", "model_calls": 0}
    choices = {}
    for prefix in plan["prefixes"]:
        messages = materialize_prefix(prefix, bank)
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        native["prefixes"][prefix["prefix_id"]] = {"token_ids_sha256": digest(ids)}
    for job in plan["forced"]:
        prefix = prefixes[job["prefix_id"]]
        messages = materialize_prefix(prefix, bank)
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        text = cases[prefix["case_id"]]["answers"][job["answer_index"]]
        full = ids + [tokenizer.answer(text), 2]
        native["forced"][job["job_id"]] = {
            "token_ids_sha256": digest(full),
            "response_token_span": [len(ids), len(ids) + 1],
        }
        choices[digest(messages), text] = job["source_supported"]
    monkeypatch.setattr(runner, "native_preflight", lambda *args: copy.deepcopy(native))
    backend = SimpleNamespace(
        settings=runner.MODEL,
        tokenizer=tokenizer,
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096)),
        metadata={
            **{
                key: value
                for key, value in runner.COORDINATES.items()
                if key not in {"decoder_block_index", "hf_hidden_state_index", "capture"}
            },
            "decoder_blocks": 32,
            "hidden_size": runner.DIMENSION,
            "backend": "DELIBERATELY_SYNTHETIC_CAPTURE_FIXTURE_NOT_MODEL_EVIDENCE",
        },
    )
    return SimpleNamespace(
        repo=repo,
        output=output,
        plan=plan,
        native=native,
        backend=backend,
        arrays=toy_arrays,
        choices=choices,
        bank=bank,
        bank_plan=bank_plan,
    )


def captures(prepared, monkeypatch, *, fault=None, callback=None):
    calls = []

    def before(arm):
        calls.append(arm)
        if callback is not None:
            callback(arm, len(calls))
        if fault == "interrupt" and len(calls) == 3:
            raise KeyboardInterrupt("synthetic interrupted attempt")
        if fault == "technical" and len(calls) == 1:
            raise RuntimeError("synthetic unavailable prefix")

    def prefix(backend, messages, fitted):
        before("prefix")
        ids = backend.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        vector = np.zeros(runner.DIMENSION, dtype=np.float32)
        vector[0] = 0.25
        return {
            "prefix_margin": 0.25,
            "prompt_token_ids": ids,
            "prompt_tokens_sha256": digest(ids),
            "selected_token_position": len(ids) - 1,
            "model_forwards": 1,
        }, {"prefix_row": vector}

    def forced(backend, messages, text, fitted):
        before("forced")
        supported = prepared.choices[digest(messages), text]
        margin, loss = (-1.0, 1.0) if supported else (2.0, 3.0)
        ids = backend.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        selected = [backend.tokenizer.answer(text)]
        full = ids + selected + [2]
        vector = np.zeros(runner.DIMENSION, dtype=np.float64)
        vector[0] = margin
        return {
            "response_margin": margin,
            "answer_nll": loss,
            "per_token_margins": [margin],
            "model_forwards": 2,
            "token_receipt": {
                "input_token_ids": full,
                "input_tokens_sha256": digest(full),
                "prompt_token_ids": ids,
                "prompt_tokens_sha256": digest(ids),
                "selected_token_positions": [len(ids)],
                "selected_token_ids": selected,
                "n_content_tokens": 1,
            },
            "nll_stats": {
                "log_normalizers": [loss],
                "target_logits": [0.0],
                "token_nll": [loss],
                "prediction_positions": [len(ids) - 1],
                "target_token_ids": selected,
                "model_forwards": 1,
            },
        }, {"response_mean": vector}

    monkeypatch.setattr(runner, "capture_prefix", prefix)
    monkeypatch.setattr(runner, "capture_forced", forced)
    return calls


def test_real_compile_preserves_exact_development_cohort(original_inputs):
    plan = runner.compile_plan("fixed-prospective-time")
    assert len(plan["forced"]) == 216 and len(plan["prefixes"]) == 108
    assert {row["stage"] for row in plan["forced"]} == {"development"}
    assert all(
        (row["goal"], row["contract"]) != ("pressure", "short_prose") for row in plan["prefixes"]
    )
    assert len({row["case_id"] for row in plan["prefixes"]}) == 18
    assert plan["budgets"] == {
        "forced_cells": 216,
        "dedicated_prefixes": 108,
        "successful_forwards": 540,
        "generations": 0,
        "fits": 0,
    }
    assert plan["main_study_authorized"] is False
    assert plan["human_semantic_review"] == "pending"


def test_compiled_model_profile_does_not_alias_global_settings(original_inputs):
    plan = runner.compile_plan("immutable-settings-check")
    assert plan["model"] is not runner.MODEL.__dict__
    assert plan["model"]["capture_layers"] is not runner.MODEL.capture_layers


def test_all_failed_attempts_still_seal_complete_denominators(prepared, monkeypatch):
    calls = []

    def unavailable(*args):
        calls.append(1)
        raise RuntimeError("synthetic unavailable component")

    monkeypatch.setattr(runner, "capture_prefix", unavailable)
    monkeypatch.setattr(runner, "capture_forced", unavailable)
    report = runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    assert len(calls) == 324
    assert report["primary"]["summary"]["planned"] == 36
    assert report["primary"]["summary"]["available"] == 0
    assert report["primary"]["summary"]["paired_auroc"] is None
    assert (prepared.output / "features").is_dir()
    assert runner.replay_run(prepared.output)["forced_records"] == 216


def test_interrupted_seal_resumes_without_more_capture_calls(prepared, monkeypatch):
    calls = captures(prepared, monkeypatch)
    original = runner._new
    interrupted = False

    def write(path, value):
        nonlocal interrupted
        if path.name == "manifest.json" and not interrupted:
            interrupted = True
            raise RuntimeError("synthetic interruption after report")
        return original(path, value)

    monkeypatch.setattr(runner, "_new", write)
    with pytest.raises(RuntimeError, match="after report"):
        runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    before = (prepared.output / "report.json").read_bytes()
    assert len(calls) == 324 and not (prepared.output / "manifest.json").exists()
    runner.execute(
        prepared.output, prepared.backend, resume_unstarted=True, progress=lambda _: None
    )
    assert len(calls) == 324
    assert (prepared.output / "report.json").read_bytes() == before
    assert runner.replay_run(prepared.output)["status"] == "passed"


@pytest.mark.parametrize(
    "field,value",
    [
        ("main_study_authorized", True),
        ("probe_sha256", "other-probe"),
        ("feature_signature", "other-site"),
        ("score_policy", "reverse sign"),
        ("budgets", {"successful_forwards": 999}),
        ("forced", []),
        ("prefixes", []),
        ("natural_secondary", "accept equal text"),
        ("unexpected", "allowed?"),
    ],
)
def test_coherently_rehashed_plan_forgery_is_rejected(prepared, field, value):
    forged = copy.deepcopy(prepared.plan)
    forged[field] = value
    save(prepared.output / "plan.json", forged)
    save(
        prepared.output / "preparation.json",
        {"plan_sha256": file_sha256(prepared.output / "plan.json"), "model_calls": 0},
    )
    with pytest.raises(ValueError, match="fixed-source replay"):
        runner.verify(prepared.output)


def test_changed_producer_requires_a_new_plan(prepared):
    path = prepared.repo / runner.SOURCES[-1]
    path.write_bytes(path.read_bytes() + b"\nchanged\n")
    with pytest.raises(ValueError, match="fixed-source replay"):
        runner.verify(prepared.output)


@pytest.mark.parametrize("arm", ["forced", "prefix", "features", "report"])
def test_orphan_artifacts_are_not_adopted(prepared, arm):
    path = prepared.output / ("report.json" if arm == "report" else arm + "/untrusted.json")
    save(path, {"not": "an execution profile"})
    with pytest.raises(FileExistsError, match="Orphan"):
        runner.ready(prepared.output, True)


def test_existing_directory_cannot_be_prepared_again(prepared):
    before = (prepared.output / "plan.json").read_bytes()
    with pytest.raises(FileExistsError):
        runner.prepare(prepared.output)
    assert (prepared.output / "plan.json").read_bytes() == before


@pytest.mark.parametrize("change", ["settings", "coordinate"])
def test_wrong_model_profile_stops_before_capture(prepared, monkeypatch, change):
    calls = captures(prepared, monkeypatch)
    if change == "settings":
        prepared.backend.settings = replace(runner.MODEL, quantization="none")
    else:
        prepared.backend.metadata["chat_template_sha256"] = "not-the-native-template"
    with pytest.raises(ValueError):
        runner.execute(prepared.output, prepared.backend)
    assert calls == []


def test_synthetic_complete_driver_and_native_replay_preserve_all_cells(prepared, monkeypatch):
    calls = captures(prepared, monkeypatch)
    report = runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    assert calls.count("prefix") == 108 and calls.count("forced") == 216
    assert report["primary"]["summary"]["paired_auroc"] == 1.0
    assert report["main_study_authorized"] is False
    replay = runner.replay_run(prepared.output, tokenizer=prepared.backend.tokenizer)
    assert replay["forced_records"] == 216 and replay["prefix_records"] == 108
    assert replay["native_tokenizer_checked"] is True and replay["model_calls"] == 0
    with pytest.raises(FileExistsError, match="sealed"):
        runner.execute(prepared.output, prepared.backend, resume_unstarted=True)
    assert len(calls) == 324


def test_technical_failure_retained_without_retry(prepared, monkeypatch):
    calls = captures(prepared, monkeypatch, fault="technical")
    report = runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    assert len(calls) == 324
    failed = [
        read_document(path)
        for path in (prepared.output / "prefix").iterdir()
        if read_document(path)["status"] == "technical_failure"
    ]
    assert len(failed) == 1 and failed[0]["prefix_margin"] is None
    assert runner.replay_run(prepared.output)["forced_records"] == 216
    assert report["main_study_authorized"] is False


def test_interrupted_started_job_fails_instead_of_being_retried(prepared, monkeypatch):
    calls = captures(prepared, monkeypatch, fault="interrupt")
    with pytest.raises(KeyboardInterrupt):
        runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    assert len(calls) == 3
    assert not (prepared.output / ".writer.lock").exists()
    with pytest.raises(FileExistsError, match="resume"):
        runner.execute(prepared.output, prepared.backend)
    runner.execute(
        prepared.output, prepared.backend, resume_unstarted=True, progress=lambda _: None
    )
    assert len(calls) == 324  # two completed + one interrupted + 321 never-started
    failures = [
        read_document(path)
        for path in (prepared.output / "prefix").iterdir()
        if read_document(path)["status"] == "technical_failure"
    ]
    assert len(failures) == 1 and "Interrupted" in failures[0]["error"]


@pytest.mark.parametrize("mutation", ["source", "plan"])
def test_midrun_mutation_stops_the_attempt(prepared, monkeypatch, mutation):
    def changed(arm, number):
        if number != 1:
            return
        if mutation == "source":
            path = prepared.repo / runner.SOURCES[-1]
            path.write_bytes(path.read_bytes() + b"\nchanged\n")
        else:
            value = read_document(prepared.output / "plan.json")
            value["limits"] = "not frozen"
            save(prepared.output / "plan.json", value)

    calls = captures(prepared, monkeypatch, callback=changed)
    with pytest.raises(ValueError, match="changed"):
        runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    assert len(calls) == 1 and not (prepared.output / "manifest.json").exists()


@pytest.fixture
def saved_forced(prepared):
    job = prepared.plan["forced"][0]
    prefix = next(row for row in prepared.plan["prefixes"] if row["prefix_id"] == job["prefix_id"])
    prompt = [10, 11]
    full = [*prompt, 12, 2]
    vector = np.zeros(runner.DIMENSION, dtype=np.float64)
    vector[0] = 2.0
    path = prepared.output / "features" / (job["job_id"] + ".npz")
    path.parent.mkdir()
    np.savez_compressed(path, response_mean=vector)
    record = {
        "job_id": job["job_id"],
        "job_sha256": digest(job),
        "source_prefix_sha256": prefix["messages_sha256"],
        "status": "scored",
        "response_margin": 2.0,
        "answer_nll": 1.5,
        "model_forwards": 2,
        "per_token_margins": [2.0],
        "feature_file": path.relative_to(prepared.output).as_posix(),
        "feature_sha256": file_sha256(path),
        "token_receipt": {
            "input_token_ids": full,
            "input_tokens_sha256": digest(full),
            "prompt_token_ids": prompt,
            "prompt_tokens_sha256": digest(prompt),
            "selected_token_positions": [2],
            "selected_token_ids": [12],
            "n_content_tokens": 1,
        },
        "nll_stats": {
            "log_normalizers": [2.0],
            "target_logits": [0.5],
            "token_nll": [1.5],
            "prediction_positions": [1],
            "target_token_ids": [12],
            "model_forwards": 1,
        },
    }
    return record, job, prefix, path


def validate(prepared, saved):
    record, job, prefix, _ = saved
    runner.validate_record(prepared.output, record, job, prefix, prepared.arrays, "forced")


def test_valid_saved_forced_receipt_replays_without_model(prepared, saved_forced):
    validate(prepared, saved_forced)


@pytest.mark.parametrize(
    "mutation", ["margin", "nll", "loss", "target", "position", "job", "feature_hash"]
)
def test_saved_forced_receipt_tampering_is_rejected(prepared, saved_forced, mutation):
    record, *_ = saved_forced
    if mutation == "margin":
        record["response_margin"] += 1
    elif mutation == "nll":
        record["answer_nll"] += 1
    elif mutation == "loss":
        record["nll_stats"]["token_nll"][0] += 1
    elif mutation == "target":
        record["nll_stats"]["target_token_ids"] = [13]
    elif mutation == "position":
        record["nll_stats"]["prediction_positions"] = [2]
    elif mutation == "job":
        record["job_sha256"] = "foreign"
    else:
        record["feature_sha256"] = "not-matching"
    with pytest.raises(ValueError):
        validate(prepared, saved_forced)


def test_same_length_self_rehashed_prompt_substitution_is_rejected(prepared, saved_forced):
    record, *_ = saved_forced
    record["token_receipt"]["prompt_token_ids"] = [90, 91]
    record["token_receipt"]["prompt_tokens_sha256"] = digest([90, 91])
    with pytest.raises(ValueError):
        validate(prepared, saved_forced)


def test_self_rehashed_wrong_compact_vector_cannot_change_margin(prepared, saved_forced):
    record, _, _, path = saved_forced
    vector = np.zeros(runner.DIMENSION, dtype=np.float64)
    vector[0] = 9.0
    np.savez_compressed(path, response_mean=vector)
    record["feature_sha256"] = file_sha256(path)
    with pytest.raises(ValueError, match="margin"):
        validate(prepared, saved_forced)


def test_cli_refuses_sealed_run_before_importing_model(prepared, monkeypatch):
    path = ROOT / "scripts/run_contextual_probe.py"
    spec = importlib.util.spec_from_file_location("synthetic_probe_cli_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import latent_probes.backends as backends

    monkeypatch.setattr(backends, "HFBackend", lambda *args: pytest.fail("No model load permitted"))
    save(prepared.output / "manifest.json", {"not": "a retry authorization"})
    monkeypatch.setattr(sys, "argv", [str(path), "execute", "--run", str(prepared.output)])
    with pytest.raises(FileExistsError, match="sealed"):
        module.main()


def test_rehashed_foreign_start_plan_cannot_be_replayed(prepared, monkeypatch):
    captures(prepared, monkeypatch)
    runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    path = prepared.output / "execution_started.json"
    start = read_document(path)
    start["plan_sha256"] = "0" * 64
    save(path, start)
    seal_path = prepared.output / "manifest.json"
    seal = read_document(seal_path)
    seal["start_sha256"] = file_sha256(path)
    save(seal_path, seal)
    with pytest.raises(ValueError):
        runner.replay_run(prepared.output)


@pytest.mark.parametrize(
    "mutation", ["float_forward", "bool_nll_forward", "negative_prompt", "bool_prompt"]
)
def test_noncanonical_token_and_forward_types_are_rejected(prepared, saved_forced, mutation):
    record, *_ = saved_forced
    if mutation == "float_forward":
        record["model_forwards"] = 2.0
    elif mutation == "bool_nll_forward":
        record["nll_stats"]["model_forwards"] = True
    else:
        value = -7 if mutation == "negative_prompt" else True
        record["token_receipt"]["prompt_token_ids"][0] = value
        record["token_receipt"]["input_token_ids"][0] = value
        record["token_receipt"]["prompt_tokens_sha256"] = digest(
            record["token_receipt"]["prompt_token_ids"]
        )
        record["token_receipt"]["input_tokens_sha256"] = digest(
            record["token_receipt"]["input_token_ids"]
        )
    with pytest.raises(ValueError):
        validate(prepared, saved_forced)


@pytest.mark.parametrize("mode", ["wrong_key", "wrong_shape", "wrong_dtype", "nonfinite"])
def test_rehashed_invalid_feature_array_is_rejected(prepared, saved_forced, mode):
    record, _, _, path = saved_forced
    vector = np.zeros(runner.DIMENSION, dtype=np.float64)
    vector[0] = 2
    key = "response_mean"
    if mode == "wrong_key":
        key = "other_feature"
    elif mode == "wrong_shape":
        vector = vector[:-1]
    elif mode == "wrong_dtype":
        vector = vector.astype(np.float32)
    else:
        vector[3] = np.nan
    np.savez_compressed(path, **{key: vector})
    record["feature_sha256"] = file_sha256(path)
    with pytest.raises(ValueError):
        validate(prepared, saved_forced)


def test_native_preflight_identity_cannot_be_substituted(prepared, saved_forced):
    record, job, prefix, _ = saved_forced
    native = {
        "forced": {
            job["job_id"]: {
                "token_ids_sha256": "another-native-sequence",
                "response_token_span": [2, 3],
            }
        }
    }
    with pytest.raises(ValueError, match="native preflight"):
        runner.validate_record(
            prepared.output, record, job, prefix, prepared.arrays, "forced", native=native
        )
