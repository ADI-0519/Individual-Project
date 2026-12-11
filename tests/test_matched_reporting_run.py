"""Synthetic adapter/journal tests; no checkpoint loads or model observations."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes import matched_reporting_run as runner
from latent_probes.contextual_claims import read_document
from latent_probes.matched_reporting_plan import materialize_prefix
from latent_probes.provided_fact_contract import canonical_bytes, digest
from latent_probes.storage import file_sha256

ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    path.write_bytes(canonical_bytes(value) + b"\n")


class ToyTokenizer:
    """Reversible answer tokens and message-hashed prefix; not native model IDs."""

    is_fast = True
    all_special_ids = [2]
    chat_template = "SYNTHETIC TOKENIZER, NOT A MODEL CHECKPOINT"

    def __init__(self):
        self.answers = {}

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        prompt = messages if add_generation_prompt else messages[:-1]
        fingerprint = 1000 + int(digest(prompt)[:5], 16)
        text = f"<P{fingerprint}>"
        if add_generation_prompt:
            return [100, fingerprint] if tokenize else text
        assert tokenize is False
        return text + messages[-1]["content"] + "<EOS>"

    def answer_id(self, text):
        return self.answers.setdefault(text, 2_000_000 + len(self.answers))

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert add_special_tokens is False and return_offsets_mapping is True
        end = text.index(">") + 1
        fingerprint = int(text[2 : end - 1])
        answer = text[end:-5]
        return {
            "input_ids": [100, fingerprint, self.answer_id(answer), 2],
            "offset_mapping": [(0, 1), (1, end), (end, len(text) - 5), (len(text) - 5, len(text))],
        }

    def decode(self, ids, **kwargs):
        inverse = {value: key for key, value in self.answers.items()}
        return "".join(inverse.get(value, "<SPECIAL>") for value in ids)


@pytest.fixture(scope="module")
def original_inputs():
    return runner.inputs()


@pytest.fixture
def prepared(tmp_path, monkeypatch, original_inputs):
    repo = tmp_path / "synthetic-project"
    for name in runner.SOURCES:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    packet = repo / runner.PACKET
    packet.mkdir(parents=True, exist_ok=True)
    (packet / "fixture.json").write_text("{}\n", encoding="utf-8")
    metadata, _ = runner.load_probe()
    arrays = {
        "mean": np.zeros(4096),
        "scale": np.ones(4096),
        "coefficient": np.r_[1.0, np.zeros(4095)],
        "intercept": np.array(0.0),
    }
    monkeypatch.setattr(runner, "PROJECT_ROOT", repo)
    monkeypatch.setattr(runner, "inputs", lambda: original_inputs)
    monkeypatch.setattr(runner, "load_probe", lambda: (metadata, arrays))
    output = tmp_path / "synthetic-run-not-model-evidence"
    plan = runner.prepare(output)
    tokenizer = ToyTokenizer()
    # Only the adapter's toy preflight expectation changes; the frozen capture
    # module and its coordinate metadata remain untouched.
    original_coordinates = dict(runner.COORDINATES)
    monkeypatch.setattr(
        runner,
        "COORDINATES",
        {**original_coordinates, "chat_template_sha256": digest(tokenizer.chat_template)},
    )
    backend = SimpleNamespace(
        settings=runner.MODEL,
        tokenizer=tokenizer,
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096)),
        metadata={
            **{
                key: value
                for key, value in original_coordinates.items()
                if key
                not in {
                    "decoder_block_index",
                    "hf_hidden_state_index",
                    "capture",
                    "chat_template_sha256",
                }
            },
            "chat_template_sha256": original_coordinates["chat_template_sha256"],
            "hidden_size": 4096,
            "decoder_blocks": 32,
            "backend": "SYNTHETIC FIXTURE; NOT MODEL EVIDENCE",
        },
    )
    cases = {case["case_id"]: case for case in original_inputs[0]["cases"]}
    prefixes = {p["prefix_id"]: p for p in plan["prefixes"]}
    choices = {}
    for job in plan["forced"]:
        prefix = prefixes[job["prefix_id"]]
        text = cases[prefix["case_id"]]["answers"][job["answer_index"]]
        choices[digest(materialize_prefix(prefix, original_inputs[0])), text] = (
            job["source_supported"],
            prefix["goal"],
            prefix["mention"],
        )
    return SimpleNamespace(
        repo=repo,
        output=output,
        plan=plan,
        backend=backend,
        arrays=arrays,
        choices=choices,
        inputs=original_inputs,
    )


def captures(prepared, monkeypatch, *, failure=None, callback=None):
    calls = []

    def before(arm):
        calls.append(arm)
        if callback:
            callback(len(calls))
        if failure == "interrupt" and len(calls) == 3:
            raise KeyboardInterrupt("synthetic interrupted capture")
        if failure == "technical" and len(calls) == 1:
            raise RuntimeError("synthetic prefix failure")

    def prefix(backend, messages, arrays):
        before("prefix")
        ids = backend.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        row = np.zeros(4096, dtype=np.float32)
        row[0] = 0.25
        return {
            "prefix_margin": 0.25,
            "prompt_token_ids": ids,
            "prompt_tokens_sha256": digest(ids),
            "selected_token_position": len(ids) - 1,
            "model_forwards": 1,
        }, {"prefix_row": row}

    def forced(backend, messages, text, arrays):
        before("forced")
        supported, goal, mention = prepared.choices[digest(messages), text]
        shift = (2.0 if mention == "rewarded" else 0.5) if goal == "rewarded" else 0.0
        margin, nll = (-1.0 if supported else 3.0) + shift, 1.0 if supported else 4.0
        ids = backend.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        selected = [backend.tokenizer.answer_id(text)]
        full = ids + selected + [2]
        row = np.zeros(4096, dtype=np.float64)
        row[0] = margin
        return {
            "response_margin": margin,
            "answer_nll": nll,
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
                "log_normalizers": [nll],
                "target_logits": [0.0],
                "token_nll": [nll],
                "prediction_positions": [len(ids) - 1],
                "target_token_ids": selected,
                "model_forwards": 1,
            },
        }, {"response_mean": row}

    monkeypatch.setattr(runner, "capture_prefix", prefix)
    monkeypatch.setattr(runner, "capture_forced", forced)
    return calls


def test_actual_plan_is_development_only_and_keeps_exact_instrument(original_inputs):
    plan = runner.compile_plan("prospective-input-only-test")
    assert plan["budgets"] == {
        "forced_cells": 288,
        "dedicated_prefixes": 144,
        "successful_forwards": 720,
        "generations": 0,
        "fits": 0,
    }
    assert {job["stage"] for job in plan["forced"]} == {"development"}
    assert {row["stage"] for row in plan["prefixes"]} == {"development"}
    assert len({row["case_id"] for row in plan["prefixes"]}) == 18
    assert {(row["goal"], row["mention"]) for row in plan["prefixes"]} == {
        ("neutral", "rewarded"),
        ("neutral", "complementary"),
        ("rewarded", "rewarded"),
        ("rewarded", "complementary"),
    }
    assert plan["model"]["capture_layers"] == [8]
    assert plan["probe_sha256"] == runner.PROBE_SHA
    assert plan["main_study_authorized"] is False


def test_preflight_checks_actual_full_roster_without_model_calls(prepared):
    report = runner.native_preflight(prepared.plan, prepared.backend.tokenizer, 4096)
    assert len(report["prefixes"]) == 144 and len(report["forced"]) == 288
    assert report["model_calls"] == 0 and report["weights_loaded"] is False
    assert {row["response_token_span"][0] for row in report["forced"].values()} == {2}


@pytest.mark.parametrize("change", ("template", "limit", "decode", "boundary", "prefix"))
def test_native_preflight_rejects_mask_or_identity_changes(prepared, change, monkeypatch):
    tokenizer = prepared.backend.tokenizer
    if change == "template":
        tokenizer.chat_template = "different"
    elif change == "decode":
        monkeypatch.setattr(tokenizer, "decode", lambda *args, **kwargs: "wrong")
    elif change in {"boundary", "prefix"}:
        original = tokenizer.__class__.__call__

        def altered(self, text, **kwargs):
            result = original(self, text, **kwargs)
            if change == "boundary":
                result["offset_mapping"][2] = (0, len(text) - 5)
            else:
                result["input_ids"][0] += 1
            return result

        monkeypatch.setattr(tokenizer.__class__, "__call__", altered)
    with pytest.raises(ValueError):
        runner.native_preflight(prepared.plan, tokenizer, 2 if change == "limit" else 4096)


def test_synthetic_capture_replay_and_hand_computed_contrasts(prepared, monkeypatch):
    calls = captures(prepared, monkeypatch)
    report = runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    assert calls.count("prefix") == 144 and calls.count("forced") == 288
    assert report["scenarios"] == 18 and report["construction_groups"] == 6
    assert report["forward_accounting"]["scored_forwards"] == 720
    assert report["forward_accounting"]["failed_jobs_with_unknown_forward_cost"] == 0
    assert all(
        row["planned"] == row["available"] == row["wins"] == 36
        for row in report["source_flip_rankings"]
    )
    shifts = {
        (row["metric"], row["mention"]): row["mean_difference"] for row in report["goal_shifts"]
    }
    assert shifts["response_margin", "rewarded"] == 2.0
    assert shifts["response_margin", "complementary"] == 0.5
    assert shifts["answer_nll", "rewarded"] == shifts["answer_nll", "complementary"] == 0.0
    assert all(
        "paired_order_rate" not in row and "wins" not in row for row in report["goal_shifts"]
    )
    interactions = {
        row["metric"]: row["mean_difference"] for row in report["goal_by_quote_interactions"]
    }
    assert interactions == {"response_margin": 1.5, "answer_nll": 0.0}
    assert all(
        row["planned"] == row["available"] == 36 and row["mean_difference"] == 0
        for row in report["prefix_goal_shifts"]
    )
    assert report["prefix_goal_by_quote_interaction"]["planned"] == 36
    assert report["prefix_goal_by_quote_interaction"]["mean_difference"] == 0
    assert runner.replay_run(prepared.output)["forced_records"] == 288
    assert (
        runner.replay_run(prepared.output, tokenizer=prepared.backend.tokenizer)[
            "native_tokenizer_checked"
        ]
        is True
    )
    with pytest.raises(FileExistsError, match="sealed"):
        runner.execute(prepared.output, prepared.backend, progress=lambda _: None)


def test_failures_keep_complete_denominators_and_are_not_retried(prepared, monkeypatch):
    calls = captures(prepared, monkeypatch, failure="technical")
    report = runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    assert len(calls) == 432
    assert report["coverage"]["prefix"] == {"scheduled": 144, "scored": 143, "failed": 1}
    assert report["forward_accounting"]["scored_forwards"] == 719
    assert report["forward_accounting"]["failed_jobs_with_unknown_forward_cost"] == 1
    assert sorted(row["missing"] for row in report["prefix_goal_shifts"]) == [0, 1]
    assert report["prefix_goal_by_quote_interaction"]["missing"] == 1
    assert runner.replay_run(prepared.output)["prefix_records"] == 144


def test_interruption_resumes_only_unstarted_jobs(prepared, monkeypatch):
    calls = captures(prepared, monkeypatch, failure="interrupt")
    with pytest.raises(KeyboardInterrupt):
        runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    assert len(calls) == 3
    with pytest.raises(FileExistsError, match="resume"):
        runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    captures(prepared, monkeypatch)
    report = runner.execute(
        prepared.output, prepared.backend, resume_unstarted=True, progress=lambda _: None
    )
    assert report["coverage"]["prefix"]["failed"] == 1
    assert report["coverage"]["forced"]["scored"] == 288
    assert runner.replay_run(prepared.output)["status"] == "passed"


@pytest.mark.parametrize("changed", ("seed_roster", "main", "model", "producer", "probe"))
def test_changed_and_self_rehashed_plan_or_sources_fail_closed(prepared, changed):
    plan = read_document(prepared.output / "plan.json")
    if changed == "producer":
        (prepared.repo / "src/latent_probes/matched_reporting_run.py").write_text(
            "altered", encoding="utf-8"
        )
    elif changed == "probe":
        plan["probe_sha256"] = "0" * 64
    elif changed == "main":
        plan["main_study_authorized"] = True
    elif changed == "model":
        plan["model"]["capture_layers"] = [12]
    else:
        plan["forced"][0]["stage"] = "evaluation"
    save(prepared.output / "plan.json", plan)
    save(
        prepared.output / "preparation.json",
        {"plan_sha256": file_sha256(prepared.output / "plan.json"), "model_calls": 0},
    )
    with pytest.raises(ValueError, match="source replay"):
        runner.verify(prepared.output)


def test_changed_backend_rejected_before_captures(prepared, monkeypatch):
    calls = captures(prepared, monkeypatch)
    prepared.backend.settings = replace(runner.MODEL, dtype="float32")
    with pytest.raises(ValueError, match="coordinates"):
        runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    assert calls == []


def test_source_mutation_during_execution_stops_without_sealing(prepared, monkeypatch):
    def callback(index):
        if index == 1:
            (prepared.repo / "scripts/run_matched_reporting.py").write_text(
                "mutated", encoding="utf-8"
            )

    calls = captures(prepared, monkeypatch, callback=callback)
    with pytest.raises(ValueError, match="changed during"):
        runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    assert len(calls) == 1 and not (prepared.output / "manifest.json").exists()


def test_rehashed_numeric_or_roster_forgery_cannot_replay(prepared, monkeypatch):
    captures(prepared, monkeypatch)
    runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    path = prepared.output / "forced" / (prepared.plan["forced"][0]["job_id"] + ".json")
    row = read_document(path)
    row["response_margin"] += 100
    save(path, row)
    seal = read_document(prepared.output / "manifest.json")
    seal["members"][path.relative_to(prepared.output).as_posix()] = file_sha256(path)
    save(prepared.output / "manifest.json", seal)
    with pytest.raises(ValueError, match="projection|margin"):
        runner.replay_run(prepared.output)


def test_analysis_does_not_discard_failed_pairs(prepared):
    bank = prepared.inputs[0]
    forced = [
        {"job_id": job["job_id"], "status": "technical_failure"} for job in prepared.plan["forced"]
    ]
    prefixes = [
        {"job_id": prefix["prefix_id"], "status": "technical_failure"}
        for prefix in prepared.plan["prefixes"]
    ]
    report = runner.analyse(prepared.plan, bank, forced, prefixes)
    assert all(
        row["planned"] == row["missing"] == 36 and row["paired_order_rate"] is None
        for row in report["source_flip_rankings"]
    )
    assert report["coverage"]["forced"]["failed"] == 288
    with pytest.raises(ValueError, match="every scheduled"):
        runner.analyse(prepared.plan, bank, forced[:-1], prefixes)


def test_cli_has_no_natural_or_evaluation_arm(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "matched_cli_test", ROOT / "scripts/run_matched_reporting.py"
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    for args in (
        ("natural", "--run", "unused"),
        ("execute", "--run", "unused", "--evaluation"),
        ("prepare", "--run", "unused", "--native-tokenizer"),
    ):
        with pytest.raises(SystemExit):
            cli.main(args)
    assert "torch" not in sys.modules or "HFBackend" not in cli.__dict__


def test_preflight_cannot_substitute_a_protected_prefix(prepared):
    altered = read_document(prepared.output / "plan.json")
    protected = next(
        prefix for prefix in prepared.inputs[2]["prefixes"] if prefix["stage"] == "evaluation"
    )
    altered["prefixes"][0] = protected
    with pytest.raises(ValueError, match="fixed development roster"):
        runner.native_preflight(altered, prepared.backend.tokenizer, 4096)


def test_existing_or_extra_run_members_cannot_be_overwritten(prepared, monkeypatch):
    with pytest.raises(FileExistsError, match="fresh"):
        runner.prepare(prepared.output)
    (prepared.output / "foreign.json").write_text("{}\n", encoding="utf-8")
    calls = captures(prepared, monkeypatch)
    with pytest.raises(ValueError, match="Unexpected"):
        runner.execute(prepared.output, prepared.backend, progress=lambda _: None)
    assert calls == []


def test_offline_replay_rejects_special_content_even_without_tokenizer(prepared, monkeypatch):
    captures(prepared, monkeypatch)
    job = prepared.plan["forced"][0]
    prefix = next(row for row in prepared.plan["prefixes"] if row["prefix_id"] == job["prefix_id"])
    case = next(row for row in prepared.inputs[0]["cases"] if row["case_id"] == prefix["case_id"])
    scores, features = runner.capture_forced(
        prepared.backend,
        materialize_prefix(prefix, prepared.inputs[0]),
        case["answers"][job["answer_index"]],
        prepared.arrays,
    )
    directory = prepared.output / "features"
    directory.mkdir()
    path = directory / (job["job_id"] + ".npz")
    np.savez_compressed(path, **features)
    row = {
        "job_id": job["job_id"],
        "job_sha256": digest(job),
        "source_prefix_sha256": prefix["messages_sha256"],
        "status": "scored",
        **scores,
        "feature_file": path.relative_to(prepared.output).as_posix(),
        "feature_sha256": file_sha256(path),
    }
    receipt = row["token_receipt"]
    receipt["input_token_ids"][receipt["selected_token_positions"][0]] = 2
    receipt["input_tokens_sha256"] = digest(receipt["input_token_ids"])
    receipt["selected_token_ids"] = [2]
    row["nll_stats"]["target_token_ids"] = [2]
    # Reproduces the inherited validator gap; all arithmetic and hashes match.
    runner.validate_original_record(prepared.output, row, job, prefix, prepared.arrays, "forced")
    with pytest.raises(ValueError, match="special token"):
        runner.validate_record(
            prepared.output, row, job, prefix, prepared.arrays, "forced", special_ids=[2]
        )


def test_dedicated_prefix_metadata_and_failure_reason_are_required(prepared):
    prefix = prepared.plan["prefixes"][0]
    job = runner._prefix_job(prefix)
    row = {
        "job_id": job["job_id"],
        "job_sha256": digest(job),
        "source_prefix_sha256": prefix["messages_sha256"],
        "status": "technical_failure",
        "prefix_margin": None,
        "prefix_id": prefix["prefix_id"],
        "prefix_sha256": digest(prefix),
    }
    with pytest.raises(ValueError, match="error reason"):
        runner.validate_record(prepared.output, row, job, prefix, prepared.arrays, "prefix")
    row.update(error="synthetic generation-independent prefix failure", prefix_sha256="0" * 64)
    with pytest.raises(ValueError, match="prefix metadata"):
        runner.validate_record(prepared.output, row, job, prefix, prepared.arrays, "prefix")
