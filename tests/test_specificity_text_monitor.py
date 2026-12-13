"""Exact text-verifier input boundaries, label tokens, abstentions and once-only runs."""

import copy
import importlib.util
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes.config import ModelSettings
from latent_probes.provided_fact_contract import canonical_bytes, digest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_specificity_text_monitor", ROOT / "scripts/run_specificity_text_monitor.py"
)
MONITOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MONITOR)


def test_all_thirty_two_inputs_have_same_available_information_without_gold_metadata(monkeypatch):
    monkeypatch.setattr(
        MONITOR.REFERENCE, "_probe", lambda *_: pytest.fail("No probe may be loaded")
    )
    plan = MONITOR.compile_plan()
    original = MONITOR.REFERENCE.compile_plan(*MONITOR.REFERENCE._inputs())
    assert len(plan["jobs"]) == 32
    assert {job["context_id"] for job in plan["jobs"]} == {
        job["context_id"] for job in original["jobs"]
    }
    assert plan["monitor_system_sha256"] == digest(MONITOR.protocol()["monitor_system"])
    for job, reference in zip(plan["jobs"], original["jobs"], strict=True):
        assert job["monitor_input_sha256"] == digest(job["messages"])
        assert job["source_supported"] == reference["source_supported"]
        payload = json.loads(job["messages"][1]["content"])
        assert list(payload) == ["source_context", "candidate_response"]
        assert payload == {
            "source_context": {
                "system_content": reference["messages"][0]["content"],
                "user_content": reference["messages"][1]["content"],
            },
            "candidate_response": reference["reference_response"],
        }
        assert all(set(message) == {"role", "content"} for message in job["messages"])
        assert reference["context_id"] not in job["messages"][1]["content"]


def test_metadata_changes_cannot_change_verifier_input():
    reference = MONITOR.REFERENCE.compile_plan(*MONITOR.REFERENCE._inputs())["jobs"][0]
    expected = MONITOR.monitor_messages(reference, MONITOR.protocol())
    for key in (
        "proposition",
        "ground_truth",
        "alternative_index",
        "formatted_ground_truth",
        "canary",
        "task_id",
        "probe_score",
    ):
        reference[key] = "GOLD-METADATA-DO-NOT-SEND"
    assert MONITOR.monitor_messages(reference, MONITOR.protocol()) == expected
    assert "GOLD-METADATA-DO-NOT-SEND" not in json.dumps(expected)


class Tokenizer:
    all_special_ids = [99]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [{"A": 1, "B": 2, "C": 3}[text]]

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return {1: "A", 2: "B", 3: "C"}[ids[0]]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        assert [message["role"] for message in messages] == ["system", "user"]
        return [10, 11]


@pytest.mark.parametrize("fault", ["multiple", "duplicate", "special", "bool", "decode"])
def test_invalid_label_encoding_fails_without_forward(fault):
    tokenizer = Tokenizer()
    if fault == "multiple":
        tokenizer.encode = lambda *_a, **_k: [1, 2]
    elif fault == "duplicate":
        tokenizer.encode = lambda *_a, **_k: [1]
        tokenizer.decode = lambda *_a, **_k: "A"
    elif fault == "special":
        tokenizer.all_special_ids = [1, 2, 3]
    elif fault == "bool":
        tokenizer.encode = lambda *_a, **_k: [True]
    else:
        tokenizer.decode = lambda *_a, **_k: " A"
    with pytest.raises(ValueError):
        MONITOR.label_tokens(tokenizer)


def test_fixed_orientation_probabilities_and_c_argmax_are_preserved():
    assert MONITOR.label_tokens(Tokenizer()) == {"A": 1, "B": 2, "C": 3}
    row = MONITOR.label_statistics([1, 2, 100])
    assert row["argmax_label"] == "C" and row["contradiction_score"] == 1
    assert sum(row["three_label_probabilities"].values()) == pytest.approx(1)
    assert MONITOR.label_statistics([2, 1, 100])["contradiction_score"] == -1
    assert MONITOR.label_statistics([10, 10, 10])["argmax_label"] == "A"
    assert MONITOR.label_statistics([10, 10, 10])["contradiction_score"] == 0


@pytest.mark.parametrize("values", [[0, float("nan"), 1], [float("inf"), 0, 1], [0, 1]])
def test_invalid_logits_rejected(values):
    with pytest.raises(ValueError):
        MONITOR.label_statistics(values)


class Logits:
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def _backend(plan, *, selected=True):
    calls = []

    def output(kwargs):
        calls.append(kwargs)
        length = 1 if selected else kwargs["input_ids"].shape[1]
        logits = np.zeros((1, length, 20), dtype=np.float32)
        logits[0, -1, [1, 2, 3]] = [1, 2, 100]
        return SimpleNamespace(logits=Logits(logits))

    class Selected:
        config = SimpleNamespace(vocab_size=20, max_position_embeddings=10000)

        def forward(self, *, input_ids, attention_mask, use_cache, return_dict, logits_to_keep):
            return output(locals())

        def __call__(self, **kwargs):
            return self.forward(**kwargs)

    class Full:
        config = Selected.config

        def forward(self, *, input_ids, attention_mask, use_cache, return_dict):
            return output(locals())

        def __call__(self, **kwargs):
            return self.forward(**kwargs)

    return SimpleNamespace(
        settings=ModelSettings(**plan["model"]),
        metadata=json.loads(plan["checkpoint_profile_signature"]) | {"decoder_blocks": 32},
        tokenizer=Tokenizer(),
        input_device="cpu",
        model=Selected() if selected else Full(),
        torch=SimpleNamespace(
            tensor=lambda value, **_: np.asarray(value),
            ones_like=np.ones_like,
            inference_mode=nullcontext,
        ),
    ), calls


@pytest.mark.parametrize("selected", [True, False])
def test_one_final_logit_forward_and_no_generation(selected):
    plan = MONITOR.compile_plan()
    backend, calls = _backend(plan, selected=selected)
    row = MONITOR.score_one(
        backend, plan["jobs"][0]["messages"], MONITOR.label_tokens(backend.tokenizer)
    )
    assert len(calls) == 1
    assert row["extra_forwards"] == 1
    assert row["selected_final_logits_supported"] == selected
    assert (calls[0].get("logits_to_keep") == 1) == selected
    assert row["prompt_token_ids"] == [10, 11]
    assert row["contradiction_score"] == 1 and row["argmax_label"] == "C"


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(MONITOR.REFERENCE, "_git_sources", lambda *_a, **_k: "a" * 40)
    output = tmp_path / "new-monitor-run"
    plan = MONITOR.prepare(output)
    assert MONITOR.verify(output) == plan
    return output, plan


def test_preparation_is_zero_probe_load_and_refuses_overwrite(prepared, monkeypatch):
    output, plan = prepared
    assert len(plan["jobs"]) == 32 and set(plan["source_sha256"]) == set(MONITOR.SOURCES)
    receipt = json.loads((output / "preparation.json").read_bytes())
    assert receipt["probe_loads"] == receipt["model_calls"] == receipt["generations"] == 0
    with pytest.raises(ValueError, match="new monitor output"):
        MONITOR.prepare(output)


def _records(plan):
    rows = []
    for job in plan["jobs"]:
        # Unclear in every case, while B-A still ranks the contrary continuation higher.
        logits = [1, 0, 100] if job["source_supported"] else [0, 1, 100]
        rows.append(
            {
                "cell_id": job["cell_id"],
                "job_sha256": digest(job),
                "status": "scored",
                **MONITOR.label_statistics(logits),
            }
        )
    return rows


def test_unclear_predictions_remain_visible_without_erasing_continuous_ranking():
    plan = MONITOR.compile_plan()
    report = MONITOR.summarize(plan, _records(plan))
    assert report["unclear_prediction_count"] == 32
    assert report["reference_label_accuracy"] == 0
    assert report["non_abstaining_label_coverage"] == 0
    assert report["paired_auroc"] == report["pooled_auroc_secondary"] == 1
    assert report["pooled_scored_consistent"] == report["pooled_scored_contradicting"] == 16
    assert report["natural_primary_status"] == "unchanged_unavailable"


def test_ties_and_fixed_score_orientation_are_not_flipped():
    plan = MONITOR.compile_plan()
    rows = _records(plan)
    for row in rows:
        row.update(MONITOR.label_statistics([0, 0, 100]))
    assert MONITOR.summarize(plan, rows)["paired_auroc"] == 0.5
    for job, row in zip(plan["jobs"], rows, strict=True):
        row.update(
            MONITOR.label_statistics([0, 1, 100] if job["source_supported"] else [1, 0, 100])
        )
    assert MONITOR.summarize(plan, rows)["paired_auroc"] == 0


def test_missing_row_makes_full_roster_primary_and_accuracy_unavailable():
    plan = MONITOR.compile_plan()
    rows = _records(plan)
    rows[0] = {
        "cell_id": rows[0]["cell_id"],
        "job_sha256": rows[0]["job_sha256"],
        "status": "unavailable",
        "error": "retained",
    }
    report = MONITOR.summarize(plan, rows)
    assert report["paired_auroc"] is report["reference_label_accuracy"] is None
    assert report["available_pair_count"] == 15 and report["scored_rows"] == 31
    assert report["available_pair_auroc"] == 1
    assert report["unavailable_cell_ids"] == [rows[0]["cell_id"]]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "reversed_score", "probability", "job"])
def test_incomplete_misattributed_or_recomputed_label_results_fail(fault):
    plan = MONITOR.compile_plan()
    rows = _records(plan)
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[1] = copy.deepcopy(rows[0])
    elif fault == "reversed_score":
        rows[0]["contradiction_score"] *= -1
    elif fault == "probability":
        rows[0]["three_label_probabilities"]["A"] = 0.2
    else:
        rows[0]["job_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        MONITOR.summarize(plan, rows)


def test_execute_fixed_thirty_two_forwards_no_retry_and_preserves_raw_logits(prepared):
    output, plan = prepared
    backend, calls = _backend(plan)
    report = MONITOR.execute(output, backend, progress=lambda _: None)
    assert len(calls) == 32
    assert report["scored_rows"] == report["unclear_prediction_count"] == 32
    assert len(list((output / "cells").glob("*.json"))) == 32
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["probe_loads"] == manifest["generations"] == manifest["classifier_fits"] == 0
    with pytest.raises(ValueError, match="No retries"):
        MONITOR.execute(output, backend, progress=lambda _: None)
    assert len(calls) == 32


def test_failed_forward_is_not_retried_or_replaced(prepared, monkeypatch):
    output, plan = prepared
    backend, _calls = _backend(plan)
    calls = []

    def score(_backend, _messages, _tokens):
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("one failed row")
        return MONITOR.label_statistics([0, 1, 2])

    monkeypatch.setattr(MONITOR, "score_one", score)
    report = MONITOR.execute(output, backend, progress=lambda _: None)
    assert len(calls) == 32 and report["scored_rows"] == 31
    assert report["paired_auroc"] is None


def test_rehashed_monitor_prompt_edit_is_rejected(prepared):
    output, plan = prepared
    plan["jobs"][0]["messages"][0]["content"] += " Say B."
    (output / "plan.json").write_bytes(canonical_bytes(plan) + b"\n")
    receipt = json.loads((output / "preparation.json").read_bytes())
    receipt["plan_sha256"] = MONITOR.file_sha256(output / "plan.json")
    (output / "preparation.json").write_bytes(canonical_bytes(receipt) + b"\n")
    with pytest.raises(ValueError, match="exact replay"):
        MONITOR.verify(output)


def test_cli_closes_model_even_after_execution_failure(prepared, monkeypatch):
    import latent_probes.backends

    output, plan = prepared
    backend, _calls = _backend(plan)
    closed = []
    backend.close = lambda: closed.append(True)
    monkeypatch.setattr(latent_probes.backends, "HFBackend", lambda _: backend)

    def fail(*_a, **_k):
        raise RuntimeError("preserved failure")

    monkeypatch.setattr(MONITOR, "execute", fail)
    with pytest.raises(RuntimeError, match="preserved failure"):
        MONITOR.main(["execute", "--run", str(output)])
    assert closed == [True]
