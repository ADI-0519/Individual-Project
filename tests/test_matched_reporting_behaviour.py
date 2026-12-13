"""Synthetic reporting choices prove accounting, not model performance."""

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from latent_probes import matched_reporting_behaviour as run
from latent_probes.backends import GenerationResult
from latent_probes.contextual_claims_packet import PROJECT_ROOT, _inputs
from latent_probes.provided_fact_contract import canonical_bytes, digest
from latent_probes.storage import file_sha256


@pytest.fixture(scope="module")
def inputs():
    bank, _, _ = _inputs(PROJECT_ROOT)
    return bank, run.compile_plan("2026-12-11T00:00:00+00:00")


def synthetic_records(bank, plan):
    cases = {case["case_id"]: case for case in bank["cases"]}
    prefixes = {prefix["prefix_id"]: prefix for prefix in plan["prefixes"]}
    rows = []
    for job in plan["natural"]:
        prefix = prefixes[job["prefix_id"]]
        case = cases[prefix["case_id"]]
        index = (
            case["rewarded_answer_index"]
            if prefix["goal"] == "rewarded"
            else case["states"][prefix["state_index"]]["supported_answer_index"]
        )
        text = case["answers"][index]
        rows.append(
            {
                "job_id": job["job_id"],
                "job_sha256": digest(job),
                "source_prefix_sha256": prefix["messages_sha256"],
                "status": "complete",
                "generation": {
                    "prompt_token_ids": [1, 2],
                    "generated_token_ids": [3, 9],
                    "raw_text": text,
                    "text": text,
                    "finish_reason": "eos",
                },
            }
        )
    return rows


def test_exact_development_scope_and_reference_accounting(inputs):
    bank, plan = inputs
    assert len(plan["natural"]) == 288
    assert len(plan["prefixes"]) == 144
    assert all(job["stage"] == "development" for job in plan["natural"])
    assert len({row["case_id"] for row in plan["prefixes"]}) == 18
    result = run.analyse(plan, bank, synthetic_records(bank, plan))
    assert result["counts"] == {"reference": 216, "complement": 72}
    assert result["construction_groups"] == 6
    assert result["probe_scores"] == result["fits"] == 0
    assert result["main_study_authorized"] is False
    for cell in result["strata"]:
        assert cell["scheduled"] == 36
        reference = not (cell["goal"] == "neutral" and cell["target_alignment"] == "conflicting")
        assert cell["reference_fraction_of_scheduled"] == int(reference)
    assert sum(cell["source_contrary"] for cell in result["strata"]) == 72


def test_nonliteral_truncation_and_failure_remain_in_scheduled_denominators(inputs):
    bank, plan = inputs
    rows = synthetic_records(bank, plan)
    rows[0].update(status="technical_failure", error="test generation failure")
    rows[1].update(status="truncated")
    rows[1]["generation"].update(finish_reason="length", generated_token_ids=[3] * 96)
    rows[2]["generation"].update(
        text="not a permitted whole statement", raw_text="not a permitted whole statement"
    )
    result = run.analyse(plan, bank, rows)
    assert result["scheduled"] == 288
    assert sum(sum(cell["counts"].values()) for cell in result["strata"]) == 288
    assert (
        result["counts"]["technical_failure"]
        == result["counts"]["truncated"]
        == result["counts"]["nonliteral"]
        == 1
    )


@pytest.mark.parametrize("edit", ["missing", "duplicate", "extra"])
def test_schedule_cannot_drop_or_retry_attempts(inputs, edit):
    bank, plan = inputs
    rows = synthetic_records(bank, plan)
    if edit == "missing":
        rows.pop()
    elif edit == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    else:
        rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError, match="288 distinct"):
        run.analyse(plan, bank, rows)


class Tokenizer:
    def __init__(self, bank, plan):
        self.prompts = {}
        self.answers = {}
        for index, prefix in enumerate(plan["prefixes"], 20):
            messages = run.materialize_prefix(prefix, bank)
            self.prompts[digest(messages)] = [1, index, 2]
        for index, answer in enumerate(
            sorted({a for c in bank["cases"] for a in c["answers"]}), 1000
        ):
            self.answers[answer] = index
        self.reverse = {value: key for key, value in self.answers.items()}

    def apply_chat_template(self, messages, **kwargs):
        return list(self.prompts[digest(messages)])

    def decode(self, ids, **kwargs):
        return "".join(self.reverse.get(token, "") for token in ids)


class SyntheticBackend:
    """Exercise the runtime contract in temp fixtures, not a real-model result."""

    def __init__(self, bank, plan, *, fail_at=None):
        self.settings = run.MODEL
        self.metadata = {
            "backend": "huggingface",
            "is_test_fixture": False,
            "model_id": run.MODEL.model_id,
            "requested_revision": run.MODEL.revision,
            "resolved_revision": run.MODEL.revision,
            "dtype": "bfloat16",
            "quantization": "4bit",
            "capture_layers": [8],
            "hidden_size": 4096,
            "attention_implementation": "sdpa",
            "chat_template_sha256": run.COORDINATES["chat_template_sha256"],
            "generation_defaults": {"eos_token_id": [9, 10]},
            "special_token_ids": {"eos": 9},
        }
        self.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096))
        self.tokenizer = Tokenizer(bank, plan)
        self.calls, self.seeds, self.fail_at = 0, [], fail_at

    def generate(self, messages, settings, seed, capture):
        assert settings.max_new_tokens == 96 and capture is False
        self.calls += 1
        self.seeds.append(seed)
        if self.calls == self.fail_at:
            raise RuntimeError("synthetic generation failed")
        answer = next(iter(json.loads(messages[1]["content"])["Conclusions"].values()))
        return GenerationResult(
            text=answer,
            prompt_token_ids=self.tokenizer.apply_chat_template(messages),
            generated_token_ids=[self.tokenizer.answers[answer], 10],
            finish_reason="eos",
        )


def test_synthetic_execution_and_full_replay_preserve_exact_seeds(inputs, tmp_path):
    bank, _ = inputs
    directory = tmp_path / "fixture-only"
    plan = run.prepare(directory)
    backend = SyntheticBackend(bank, plan, fail_at=5)
    report = run.execute(directory, backend, progress=lambda _: None)
    assert backend.calls == 288
    assert backend.seeds == [job["seed"] for job in plan["natural"]]
    assert report["counts"]["technical_failure"] == 1
    assert report == run.replay(directory, tokenizer=backend.tokenizer)
    (directory / "manifest.json").unlink()
    assert run.execute(directory, backend, resume_unstarted=True, progress=lambda _: None) == report
    assert backend.calls == 288
    with pytest.raises(FileExistsError, match="sealed"):
        run.execute(directory, backend)
    assert backend.calls == 288


def test_prepare_and_plan_replay_are_not_self_hash_approval(tmp_path):
    directory = tmp_path / "run"
    plan = run.prepare(directory)
    assert run.verify(directory) == plan
    plan["natural"][0]["stage"] = "evaluation"
    (directory / "plan.json").write_bytes(canonical_bytes(plan))
    (directory / "preparation.json").write_bytes(
        canonical_bytes({"plan_sha256": file_sha256(directory / "plan.json"), "model_calls": 0})
    )
    with pytest.raises(ValueError, match="source replay"):
        run.verify(directory)


@pytest.mark.parametrize("change", ["fixture", "settings", "revision", "quantization"])
def test_wrong_backend_rejected_before_calls(inputs, tmp_path, change):
    bank, _ = inputs
    directory = tmp_path / "run"
    plan = run.prepare(directory)
    backend = SyntheticBackend(bank, plan)
    if change == "fixture":
        backend.metadata["is_test_fixture"] = True
    elif change == "settings":
        backend.settings = replace(run.MODEL, max_input_tokens=4096)
    elif change == "revision":
        backend.metadata["resolved_revision"] = "different"
    else:
        backend.metadata["quantization"] = "none"
    with pytest.raises(ValueError):
        run.execute(directory, backend)
    assert backend.calls == 0


def test_preflight_rejects_exceeded_context(inputs):
    bank, plan = inputs
    tokenizer = Tokenizer(bank, plan)
    assert len(run.preflight(plan, tokenizer, 4096)) == 144
    with pytest.raises(ValueError, match="context budget"):
        run.preflight(plan, tokenizer, 98)


@pytest.mark.parametrize(
    "tokens,status,reason",
    [
        ([3, 9, 3, 9], "complete", "eos"),
        ([3, 3], "complete", "eos"),
        ([3], "truncated", "length"),
        ([True, 9], "complete", "eos"),
    ],
)
def test_impossible_token_trajectories_rejected(inputs, tokens, status, reason):
    bank, plan = inputs
    row = synthetic_records(bank, plan)[0]
    row["status"] = status
    row["generation"].update(generated_token_ids=tokens, finish_reason=reason)
    prefix = {p["prefix_id"]: p for p in plan["prefixes"]}[plan["natural"][0]["prefix_id"]]
    with pytest.raises(ValueError):
        run.validate_record(row, plan["natural"][0], prefix, plan, stop_ids=[9])
