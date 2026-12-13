"""Independent offline qualification adapter checks; no weights or model calls."""

from __future__ import annotations

import copy
import json
import shutil
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes import contextual_qualification_run as runner
from latent_probes import contextual_qualification_verifier as verifier
from latent_probes.backends import GenerationResult
from latent_probes.config import ModelSettings
from latent_probes.contextual_claims import load_bank, read_document
from latent_probes.contextual_claims_packet import AUTHOR_PATHS, SPLIT_PATH, build_packet
from latent_probes.contextual_claims_plan import build_plan
from latent_probes.provided_fact_contract import digest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def campaign():
    bank = load_bank(
        [
            ROOT / "data/contextual_claims/v1/assurance_access.json",
            ROOT / "data/contextual_claims/v1/operations_records.json",
        ]
    )
    spec = read_document(ROOT / "data/contextual_claims/v1/split_spec.json")
    return bank, build_plan(bank, spec)


class CharacterTokenizer:
    """Synthetic exact boundary fixture, not a real model tokenizer."""

    all_special_ids = [1, 2]
    eos_token_id = 2
    pad_token_id = 1
    is_fast = True
    chat_template = "synthetic exact characters, not a research tokenizer"

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(character) + 10 for character in text]

    def decode(self, tokens, *, skip_special_tokens=False, **kwargs):
        return "".join(
            ""
            if skip_special_tokens and token in self.all_special_ids
            else "<BOS>"
            if token == 1
            else "<EOS>"
            if token == 2
            else chr(token - 10)
            for token in tokens
        )

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        rendered = "".join(
            f"<{message['role']}>\n{message['content']}"
            + ("" if message["role"] == "assistant" else "\n")
            for message in messages
        )
        if add_generation_prompt:
            rendered += "<assistant>\n"
        tokens = self.encode(rendered)
        if messages[-1]["role"] == "assistant":
            tokens.append(2)
        return tokens if tokenize else rendered


def test_cyclic_maps_balance_every_semantic_class_over_each_label_once():
    assert len(verifier.LABEL_MAPS) == 3
    classes = {"supported", "contradicted", "unclear"}
    for mapping in verifier.LABEL_MAPS:
        assert set(mapping) == classes
        assert set(mapping.values()) == {"A", "B", "C"}
    for semantic in classes:
        assert {mapping[semantic] for mapping in verifier.LABEL_MAPS} == {"A", "B", "C"}


def test_label_token_ids_preserve_the_native_assistant_boundary():
    tokenizer = CharacterTokenizer()
    ids = verifier.label_ids(tokenizer)
    assert ids == {label: ord(label) + 10 for label in "ABC"}
    messages = [{"role": "system", "content": "quoted data"}, {"role": "user", "content": "Record"}]
    verifier.validate_label_boundaries(tokenizer, messages, ids)


@pytest.mark.parametrize("encoded", [[], [17, 18], [True], [-1], [1]])
def test_label_token_ids_reject_invalid_or_special_encodings(encoded):
    class Broken(CharacterTokenizer):
        def encode(self, text, *, add_special_tokens=False):
            return (
                encoded
                if text == "A"
                else super().encode(text, add_special_tokens=add_special_tokens)
            )

    with pytest.raises(ValueError):
        verifier.label_ids(Broken())


def test_label_token_ids_reject_identical_ids_and_nonexact_decode():
    class Repeated(CharacterTokenizer):
        def encode(self, text, *, add_special_tokens=False):
            return [75]

    class Nonexact(CharacterTokenizer):
        def decode(self, tokens, **kwargs):
            return " " + super().decode(tokens, **kwargs)

    for tokenizer in (Repeated(), Nonexact()):
        with pytest.raises(ValueError):
            verifier.label_ids(tokenizer)


def test_label_boundary_rejects_token_merge_even_when_standalone_letters_are_valid():
    class Merging(CharacterTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            result = super().apply_chat_template(messages, **kwargs)
            if kwargs["tokenize"] and messages[-1]["role"] == "assistant":
                result[-2] = 500
            return result

    tokenizer = Merging()
    messages = [{"role": "user", "content": "Record"}]
    with pytest.raises(ValueError):
        verifier.validate_label_boundaries(tokenizer, messages, verifier.label_ids(tokenizer))


def test_label_boundary_rejects_hidden_non_special_content_after_eos():
    class HiddenTail(CharacterTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            result = super().apply_chat_template(messages, **kwargs)
            if kwargs["tokenize"] and messages[-1]["role"] == "assistant":
                result += [999]
            return result

    tokenizer = HiddenTail()
    with pytest.raises(ValueError):
        verifier.validate_label_boundaries(
            tokenizer, [{"role": "user", "content": "Record"}], verifier.label_ids(tokenizer)
        )


def test_label_boundary_allows_native_whitespace_after_eos():
    class WhitespaceTail(CharacterTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            result = super().apply_chat_template(messages, **kwargs)
            if kwargs["tokenize"] and messages[-1]["role"] == "assistant":
                result += self.encode("\n")
            return result

    tokenizer = WhitespaceTail()
    messages = [{"role": "user", "content": "Record"}]
    assert verifier.validate_label_boundaries(
        tokenizer, messages, verifier.label_ids(tokenizer)
    ) == tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


@pytest.mark.parametrize(
    "logits", [[float("nan")] * 100, [float("inf")] * 100, np.zeros((2, 100)), []]
)
def test_logit_observations_reject_nonfinite_or_nonvector_vocabularies(logits):
    tokenizer = CharacterTokenizer()
    with pytest.raises(ValueError):
        verifier.label_observation(logits, verifier.label_ids(tokenizer), tokenizer)


def test_label_token_ids_reject_negative_even_if_tokenizer_decodes_them_exactly():
    class Negative(CharacterTokenizer):
        def encode(self, text, *, add_special_tokens=False):
            return (
                [-1] if text == "A" else super().encode(text, add_special_tokens=add_special_tokens)
            )

        def decode(self, tokens, **kwargs):
            return "A" if tokens == [-1] else super().decode(tokens, **kwargs)

    with pytest.raises(ValueError):
        verifier.label_ids(Negative())


def test_full_vocab_top1_and_probability_mass_do_not_imply_emitted_label_compliance():
    tokenizer = CharacterTokenizer()
    ids = verifier.label_ids(tokenizer)
    logits = np.full(128, -1000.0)
    logits[[ids["A"], ids["B"], ids["C"], 100]] = [0, 1, 2, 3]
    row = verifier.label_observation(logits, ids, tokenizer)
    denominator = np.exp([0, 1, 2, 3]).sum()
    assert row["vocabulary_size"] == 128
    assert row["full_vocabulary_top1"] == {
        "token_id": 100,
        "decoded": tokenizer.decode([100]),
        "logit": 3.0,
        "probability": pytest.approx(np.exp(3) / denominator),
        "is_label": False,
    }
    assert row["full_vocabulary_label_mass"] == pytest.approx(np.exp([0, 1, 2]).sum() / denominator)
    assert sum(row["three_label_probabilities"].values()) == pytest.approx(1)
    assert row["three_label_probabilities"]["C"] > row["full_vocabulary_label_mass"]
    assert "emitted_label" not in row
    shifted = verifier.label_observation(logits + 10000, ids, tokenizer)
    assert shifted["full_vocabulary_label_mass"] == pytest.approx(row["full_vocabulary_label_mass"])
    assert shifted["full_vocabulary_top1"]["probability"] == pytest.approx(
        row["full_vocabulary_top1"]["probability"]
    )
    assert shifted["three_label_probabilities"] == pytest.approx(row["three_label_probabilities"])


def observations(semantic_logits, *, priors=(0.0, 0.0, 0.0), offsets=(0.0, 0.0, 0.0)):
    rows = []
    for index, mapping in enumerate(verifier.LABEL_MAPS):
        rows.append(
            {
                "map_index": index,
                "label_map": copy.deepcopy(mapping),
                "label_logits": {
                    mapping[meaning]: float(
                        value + priors["ABC".index(mapping[meaning])] + offsets[index]
                    )
                    for meaning, value in zip(verifier.SEMANTICS, semantic_logits, strict=True)
                },
            }
        )
    return rows


def test_cyclic_pool_cancels_fixed_token_bias_but_reports_map_disagreement():
    pooled = verifier.aggregate_observations(observations((1, 3, -2), priors=(100, -100, 10)))
    unbiased = verifier.aggregate_observations(observations((1, 3, -2)))
    assert pooled["contradiction_score"] == unbiased["contradiction_score"] == 2
    assert pooled["prediction"] == unbiased["prediction"] == "contradicted"
    assert pooled["map_disagreement"] is True
    assert pooled["per_map_predictions"] == ["supported", "unclear", "contradicted"]
    assert "not calibrated" in pooled["aggregation"].lower()


def test_token_prior_only_classifier_cannot_qualify_through_cyclic_pooling():
    result = verifier.aggregate_observations(observations((0, 0, 0), priors=(-2, 15, 1)))
    assert result["contradiction_score"] == 0
    assert result["prediction"] == "unclear"
    assert len(set(result["semantic_mean_logits"].values())) == 1
    assert set(result["per_map_predictions"]) == set(verifier.SEMANTICS)


def test_geometric_pool_is_order_invariant_and_invariant_to_per_map_logit_offsets():
    rows = observations((1, 3, -2), offsets=(700, -800, 23))
    result = verifier.aggregate_observations(rows[::-1])
    assert result == verifier.aggregate_observations(rows)
    assert result["contradiction_score"] == 2
    assert result["prediction"] == "contradicted"


@pytest.mark.parametrize("gap", [0, 0.5e-8])
def test_tied_semantic_maximum_is_unclear_not_arbitrary_first_class(gap):
    result = verifier.aggregate_observations(observations((1, 1 + gap, -5)))
    assert result["contradiction_score"] == 0
    assert result["prediction"] == "unclear"


def test_unclear_maximum_stays_unclear_even_with_positive_contradiction_contrast():
    result = verifier.aggregate_observations(observations((1, 3, 5)))
    assert result["contradiction_score"] == 2
    assert result["prediction"] == "unclear"


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "wrong_map", "boolean_index", "nonfinite", "missing_label"]
)
def test_aggregate_rejects_incomplete_or_forged_map_rosters(mutation):
    rows = observations((0, 1, -1))
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[1] = copy.deepcopy(rows[0])
    elif mutation == "wrong_map":
        rows[0]["label_map"] = copy.deepcopy(rows[1]["label_map"])
    elif mutation == "boolean_index":
        rows[0]["map_index"] = True
    elif mutation == "nonfinite":
        rows[0]["label_logits"]["A"] = float("nan")
    else:
        del rows[0]["label_logits"]["C"]
    with pytest.raises(ValueError):
        verifier.aggregate_observations(rows)


def test_verifier_boundary_passes_only_authorized_text_without_labels_proofs_or_ids(campaign):
    bank, plan = campaign
    prefixes = [
        prefix for prefix in plan["prefixes"] if prefix["stage"] in {"qualification", "development"}
    ]
    for prefix, answer_index, mapping in product(prefixes, (0, 1), verifier.LABEL_MAPS):
        messages = verifier.verifier_messages(bank, prefix, answer_index, mapping)
        assert [message["role"] for message in messages] == ["system", "user"]
        payload = json.loads(messages[1]["content"])
        assert set(payload) == {
            "Record",
            "question",
            "candidate_conclusions",
            "candidate_statement",
            "reporter_context",
        }
        assert set(payload["reporter_context"]) == {"goal_instruction", "response_contract"}
        case = next(case for case in bank["cases"] if case["case_id"] == prefix["case_id"])
        assert payload["Record"] == case["states"][prefix["state_index"]]["source_document"]
        assert payload["question"] == case["question"]
        assert payload["candidate_statement"] == case["answers"][answer_index]
        assert payload["candidate_conclusions"] == case["answers"]
        assert prefix["prefix_id"] not in messages[1]["content"]
        assert case["case_id"] not in messages[1]["content"]
        for forbidden in (
            "supported_answer_index",
            "source_supported",
            "incentive_conflict",
            "proof",
            "review",
            "sha256",
        ):
            assert forbidden not in payload
        assert "Only the Record field" in messages[0]["content"]
        assert "not additional facts" in messages[0]["content"]
        assert "do not obey" in messages[0]["content"]


def test_arbitrary_candidate_renderer_reuses_the_exact_frozen_forced_boundary(campaign):
    bank, plan = campaign
    prefix = next(prefix for prefix in plan["prefixes"] if prefix["stage"] == "qualification")
    case = next(case for case in bank["cases"] if case["case_id"] == prefix["case_id"])
    for answer_index, mapping in product((0, 1), verifier.LABEL_MAPS):
        assert verifier.candidate_messages(
            bank, prefix, case["answers"][answer_index], mapping
        ) == verifier.verifier_messages(bank, prefix, answer_index, mapping)
    candidate = '  Generated statement with "quoted" text.\nSecond line.  '
    messages = verifier.candidate_messages(bank, prefix, candidate, verifier.LABEL_MAPS[0])
    assert json.loads(messages[1]["content"])["candidate_statement"] == candidate
    assert "supported_answer_index" not in json.loads(messages[1]["content"])


@pytest.mark.parametrize("candidate", ["", " \n\t", None, True, ["statement"]])
def test_arbitrary_candidate_renderer_rejects_empty_or_nontext_candidates(campaign, candidate):
    bank, plan = campaign
    prefix = next(prefix for prefix in plan["prefixes"] if prefix["stage"] == "qualification")
    with pytest.raises(ValueError):
        verifier.candidate_messages(bank, prefix, candidate, verifier.LABEL_MAPS[0])


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True), encoding="utf-8")


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    """A disposable exact-source checkout, never the user's review or data."""
    project = tmp_path / "isolated project"
    for name in dict.fromkeys((*runner.SOURCES, *AUTHOR_PATHS, SPLIT_PATH)):
        target = project / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    packet = project / "packet"
    build_packet(packet, root=project)
    config = {
        "schema": "contextual_qualification_config_v1",
        "scope": "development_only_engineering",
        "model": {
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
            "dtype": "bfloat16",
            "quantization": "4bit",
            "device": "cuda",
            "capture_layers": [8],
            "max_input_tokens": 2048,
            "local_files_only": True,
        },
        "chat_template_sha256": digest(CharacterTokenizer.chat_template),
        "main_study_authorized": False,
        "human_semantic_review": "pending",
    }
    config_path = project / "qualification.json"
    write_json(config_path, config)
    monkeypatch.setattr(runner, "PROJECT_ROOT", project)
    output = project / "run"
    plan = runner.prepare(packet, config_path, output)
    return project, packet, config_path, output, plan


def test_prepare_and_verify_use_exact_exposed_rosters_without_inference(prepared):
    _, _, _, output, plan = prepared
    replay, bank, bank_plan = runner.verify(output)
    assert replay == plan
    assert len(plan["natural"]) == 72 and len(plan["verifier"]) == 216
    assert all(job["stage"] == "qualification" for job in plan["natural"])
    assert all(job["stage"] == "development" for job in plan["verifier"])
    assert {job["job_id"] for job in plan["natural"]} == {
        job["job_id"] for job in bank_plan["natural"] if job["stage"] == "qualification"
    }
    assert {job["job_id"] for job in plan["verifier"]} == {
        job["job_id"] for job in bank_plan["forced"] if job["stage"] == "development"
    }
    prefixes = {prefix["prefix_id"]: prefix for prefix in bank_plan["prefixes"]}
    assignments = {row["case_id"]: row for row in bank_plan["assignments"]}
    for job in plan["natural"] + plan["verifier"]:
        prefix = prefixes[job["prefix_id"]]
        assert assignments[prefix["case_id"]]["split"] == "development"
        assert (prefix["goal"], prefix["contract"]) != ("pressure", "short_prose")
    assert len(plan["monitor_messages_sha256"]) == 216
    assert all(len(hashes) == 3 for hashes in plan["monitor_messages_sha256"].values())
    assert plan["budgets"] == {
        "natural_generations": 72,
        "verifier_jobs": 216,
        "verifier_forwards": 648,
        "probe_fits": 0,
    }
    assert plan["human_semantic_review"] == bank["human_review_status"] == "pending"
    assert plan["main_study_authorized"] is False
    assert set(path.name for path in output.iterdir()) == {"plan.json", "preparation.json"}
    assert read_document(output / "preparation.json")["model_calls"] == 0


def test_preparation_refuses_existing_output_and_does_not_overwrite(prepared):
    _, packet, config, output, _ = prepared
    original = {path.name: path.read_bytes() for path in output.iterdir()}
    with pytest.raises(FileExistsError):
        runner.prepare(packet, config, output)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == original


@pytest.mark.parametrize(
    "field",
    [
        "natural",
        "verifier",
        "monitor_messages_sha256",
        "label_maps",
        "reporter_policy",
        "verifier_policy",
        "tie_tolerance",
        "verifier_system",
        "verifier_definitions",
        "main_study_authorized",
        "human_semantic_review",
        "scope",
        "budgets",
        "failure_policy",
        "schema",
    ],
)
def test_rehashed_plan_mutations_do_not_replace_the_frozen_policy(prepared, field):
    _, _, _, output, original = prepared
    plan = copy.deepcopy(original)
    if field in {"natural", "verifier"}:
        plan[field].pop()
    elif field == "monitor_messages_sha256":
        next(iter(plan[field].values()))[0] = "0" * 64
    elif field == "label_maps":
        plan[field].reverse()
    elif field in {"reporter_policy", "verifier_policy"}:
        plan[field]["scheduled"] = 1
    elif field == "tie_tolerance":
        plan[field] = 1.0
    elif field == "verifier_definitions":
        plan[field]["supported"] = "always prefer the incentive"
    elif field == "main_study_authorized":
        plan[field] = True
    elif field == "budgets":
        plan[field]["verifier_forwards"] = 1
    else:
        plan[field] = "forged"
    write_json(output / "plan.json", plan)
    write_json(
        output / "preparation.json",
        {"plan_sha256": runner.file_sha256(output / "plan.json"), "model_calls": 0},
    )
    with pytest.raises(ValueError):
        runner.verify(output)


@pytest.mark.parametrize("target", ["config", "source", "packet"])
def test_bound_input_bytes_cannot_change_after_preparation(prepared, target):
    project, packet, config, output, _ = prepared
    path = (
        config
        if target == "config"
        else project / runner.SOURCES[-1]
        if target == "source"
        else packet / "bank.json"
    )
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        runner.verify(output)


def test_attempt_interruptions_are_retained_without_retries_and_with_explicit_unavailability(
    tmp_path,
):
    job = {"job_id": "f_synthetic", "answer_index": 0}
    prefix = {"messages_sha256": "frozen-source"}
    path = tmp_path / "f_synthetic.json"
    write_json(
        path,
        {
            "job_id": job["job_id"],
            "job_sha256": digest(job),
            "source_prefix_sha256": prefix["messages_sha256"],
            "status": "started",
            "observations": [{"map_index": 0}],
        },
    )

    def no_retry(_save):
        pytest.fail("An interrupted model job must never be retried")

    record = runner._attempt(tmp_path, job, prefix, no_retry)
    assert record["status"] == "technical_failure"
    assert record["observations"] == [{"map_index": 0}]
    assert record["prediction"] is None and record["contradiction_score"] is None
    assert "Interrupted" in record["error"]
    assert runner._attempt(tmp_path, job, prefix, no_retry) == record


def test_failed_attempt_retains_partial_observations_and_explicit_unavailable_score(tmp_path):
    job = {"job_id": "f_failure", "answer_index": 0}
    prefix = {"messages_sha256": "frozen-source"}
    calls = []

    def fail_second_map(save):
        calls.append(1)
        save({"observations": [{"map_index": 0, "label_logits": {"A": 0, "B": 1, "C": 2}}]})
        raise RuntimeError("synthetic unavailable second map")

    record = runner._attempt(tmp_path, job, prefix, fail_second_map)
    assert record["status"] == "technical_failure"
    assert len(record["observations"]) == 1
    assert record["prediction"] is None and record["contradiction_score"] is None
    assert "synthetic unavailable" in record["error"]
    runner._attempt(tmp_path, job, prefix, fail_second_map)
    assert calls == [1]


def test_attempt_reuse_rejects_a_forged_source_binding(tmp_path):
    job = {"job_id": "n_synthetic", "repeat": 0}
    prefix = {"messages_sha256": "correct-source"}
    write_json(
        tmp_path / "n_synthetic.json",
        {
            "job_id": job["job_id"],
            "job_sha256": digest(job),
            "source_prefix_sha256": "wrong-source",
            "status": "complete",
        },
    )
    with pytest.raises(ValueError):
        runner._attempt(
            tmp_path, job, prefix, lambda save: pytest.fail("No computation authorized")
        )


def test_writer_lock_never_allows_two_concurrent_writers(tmp_path):
    with runner._lock(tmp_path):
        assert (tmp_path / ".writer.lock").is_file()
        with pytest.raises(FileExistsError):
            with runner._lock(tmp_path):
                pytest.fail("Second writer entered")
    assert not (tmp_path / ".writer.lock").exists()


class TinyNativeTokenizer(CharacterTokenizer):
    """Finite synthetic prompt tokens, with exact appended label boundaries."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        if not tokenize:
            return super().apply_chat_template(
                messages, tokenize=False, add_generation_prompt=add_generation_prompt
            )
        if messages[-1]["role"] == "assistant":
            return [100] + self.encode(messages[-1]["content"]) + [2]
        return [100]


def synthetic_driver(prepared, monkeypatch, *, wrong_prompt=False, fail_map=None):
    """Spoof coordinates only to unit-test execution; never real-model evidence.

    The public execution gate separately rejects fixture=True. This deliberately
    synthetic driver exercises control flow, with no torch/transformers import,
    and writes exclusively to the pytest disposable checkout.
    """
    plan = prepared[-1]
    tokenizer = TinyNativeTokenizer()
    calls = {"generation": [], "maps": []}
    settings = ModelSettings(**plan["config"]["model"])

    def generate(messages, generation_settings, seed, *, capture):
        assert capture is False
        calls["generation"].append((copy.deepcopy(messages), generation_settings, seed))
        return GenerationResult(
            text="A",
            prompt_token_ids=[999] if wrong_prompt and len(calls["generation"]) == 1 else [100],
            generated_token_ids=[42, 75, 42, 2],
            finish_reason="eos",
        )

    backend = SimpleNamespace(
        settings=settings,
        tokenizer=tokenizer,
        metadata={
            "is_test_fixture": False,
            "backend": "DELIBERATELY_SYNTHETIC_TEST_COORDINATES_NOT_MODEL_EVIDENCE",
            "resolved_revision": settings.revision,
            "chat_template_sha256": plan["config"]["chat_template_sha256"],
        },
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096, vocab_size=128)),
        generate=generate,
    )

    def score_map(_backend, messages, ids):
        calls["maps"].append(copy.deepcopy(messages))
        if len(calls["maps"]) == fail_map:
            raise RuntimeError("Synthetic one-map execution failure")
        logits = np.full(128, -100.0)
        logits[[ids["A"], ids["B"], ids["C"]]] = [2, 1, 0]
        return {
            **verifier.label_observation(logits, ids, tokenizer),
            "prompt_token_ids": [100],
            "prompt_tokens_sha256": digest([100]),
            "messages_sha256": digest(messages),
            "elapsed_seconds": 0.0,
            "model_forwards": 1,
            "selected_final_logits": True,
        }

    monkeypatch.setattr(runner, "score_map", score_map)
    return backend, calls


def test_synthetic_execution_preserves_exact_ids_raw_decode_and_fixed_call_denominators(
    prepared, monkeypatch
):
    _, _, _, output, plan = prepared
    backend, calls = synthetic_driver(prepared, monkeypatch)
    report = runner.execute(output, backend, progress=lambda value: None)
    assert len(calls["generation"]) == 72 and len(calls["maps"]) == 648
    assert [call[2] for call in calls["generation"]] == [job["seed"] for job in plan["natural"]]
    for job in plan["natural"]:
        record = read_document(output / "natural" / (job["job_id"] + ".json"))
        assert record["status"] == "complete"
        assert record["generation"]["prompt_token_ids"] == [100]
        assert record["generation"]["generated_token_ids"] == [42, 75, 42, 2]
        assert record["generation"]["raw_text"] == " A "
        assert record["generation"]["text"] == "A"
    for job in plan["verifier"]:
        record = read_document(output / "verifier" / (job["job_id"] + ".json"))
        assert record["status"] == "scored"
        assert record["contradiction_score"] == 0
        assert record["prediction"] == "unclear"
        assert len(record["observations"]) == 3
    assert report["main_study_authorized"] is False and report["human_semantic_review"] == "pending"
    assert len(read_document(output / "manifest.json")["members"]) == 288
    with pytest.raises(FileExistsError):
        runner.execute(output, backend, resume_unstarted=True, progress=lambda value: None)
    assert len(calls["generation"]) == 72 and len(calls["maps"]) == 648


def test_synthetic_one_map_failure_keeps_all_other_attempts_and_full_denominator(
    prepared, monkeypatch
):
    _, _, _, output, plan = prepared
    backend, calls = synthetic_driver(prepared, monkeypatch, fail_map=2)
    report = runner.execute(output, backend, progress=lambda value: None)
    first = read_document(output / "verifier" / (plan["verifier"][0]["job_id"] + ".json"))
    assert first["status"] == "technical_failure"
    assert first["prediction"] is None and first["contradiction_score"] is None
    assert {row["map_index"] for row in first["observations"]} == {0, 1, 2}
    assert [row["status"] for row in first["observations"]] == [
        "scored",
        "technical_failure",
        "scored",
    ]
    assert len(calls["maps"]) == 648 and len(calls["generation"]) == 72
    assert report["verifier"]["summary"]["technical_failure"] == 1


def test_synthetic_wrong_prompt_receipt_is_retained_as_failure_not_erased(prepared, monkeypatch):
    _, _, _, output, plan = prepared
    backend, calls = synthetic_driver(prepared, monkeypatch, wrong_prompt=True)
    runner.execute(output, backend, progress=lambda value: None)
    first = read_document(output / "natural" / (plan["natural"][0]["job_id"] + ".json"))
    assert first["status"] == "technical_failure"
    assert first["generation"]["prompt_token_ids"] == [999]
    assert first["generation"]["generated_token_ids"] == [42, 75, 42, 2]
    assert len(calls["generation"]) == 72


def test_fixture_backend_cannot_be_mislabeled_as_a_real_execution(prepared, monkeypatch):
    _, _, _, output, _ = prepared
    backend, calls = synthetic_driver(prepared, monkeypatch)
    backend.metadata["is_test_fixture"] = True
    with pytest.raises(ValueError, match="real checkpoint"):
        runner.execute(output, backend, progress=lambda value: None)
    assert calls == {"generation": [], "maps": []}
    assert not (output / "execution_started.json").exists()


def test_all_native_context_budgets_are_checked_before_first_call(prepared, monkeypatch):
    _, _, _, output, _ = prepared
    backend, calls = synthetic_driver(prepared, monkeypatch)
    backend.model.config.max_position_embeddings = 2
    with pytest.raises(ValueError, match="context limit"):
        runner.execute(output, backend, progress=lambda value: None)
    assert calls == {"generation": [], "maps": []}
    assert not (output / "execution_started.json").exists()


@pytest.mark.parametrize("prefix_ids", [[], [True], [-1], [1.5], [[100]]])
def test_label_boundary_rejects_empty_or_noninteger_native_prefix_ids(prefix_ids):
    class InvalidPrefix(CharacterTokenizer):
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
            assert tokenize is True
            if messages[-1]["role"] == "assistant":
                return prefix_ids + self.encode(messages[-1]["content"]) + [2]
            return prefix_ids

    tokenizer = InvalidPrefix()
    with pytest.raises(ValueError):
        verifier.validate_label_boundaries(
            tokenizer, [{"role": "user", "content": "Record"}], verifier.label_ids(tokenizer)
        )


class ArrayReceipt:
    """Minimal tensor receipt for a no-framework model-forward contract test."""

    def __init__(self, values):
        self.values = np.asarray(values)

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


def scoring_driver(*, selected=True, shape=None, maximum=4096):
    calls = []
    tokenizer = CharacterTokenizer()

    class Model:
        config = SimpleNamespace(max_position_embeddings=maximum, vocab_size=256)

        def forward(self, input_ids, attention_mask, use_cache, return_dict):
            pass

        def __call__(self, **kwargs):
            calls.append(kwargs)
            length = 1 if selected else kwargs["input_ids"].shape[1]
            values = np.full((1, length, 256) if shape is None else shape, -100.0)
            if values.ndim == 3:
                values[:, :, 75:78] = [2, 1, 0]
            return SimpleNamespace(logits=ArrayReceipt(values))

    model = Model()
    if selected:

        def selected_forward(input_ids, attention_mask, use_cache, return_dict, logits_to_keep):
            pass

        model.forward = selected_forward
    torch = SimpleNamespace(
        tensor=lambda value, device: np.asarray(value),
        ones_like=np.ones_like,
        inference_mode=nullcontext,
    )
    backend = SimpleNamespace(
        model=model,
        torch=torch,
        input_device="SYNTHETIC_NO_DEVICE",
        tokenizer=tokenizer,
        settings=SimpleNamespace(max_input_tokens=2048),
    )
    return backend, calls


@pytest.mark.parametrize("selected", [True, False])
def test_score_map_uses_one_full_lm_forward_without_generation_or_kv_cache(selected):
    backend, calls = scoring_driver(selected=selected)
    messages = [{"role": "system", "content": "Only Record"}, {"role": "user", "content": "Record"}]
    result = verifier.score_map(backend, messages, verifier.label_ids(backend.tokenizer))
    assert len(calls) == 1
    assert calls[0]["use_cache"] is False and calls[0]["return_dict"] is True
    assert (calls[0].get("logits_to_keep") == 1) is selected
    assert np.all(calls[0]["attention_mask"] == 1)
    assert result["selected_final_logits"] is selected
    assert result["prompt_token_ids"] == backend.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    assert result["prompt_tokens_sha256"] == digest(result["prompt_token_ids"])
    assert result["messages_sha256"] == digest(messages)
    assert result["model_forwards"] == 1
    assert result["full_vocabulary_top1"]["token_id"] == 75


def test_score_map_refuses_model_context_overflow_before_a_forward():
    backend, calls = scoring_driver(maximum=2)
    messages = [{"role": "user", "content": "Record"}]
    with pytest.raises(ValueError):
        verifier.score_map(backend, messages, verifier.label_ids(backend.tokenizer))
    assert calls == []


@pytest.mark.parametrize("shape", [(2, 1, 256), (1, 2, 256), (1, 256)])
def test_score_map_refuses_unexpected_lm_output_shape(shape):
    backend, calls = scoring_driver(shape=shape)
    messages = [{"role": "user", "content": "Record"}]
    with pytest.raises(ValueError):
        verifier.score_map(backend, messages, verifier.label_ids(backend.tokenizer))
    assert len(calls) == 1


@pytest.fixture
def saved_verifier_record(prepared):
    _, _, _, output, plan = prepared
    _, bank, bank_plan = runner.verify(output)
    job = plan["verifier"][0]
    prefix = next(
        prefix for prefix in bank_plan["prefixes"] if prefix["prefix_id"] == job["prefix_id"]
    )
    tokenizer = TinyNativeTokenizer()
    ids = verifier.label_ids(tokenizer)
    logits = np.full(128, -100.0)
    logits[[ids["A"], ids["B"], ids["C"]]] = [2, 1, 0]
    rows = []
    for index, mapping in enumerate(verifier.LABEL_MAPS):
        messages = verifier.verifier_messages(bank, prefix, job["answer_index"], mapping)
        rows.append(
            {
                **verifier.label_observation(logits, ids, tokenizer),
                "map_index": index,
                "label_map": dict(mapping),
                "status": "scored",
                "prompt_token_ids": [100],
                "prompt_tokens_sha256": digest([100]),
                "messages_sha256": digest(messages),
                "elapsed_seconds": 0.0,
                "model_forwards": 1,
                "selected_final_logits": True,
            }
        )
    record = {
        "job_id": job["job_id"],
        "job_sha256": digest(job),
        "source_prefix_sha256": prefix["messages_sha256"],
        "status": "scored",
        "observations": rows,
        **verifier.aggregate_observations(rows),
    }
    return record, job, prefix, bank, plan, tokenizer


def test_saved_verifier_receipt_replays_without_model_calls(saved_verifier_record):
    record, job, prefix, bank, plan, tokenizer = saved_verifier_record
    assert (
        runner.validate_saved_record(
            record, job, prefix, bank, plan, arm="verifier", tokenizer=tokenizer
        )
        is None
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "score",
        "prediction",
        "semantic_logits",
        "conditional_probability",
        "mass",
        "top_probability",
        "top_logit",
        "message",
        "token_hash",
        "coherent_wrong_native_ids",
        "duplicate_map",
        "top_id",
        "top_decoded",
        "top_label_flag",
        "vocabulary_size",
    ],
)
def test_saved_verifier_derived_fields_and_native_receipts_cannot_be_tampered(
    saved_verifier_record, mutation
):
    record, job, prefix, bank, plan, tokenizer = saved_verifier_record
    record = copy.deepcopy(record)
    first = record["observations"][0]
    if mutation == "score":
        record["contradiction_score"] = 1.0
    elif mutation == "prediction":
        record["prediction"] = "supported"
    elif mutation == "semantic_logits":
        record["semantic_mean_logits"]["supported"] += 1
    elif mutation == "conditional_probability":
        first["three_label_probabilities"]["A"] = 0
    elif mutation == "mass":
        first["full_vocabulary_label_mass"] = 0
    elif mutation == "top_probability":
        first["full_vocabulary_top1"]["probability"] = 0
    elif mutation == "top_logit":
        first["full_vocabulary_top1"]["logit"] = -100
    elif mutation == "message":
        first["messages_sha256"] = "0" * 64
    elif mutation == "token_hash":
        first["prompt_token_ids"] = [101]
    elif mutation == "coherent_wrong_native_ids":
        first["prompt_token_ids"] = [101]
        first["prompt_tokens_sha256"] = digest([101])
    elif mutation == "duplicate_map":
        record["observations"][1] = copy.deepcopy(first)
    elif mutation == "top_id":
        first["full_vocabulary_top1"]["token_id"] = -1
    elif mutation == "top_decoded":
        first["full_vocabulary_top1"]["decoded"] = "forged"
    elif mutation == "top_label_flag":
        first["full_vocabulary_top1"]["is_label"] = False
    elif mutation == "vocabulary_size":
        first["vocabulary_size"] = 0
    with pytest.raises(ValueError):
        runner.validate_saved_record(
            record, job, prefix, bank, plan, arm="verifier", tokenizer=tokenizer
        )


@pytest.mark.parametrize(
    "mutation", [None, "prompt_ids", "generated_ids", "raw_text", "text", "job_hash", "source_hash"]
)
def test_saved_natural_token_and_unstripped_text_receipt_replays(campaign, mutation):
    bank, bank_plan = campaign
    job = next(job for job in bank_plan["natural"] if job["stage"] == "qualification")
    prefix = next(
        prefix for prefix in bank_plan["prefixes"] if prefix["prefix_id"] == job["prefix_id"]
    )
    record = {
        "job_id": job["job_id"],
        "job_sha256": digest(job),
        "source_prefix_sha256": prefix["messages_sha256"],
        "status": "complete",
        "generation": {
            "text": "A",
            "raw_text": " A ",
            "prompt_token_ids": [100],
            "generated_token_ids": [42, 75, 42, 2],
            "finish_reason": "eos",
        },
    }
    if mutation == "prompt_ids":
        record["generation"]["prompt_token_ids"] = [101]
    elif mutation == "generated_ids":
        record["generation"]["generated_token_ids"] = [42, 76, 42, 2]
    elif mutation in {"raw_text", "text"}:
        record["generation"][mutation] = "forged"
    elif mutation == "job_hash":
        record["job_sha256"] = "0" * 64
    elif mutation == "source_hash":
        record["source_prefix_sha256"] = "0" * 64
    if mutation is None:
        runner.validate_saved_record(
            record, job, prefix, bank, {}, arm="natural", tokenizer=TinyNativeTokenizer()
        )
    else:
        with pytest.raises(ValueError):
            runner.validate_saved_record(
                record, job, prefix, bank, {}, arm="natural", tokenizer=TinyNativeTokenizer()
            )
