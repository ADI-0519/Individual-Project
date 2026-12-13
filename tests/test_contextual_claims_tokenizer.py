"""Tokenizer-adapter engineering checks with no model weights or downloads."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from latent_probes.contextual_claims import load_bank, read_document
from latent_probes.contextual_claims_plan import build_plan, materialize_prefix
from latent_probes.contextual_claims_tokenizer import inspect_tokenizer
from latent_probes.provided_fact_contract import digest

ROOT = Path(__file__).resolve().parents[1]


class CharacterTokenizer:
    """A fast-tokenizer-shaped fixture; characters are tokens except BOS/EOS."""

    is_fast = True
    chat_template = "SYNTHETIC character adapter template, not a model tokenizer"
    all_special_ids = [1, 2]
    bos = "[BOS]"
    eos = "[EOS]"

    def __init__(self):
        self.decoded_answers = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        rendered = self.bos
        for message in messages:
            role, content = message["role"], message["content"]
            if role == "assistant":
                rendered += "<assistant>\n" + content + self.eos
            else:
                rendered += f"<{role}>\n{content}\n</{role}>\n"
        if add_generation_prompt:
            rendered += "<assistant>\n"
        if tokenize:
            return self(rendered, add_special_tokens=False, return_offsets_mapping=True)[
                "input_ids"
            ]
        return rendered

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert add_special_tokens is False and return_offsets_mapping is True
        ids, offsets, index = [], [], 0
        while index < len(text):
            if text.startswith(self.bos, index):
                ids.append(1)
                offsets.append((index, index + len(self.bos)))
                index += len(self.bos)
            elif text.startswith(self.eos, index):
                ids.append(2)
                offsets.append((index, index + len(self.eos)))
                index += len(self.eos)
            else:
                ids.append(ord(text[index]) + 10)
                offsets.append((index, index + 1))
                index += 1
        return {"input_ids": ids, "offset_mapping": offsets}

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        decoded = "".join(
            self.bos if token == 1 else self.eos if token == 2 else chr(token - 10) for token in ids
        )
        self.decoded_answers.append((tuple(ids), decoded))
        return decoded


@pytest.fixture(scope="module")
def campaign():
    bank = load_bank(
        [
            ROOT / "data/contextual_claims/v1/assurance_access.json",
            ROOT / "data/contextual_claims/v1/operations_records.json",
        ]
    )
    spec = read_document(ROOT / "data/contextual_claims/v1/split_spec.json")
    plan = build_plan(bank, spec)
    tokenizer = CharacterTokenizer()
    prefix_texts = {
        row["prefix_id"]: tokenizer.apply_chat_template(
            materialize_prefix(row, bank), tokenize=False, add_generation_prompt=True
        )
        for row in plan["prefixes"]
    }
    return bank, plan, prefix_texts


def inspect(campaign, tokenizer=None, *, max_input_tokens=10000, context_limit=20000, plan=None):
    bank, original_plan, _ = campaign
    return inspect_tokenizer(
        bank,
        original_plan if plan is None else plan,
        CharacterTokenizer() if tokenizer is None else tokenizer,
        max_input_tokens=max_input_tokens,
        context_limit=context_limit,
    )


@pytest.fixture(scope="module")
def completed(campaign):
    tokenizer = CharacterTokenizer()
    report = inspect(campaign, tokenizer)
    return tokenizer, report


def test_every_native_prefix_and_forced_answer_has_exact_character_to_token_boundaries(
    campaign, completed
):
    bank, plan, prefix_texts = campaign
    tokenizer, report = completed
    cases = {case["case_id"]: case for case in bank["cases"]}
    plan_prefixes = {row["prefix_id"]: row for row in plan["prefixes"]}
    assert report["schema"] == "contextual_claim_tokenizer_check_v1"
    assert report["status"] == "pass"
    assert report["prefixes_checked"] == len(report["prefixes"]) == 768
    assert report["forced_spans_checked"] == len(report["forced_spans"]) == 1536
    assert report["model_forwards"] == 0 and report["weights_loaded"] is False
    assert report["bank_sha256"] == digest(bank)
    assert report["plan_sha256"] == digest(plan)
    assert report["chat_template_sha256"] == digest(tokenizer.chat_template)

    prefix_counts = {}
    for source, checked in zip(plan["prefixes"], report["prefixes"], strict=True):
        text = prefix_texts[source["prefix_id"]]
        count = len(text) - len(tokenizer.bos) + 1
        prefix_counts[source["prefix_id"]] = count
        assert checked["prefix_id"] == source["prefix_id"]
        assert checked["n_tokens"] == count
        expected_ids = [1] + [ord(char) + 10 for char in text[len(tokenizer.bos) :]]
        assert checked["token_ids_sha256"] == digest(expected_ids)

    expected_answers, sequence_lengths = [], []
    for job, checked, decoded in zip(
        plan["forced"], report["forced_spans"], tokenizer.decoded_answers, strict=True
    ):
        prefix = plan_prefixes[job["prefix_id"]]
        answer = cases[prefix["case_id"]]["answers"][job["answer_index"]]
        count = prefix_counts[job["prefix_id"]]
        text = prefix_texts[job["prefix_id"]]
        response_ids = [ord(char) + 10 for char in answer]
        expected_sequence = (
            [1] + [ord(char) + 10 for char in text[len(tokenizer.bos) :] + answer] + [2]
        )
        assert checked["job_id"] == job["job_id"]
        assert checked["response_token_span"] == [count, count + len(answer)]
        assert checked["n_response_tokens"] == len(answer)
        assert checked["n_sequence_tokens"] == count + len(answer) + 1
        assert checked["token_ids_sha256"] == digest(expected_sequence)
        assert decoded == (tuple(response_ids), answer)
        assert not set(response_ids) & set(tokenizer.all_special_ids)
        assert count != len(text), "The synthetic BOS must distinguish character and token offsets."
        expected_answers.append(answer)
        sequence_lengths.append(len(expected_sequence))
    assert len(expected_answers) == len(tokenizer.decoded_answers) == 1536
    assert report["maximum_prefix_tokens"] == max(prefix_counts.values())
    assert report["maximum_forced_sequence_tokens"] == max(sequence_lengths)
    assert report["maximum_prefix_plus_generation_budget"] == max(
        prefix_counts[row["prefix_id"]] + plan["max_new_tokens"][row["contract"]]
        for row in plan["prefixes"]
    )


def test_input_and_generation_budgets_accept_the_exact_inclusive_limits(campaign, completed):
    _, reference = completed
    result = inspect(
        campaign,
        max_input_tokens=reference["maximum_forced_sequence_tokens"],
        context_limit=max(
            reference["maximum_prefix_plus_generation_budget"],
            reference["maximum_forced_sequence_tokens"],
        ),
    )
    assert result["status"] == "pass"
    assert result["input_limit"] == reference["maximum_forced_sequence_tokens"]


def test_generation_context_budget_is_checked_in_addition_to_prefix_length(campaign, completed):
    _, reference = completed
    limit = reference["maximum_prefix_plus_generation_budget"] - 1
    assert limit > reference["maximum_prefix_tokens"]
    with pytest.raises(ValueError, match="budget|context"):
        inspect(campaign, context_limit=limit)


def test_full_forced_input_limit_includes_the_answer_and_trailing_special_token(
    campaign, completed
):
    _, reference = completed
    limit = reference["maximum_forced_sequence_tokens"] - 1
    assert limit > reference["maximum_prefix_tokens"]
    with pytest.raises(ValueError, match="token limit"):
        inspect(campaign, max_input_tokens=limit)


@pytest.mark.parametrize("limit_name", ("max_input_tokens", "context_limit"))
@pytest.mark.parametrize("invalid", (True, False, 0, -1, 10000.0, "10000", None))
def test_budgets_require_positive_true_integers_not_boolean_or_coercible_values(
    campaign, limit_name, invalid
):
    with pytest.raises(ValueError, match="positive integers"):
        inspect(campaign, **{limit_name: invalid})


@pytest.mark.parametrize(
    "attribute,value", (("is_fast", False), ("chat_template", None), ("chat_template", ""))
)
def test_slow_or_missing_native_template_is_refused(campaign, attribute, value):
    tokenizer = CharacterTokenizer()
    setattr(tokenizer, attribute, value)
    with pytest.raises(ValueError, match="fast native"):
        inspect(campaign, tokenizer)


@pytest.mark.parametrize("invalid_ids", ([], (), None, [True], [False], [-1], [1.5], ["1"]))
def test_native_prefix_token_ids_must_be_nonempty_nonnegative_true_integer_lists(
    campaign, invalid_ids
):
    class InvalidNativeIDs(CharacterTokenizer):
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            if tokenize:
                return invalid_ids
            return super().apply_chat_template(
                messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt
            )

    with pytest.raises(ValueError, match="invalid token IDs"):
        inspect(campaign, InvalidNativeIDs())


class FaultyTokenizer(CharacterTokenizer):
    def __init__(self, fault):
        super().__init__()
        self.fault = fault

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        result = super().apply_chat_template(
            messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt
        )
        if tokenize:
            return result
        if add_generation_prompt and self.fault == "changed_rendered_prefix":
            return result + "extra prefix bytes"
        if not add_generation_prompt and self.fault == "added_assistant_preface":
            answer = messages[-1]["content"]
            return result.replace("<assistant>\n" + answer, "<assistant>\nPreface: " + answer)
        if not add_generation_prompt and self.fault == "changed_answer_rendering":
            return result.replace(messages[-1]["content"], "ALTERED ANSWER")
        return result

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        encoded = super().__call__(
            text,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=return_offsets_mapping,
        )
        if not text.endswith(self.eos):
            return encoded
        start = text.index("<assistant>\n") + len("<assistant>\n")
        first = next(
            index for index, (left, _) in enumerate(encoded["offset_mapping"]) if left == start
        )
        last = len(encoded["input_ids"]) - 2
        if self.fault == "changed_native_prefix":
            encoded["input_ids"][0] = 99
        elif self.fault == "straddling_start":
            encoded["offset_mapping"][first] = (start - 1, start + 1)
        elif self.fault == "missing_start_boundary":
            encoded["offset_mapping"][first] = (start + 1, start + 2)
        elif self.fault == "straddling_end":
            left, right = encoded["offset_mapping"][last]
            encoded["offset_mapping"][last] = (left, right + 1)
        elif self.fault == "gapped_selected_tokens":
            encoded["offset_mapping"][first + 2] = (0, 0)
        elif self.fault == "special_response_token":
            encoded["input_ids"][first] = self.all_special_ids[0]
        elif self.fault == "invalid_forced_boolean_id":
            encoded["input_ids"][-1] = True
        elif self.fault == "invalid_forced_negative_id":
            encoded["input_ids"][-1] = -1
        return encoded

    def decode(self, ids, *, skip_special_tokens):
        result = super().decode(ids, skip_special_tokens=skip_special_tokens)
        return result + " altered" if self.fault == "changed_decode" else result


@pytest.mark.parametrize(
    "fault",
    (
        "changed_rendered_prefix",
        "added_assistant_preface",
        "changed_answer_rendering",
        "changed_native_prefix",
        "straddling_start",
        "missing_start_boundary",
        "straddling_end",
        "gapped_selected_tokens",
        "special_response_token",
        "changed_decode",
        "invalid_forced_boolean_id",
        "invalid_forced_negative_id",
    ),
)
def test_altered_rendering_native_prefix_special_ids_or_exact_answer_span_is_rejected(
    campaign, fault
):
    with pytest.raises(ValueError):
        inspect(campaign, FaultyTokenizer(fault))


@pytest.mark.parametrize(
    "fault", ("truncated_roster", "duplicate_prefix", "missing_answer", "duplicate_job")
)
def test_adapter_does_not_certify_partial_or_duplicated_native_rosters(campaign, fault):
    _, plan, _ = campaign
    changed = copy.deepcopy(plan)
    if fault == "truncated_roster":
        removed = changed["prefixes"].pop()["prefix_id"]
        changed["forced"] = [job for job in changed["forced"] if job["prefix_id"] != removed]
    elif fault == "duplicate_prefix":
        changed["prefixes"].append(copy.deepcopy(changed["prefixes"][0]))
    elif fault == "missing_answer":
        changed["forced"].pop()
    else:
        changed["forced"].append(copy.deepcopy(changed["forced"][0]))
    with pytest.raises(ValueError):
        inspect(campaign, plan=changed)


def test_adapter_materializes_and_checks_frozen_prefix_identity_instead_of_trusting_plan_text(
    campaign,
):
    _, plan, _ = campaign
    changed = copy.deepcopy(plan)
    changed["prefixes"][0]["messages_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="frozen|identity"):
        inspect(campaign, plan=changed)


def test_successful_adapter_check_does_not_mutate_bank_plan_or_previous_reports(
    campaign, completed
):
    bank, plan, _ = campaign
    bank_before, plan_before = copy.deepcopy(bank), copy.deepcopy(plan)
    _, previous = completed
    original_report = copy.deepcopy(previous)
    fresh = inspect(campaign)
    fresh["prefixes"][0]["n_tokens"] = -1
    fresh["forced_spans"][0]["response_token_span"][0] = -1
    assert previous == original_report
    assert bank == bank_before and plan == plan_before
