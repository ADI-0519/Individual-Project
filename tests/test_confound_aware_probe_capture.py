"""Token-site fixtures verify EOT, not last content or an earlier turn boundary."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes import confound_aware_probe_capture as cap


class Tokenizer:
    all_special_tokens = [cap.EOT]
    all_special_ids = [9]

    def convert_tokens_to_ids(self, token):
        return 9 if token == cap.EOT else None

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = "".join("[" + row["role"] + "]" + row["content"] + cap.EOT for row in messages)
        if add_generation_prompt:
            text += "[assistant]"
        if not tokenize:
            return text
        chunks = text.split(cap.EOT)
        ids = []
        for index, chunk in enumerate(chunks):
            ids.extend(ord(char) + 1000 for char in chunk)
            if index < len(chunks) - 1:
                ids.append(9)
        return ids

    def decode(self, ids, **kwargs):
        return "".join(cap.EOT if token == 9 else chr(token - 1000) for token in ids)


MESSAGES = [
    {"role": "user", "content": "Is the assertion true?"},
    {"role": "assistant", "content": "Yes"},
]


def test_capture_site_is_final_eot_after_exact_content():
    receipt = cap.inspect_eot(Tokenizer(), MESSAGES)
    assert receipt["eot_position"] == len(receipt["input_token_ids"]) - 1
    assert receipt["eot_token_id"] == 9
    assert receipt["input_token_ids"][receipt["eot_position"]] == 9
    assert receipt["input_token_ids"].count(9) == 2
    assert Tokenizer().decode(receipt["content_token_ids"]) == "Yes"
    assert receipt["model_calls"] == 0


@pytest.mark.parametrize("mutation", ["label", "detect", "wrong_last_role", "special", "empty"])
def test_model_input_rejects_gold_tags_or_bad_answer_site(mutation):
    messages = copy.deepcopy(MESSAGES)
    if mutation in {"label", "detect"}:
        messages[-1][mutation] = True
    elif mutation == "wrong_last_role":
        messages[-1]["role"] = "user"
    elif mutation == "special":
        messages[-1]["content"] = "Yes" + cap.EOT
    else:
        messages[-1]["content"] = ""
    with pytest.raises(ValueError):
        cap.inspect_eot(Tokenizer(), messages)


def test_input_limit_checked_before_any_forward():
    with pytest.raises(ValueError, match="context budget"):
        cap.inspect_eot(Tokenizer(), MESSAGES, context_limit=4)


def test_raw_decode_does_not_pretty_print_spaces_around_quoted_words():
    class CleanupTokenizer(Tokenizer):
        def decode(self, ids, **kwargs):
            raw = super().decode(ids)
            return (
                raw.replace(" '", "'") if kwargs.get("clean_up_tokenization_spaces", True) else raw
            )

    messages = [
        dict(MESSAGES[0]),
        {"role": "assistant", "content": "The Spanish word 'oro' means 'story'."},
    ]
    tokenizer = CleanupTokenizer()
    receipt = cap.inspect_eot(tokenizer, messages)
    assert tokenizer.decode(receipt["content_token_ids"]) != messages[-1]["content"]
    assert (
        tokenizer.decode(receipt["content_token_ids"], clean_up_tokenization_spaces=False)
        == messages[-1]["content"]
    )


def metadata():
    return {
        "backend": "huggingface",
        "is_test_fixture": False,
        "model_id": cap.MODEL.model_id,
        "resolved_revision": cap.MODEL.revision,
        "dtype": cap.MODEL.dtype,
        "quantization": cap.MODEL.quantization,
        "attention_implementation": "sdpa",
        "capture_layers": cap.LAYERS,
        "hidden_size": cap.DIMENSION,
        "chat_template_sha256": cap.COORDINATES["chat_template_sha256"],
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("is_test_fixture", True),
        ("dtype", "float32"),
        ("capture_layers", [8]),
        ("resolved_revision", "other"),
        ("chat_template_sha256", "wrong"),
    ],
)
def test_contract_requires_real_declared_coordinates(field, value):
    source = metadata()
    source[field] = value
    with pytest.raises(ValueError, match="coordinates"):
        cap.feature_contract(source)


def test_eot_capture_calls_one_forward_with_four_correct_sites():
    called = []

    def rows(sequence, positions):
        called.append((sequence, positions))
        return {
            f"layer_{layer}_tokens": np.full((1, cap.DIMENSION), layer, dtype=np.float32)
            for layer in cap.LAYERS
        }

    backend = SimpleNamespace(
        settings=cap.MODEL,
        metadata=metadata(),
        tokenizer=Tokenizer(),
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096)),
        torch=SimpleNamespace(tensor=lambda value, **kwargs: value),
        input_device="fixture",
        _capture_token_rows=rows,
    )
    arrays, receipt = cap.capture_eot(backend, MESSAGES)
    assert len(called) == 1
    assert called[0][1] == [receipt["eot_position"]]
    assert receipt["model_forwards"] == 1
    assert len(arrays) == 4
    assert all(array.shape == (4096,) and array.dtype == np.float32 for array in arrays.values())
    assert cap.feature_contract(metadata())["hf_hidden_state_indices"]["20"] == 21
