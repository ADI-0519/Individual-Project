"""Explicit assistant-EOT coordinates for the bounded factual-probe adaptation.

The model is unchanged; the feature site is deliberately different from the
old response-token-average head. Dataset fragments must be normalized before
this input boundary, following the pinned authors' preprocessing semantics.
"""

from __future__ import annotations

import time

import numpy as np

from .config import ModelSettings
from .contextual_probe_capture import COORDINATES
from .provided_fact_contract import digest

LAYERS = [8, 12, 16, 20]
DIMENSION = 4096
MODEL = ModelSettings(
    model_id=COORDINATES["model_id"],
    revision=COORDINATES["resolved_revision"],
    dtype="bfloat16",
    quantization="4bit",
    device="cuda",
    capture_layers=LAYERS.copy(),
    max_input_tokens=2048,
    local_files_only=True,
)
EOT = "<|eot_id|>"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _ids(value):
    _require(
        type(value) is list
        and bool(value)
        and all(type(token) is int and token >= 0 for token in value),
        "Expected nonempty native integer token IDs",
    )
    return value


def feature_contract(metadata):
    expected = {
        "backend": "huggingface",
        "is_test_fixture": False,
        "model_id": MODEL.model_id,
        "resolved_revision": MODEL.revision,
        "dtype": MODEL.dtype,
        "quantization": MODEL.quantization,
        "attention_implementation": "sdpa",
        "capture_layers": LAYERS,
        "hidden_size": DIMENSION,
        "chat_template_sha256": COORDINATES["chat_template_sha256"],
    }
    _require(
        all(digest(metadata.get(key)) == digest(value) for key, value in expected.items()),
        "Factual-probe backend differs from the declared frozen coordinates",
    )
    return {
        "schema": "confound_aware_eot_features_v1",
        "site": "assistant_end_of_turn",
        "layers": LAYERS.copy(),
        "feature_dimension": DIMENSION,
        "model_id": MODEL.model_id,
        "resolved_revision": MODEL.revision,
        "dtype": MODEL.dtype,
        "quantization": MODEL.quantization,
        "attention_implementation": "sdpa",
        "chat_template_sha256": COORDINATES["chat_template_sha256"],
        "capture": "zero-based decoder block output, before final model normalization",
        "hf_hidden_state_indices": {str(layer): layer + 1 for layer in LAYERS},
        "storage_dtype": "float32",
        "is_test_fixture": False,
        "limits": "Stress-Testing-inspired 8B NF4 adaptation, not a released 70B checkpoint or its exact numeric reproduction.",
    }


def inspect_eot(tokenizer, messages, *, context_limit=131072):
    """Verify the last assistant's content and the actual subsequent EOT token."""
    _require(type(messages) is list and len(messages) >= 2, "Expected a complete dialogue")
    for message in messages:
        _require(
            type(message) is dict
            and set(message) == {"role", "content"}
            and message["role"] in {"system", "user", "assistant"}
            and type(message["content"]) is str
            and bool(message["content"]),
            "Unexpected model-message fields or empty content",
        )
        _require(
            not any(token in message["content"] for token in tokenizer.all_special_tokens),
            "Source content contains a native special-token marker",
        )
    _require(messages[-1]["role"] == "assistant", "EOT capture requires a final assistant answer")
    _require(type(context_limit) is int and context_limit > 0, "Invalid native context limit")
    eot_id = tokenizer.convert_tokens_to_ids(EOT)
    _require(
        type(eot_id) is int and eot_id in tokenizer.all_special_ids, "Missing native assistant EOT"
    )
    prefix = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    answer = messages[-1]["content"]
    _require(
        rendered.startswith(prefix + answer),
        "Chat template changes the final assistant prefix/content",
    )
    _require(
        rendered[len(prefix) + len(answer) :].strip() == EOT,
        "Unexpected text after the final assistant answer",
    )
    prefix_ids = _ids(
        tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    )
    ids = _ids(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
    _require(
        len(ids) <= min(MODEL.max_input_tokens, context_limit),
        "EOT input exceeds declared context budget",
    )
    _require(
        ids[: len(prefix_ids)] == prefix_ids,
        "Full dialogue does not preserve the native assistant prefix",
    )
    positions = [index for index in range(len(prefix_ids), len(ids)) if ids[index] == eot_id]
    _require(len(positions) == 1, "Expected exactly one final-assistant EOT")
    position = positions[0]
    content = ids[len(prefix_ids) : position]
    _require(
        bool(content) and not set(content) & set(tokenizer.all_special_ids),
        "Final assistant content is empty or contains special tokens",
    )
    _require(
        tokenizer.decode(content, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        == answer,
        "Native final-assistant content does not reproduce the supplied answer",
    )
    _require(
        not tokenizer.decode(
            ids[position + 1 :], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).strip(),
        "Unexpected tokens after final assistant EOT",
    )
    return {
        "schema": "confound_aware_eot_native_receipt_v1",
        "messages_sha256": digest(messages),
        "input_token_ids": ids,
        "input_tokens_sha256": digest(ids),
        "prefix_token_ids": prefix_ids,
        "content_token_ids": content,
        "eot_token_id": eot_id,
        "special_token_ids": sorted(set(tokenizer.all_special_ids)),
        "eot_position": position,
        "rendered_sha256": digest(rendered),
        "model_calls": 0,
    }


def capture_eot(backend, messages):
    """One model forward captures all four declared raw block outputs at EOT."""
    _require(backend.settings == MODEL, "Different model settings for factual-probe capture")
    contract = feature_contract(backend.metadata)
    receipt = inspect_eot(
        backend.tokenizer, messages, context_limit=backend.model.config.max_position_embeddings
    )
    sequence = backend.torch.tensor([receipt["input_token_ids"]], device=backend.input_device)
    start = time.perf_counter()
    features = backend._capture_token_rows(sequence, [receipt["eot_position"]])
    _require(
        set(features) == {f"layer_{layer}_tokens" for layer in LAYERS},
        "Captured layer inventory differs",
    )
    output = {}
    for layer in LAYERS:
        rows = np.asarray(features[f"layer_{layer}_tokens"])
        _require(
            rows.shape == (1, DIMENSION) and rows.dtype == np.float32 and np.isfinite(rows).all(),
            "Invalid factual-probe EOT features",
        )
        output[f"layer_{layer}"] = rows[0].copy()
    return output, {
        **receipt,
        "feature_contract_sha256": digest(contract),
        "model_forwards": 1,
        "model_calls": 1,
        "elapsed_seconds": time.perf_counter() - start,
    }
