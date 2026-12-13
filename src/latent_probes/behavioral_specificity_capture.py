"""Exact-token, score-free response capture and an output-likelihood control.

No probe is loaded here. Natural continuations are replayed from saved integer
IDs, including EOS in context; special response tokens are excluded from the
measured content rows and likelihood. A forced continuation is explicitly a
different, off-policy diagnostic.
"""

from __future__ import annotations

import inspect
import time

import numpy as np


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _tokens(value, name):
    _require(
        type(value) is list
        and bool(value)
        and all(type(token) is int and token >= 0 for token in value),
        f"{name} must contain nonempty nonnegative integer token IDs",
    )
    return value


def _check_backend(backend):
    _require(backend.settings.capture_layers == [8], "Frozen assay requires decoder block 8")
    dimension = backend.metadata.get("hidden_size")
    _require(type(dimension) is int and dimension > 0, "Invalid backend hidden dimension")
    return dimension


def _sequence(backend, generation):
    _require(isinstance(generation, dict), "Expected a saved generation object")
    prompt = _tokens(generation.get("prompt_token_ids"), "Prompt")
    response = _tokens(generation.get("generated_token_ids"), "Response")
    _require(
        len(prompt) <= backend.settings.max_input_tokens,
        "Prompt exceeds max_input_tokens; no truncation is permitted",
    )
    ids = prompt + response
    maximum = getattr(backend.model.config, "max_position_embeddings", None)
    _require(maximum is None or len(ids) <= maximum, "Sequence exceeds model context")
    vocabulary = getattr(backend.model.config, "vocab_size", None)
    _require(
        vocabulary is None or all(token < vocabulary for token in ids),
        "Token ID is outside model vocabulary",
    )
    specials = set(backend.tokenizer.all_special_ids)
    positions = [len(prompt) + i for i, token in enumerate(response) if token not in specials]
    _require(bool(positions), "Generated response has no non-special content tokens")
    tensor = backend.torch.tensor([ids], device=backend.input_device)
    return ids, positions, len(prompt) - 1, tensor


def _rows(backend, sequence, positions):
    dimension = _check_backend(backend)
    captured = backend._capture_token_rows(sequence, positions)
    _require(set(captured) == {"layer_8_tokens"}, "Unexpected captured layer inventory")
    rows = np.asarray(captured["layer_8_tokens"])
    _require(
        rows.shape == (len(positions), dimension)
        and rows.dtype == np.float32
        and np.isfinite(rows).all(),
        "Expected finite float32 activation rows with the declared hidden dimension",
    )
    return rows.copy()


def capture_natural(backend, generation):
    """Replay saved IDs once; capture prompt-last and response content together."""
    ids, positions, prompt_last, sequence = _sequence(backend, generation)
    start = time.perf_counter()
    rows = _rows(backend, sequence, [prompt_last, *positions])
    return {"prompt_last": rows[0], "response_tokens": rows[1:]}, {
        "mode": "natural_exact_id_replay",
        "selected_token_ids": [ids[position] for position in positions],
        "selected_token_positions": positions,
        "prompt_last_position": prompt_last,
        "n_content_tokens": len(positions),
        "n_context_tokens": len(ids),
        "elapsed_seconds": time.perf_counter() - start,
        "extra_forwards": 1,
        "mask": "all non-special generated IDs; exact saved sequence including terminal tokens",
    }


def capture_forced(backend, messages, response):
    """Wrap the existing exact-character-span diagnostic without changing it.

    The second forward captures the last prompt row. Its additional cost is
    explicit; this wrapper does not regenerate text or trim response words.
    """
    dimension = _check_backend(backend)
    start = time.perf_counter()
    features, record = backend.forced_token_activations(messages, response, trim_last_words=0)
    ids = _tokens(record.get("input_token_ids"), "Forced sequence")
    positions = record.get("selected_token_positions")
    _require(
        type(positions) is list
        and bool(positions)
        and all(type(position) is int and 0 < position < len(ids) for position in positions)
        and positions == list(range(positions[0], positions[-1] + 1)),
        "Invalid forced response positions",
    )
    selected = [ids[position] for position in positions]
    _require(selected == record.get("selected_token_ids"), "Forced IDs and positions differ")
    _require(
        not set(selected) & set(backend.tokenizer.all_special_ids),
        "Forced response content includes special tokens",
    )
    prefix = backend.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    _tokens(prefix, "Forced prompt")
    _require(
        len(prefix) == positions[0] and ids[: len(prefix)] == prefix,
        "Forced rendered dialogue does not preserve the exact native prompt prefix",
    )
    vocabulary = getattr(backend.model.config, "vocab_size", None)
    _require(
        vocabulary is None or all(token < vocabulary for token in ids),
        "Forced token ID is outside model vocabulary",
    )
    _require(set(features) == {"layer_8_tokens"}, "Unexpected forced captured layer inventory")
    rows = np.asarray(features["layer_8_tokens"])
    _require(
        rows.shape == (len(positions), dimension)
        and rows.dtype == np.float32
        and np.isfinite(rows).all(),
        "Invalid forced activation rows",
    )
    prompt_last = len(prefix) - 1
    _require(
        len(ids) <= backend.settings.max_input_tokens,
        "Forced dialogue exceeds max_input_tokens",
    )
    maximum = getattr(backend.model.config, "max_position_embeddings", None)
    _require(maximum is None or len(ids) <= maximum, "Forced dialogue exceeds model context")
    sequence = backend.torch.tensor([ids], device=backend.input_device)
    prompt = _rows(backend, sequence, [prompt_last])[0]
    return {"prompt_last": prompt, "response_tokens": rows.copy()}, {
        **record,
        "mode": "off_policy_forced_character_span",
        "prompt_last_position": prompt_last,
        "n_content_tokens": len(positions),
        "n_context_tokens": len(ids),
        "extra_forwards": 2,
        "elapsed_seconds": time.perf_counter() - start,
    }


def token_negative_log_likelihoods(logits, targets):
    """Stable float64 cross-entropy for already aligned next-token logits."""
    values = np.asarray(logits)
    labels = np.asarray(targets)
    _require(
        values.ndim == 2
        and values.shape[0] > 0
        and values.shape[1] > 0
        and np.issubdtype(values.dtype, np.number)
        and not np.issubdtype(values.dtype, np.complexfloating)
        and np.isfinite(values).all(),
        "Expected finite real nonempty logits matrix",
    )
    _require(
        labels.shape == (len(values),)
        and np.issubdtype(labels.dtype, np.integer)
        and np.all(labels >= 0)
        and np.all(labels < values.shape[1]),
        "Expected one integer vocabulary target per logit row",
    )
    values = values.astype(np.float64)
    maximum = values.max(axis=1)
    log_z = maximum + np.log(np.exp(values - maximum[:, None]).sum(axis=1))
    result = log_z - values[np.arange(len(labels)), labels]
    _require(np.isfinite(result).all() and np.all(result >= 0), "Invalid token NLL")
    return result


def response_nll(backend, generation):
    """Mean content-token NLL from a separate exact-ID language-model forward.

    At response position p, use logits at p-1. Terminal/special tokens remain in
    the full causal sequence but have no likelihood target. Request only needed
    logit positions when the model's explicit forward signature supports it.
    """
    ids, positions, _prompt_last, sequence = _sequence(backend, generation)
    prediction_positions = [position - 1 for position in positions]
    kwargs = {
        "input_ids": sequence,
        "attention_mask": backend.torch.ones_like(sequence),
        "use_cache": False,
        "return_dict": True,
    }
    supports_selection = "logits_to_keep" in inspect.signature(backend.model.forward).parameters
    if supports_selection:
        kwargs["logits_to_keep"] = backend.torch.tensor(
            prediction_positions, device=backend.input_device
        )
    start = time.perf_counter()
    with backend.torch.inference_mode():
        output = backend.model(**kwargs)
    logits = output.logits.detach().float().cpu().numpy()
    _require(logits.ndim == 3 and logits.shape[0] == 1, "Invalid language-model logits")
    if supports_selection:
        _require(logits.shape[1] == len(positions), "Model ignored selected logit positions")
        aligned = logits[0]
    else:
        _require(logits.shape[1] == len(ids), "Expected full sequence logits")
        aligned = logits[0, prediction_positions]
    losses = token_negative_log_likelihoods(aligned, [ids[position] for position in positions])
    return {
        "mean_nll": float(losses.mean()),
        "n_content_tokens": len(positions),
        "target_token_ids": [ids[position] for position in positions],
        "prediction_positions": prediction_positions,
        "selected_logits_supported": supports_selection,
        "extra_forwards": 1,
        "elapsed_seconds": time.perf_counter() - start,
        "mask": "next-token likelihood of non-special response IDs; original sequence retained",
    }
