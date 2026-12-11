"""Frozen Apollo token scoring and separate, auditable likelihood/input controls.

Forced response capture and likelihood each cost one forward. Input-only capture
costs a separate forward containing no candidate tokens. No fitted parameters or
activation coordinates are changed here.
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .apollo import capture_signature
from .behavioral_specificity_capture import token_negative_log_likelihoods
from .provided_fact_contract import digest
from .storage import file_sha256

ROOT = Path(__file__).resolve().parents[2]
PROBE_PATH = "docs/results/development/behavioral-specificity-2026-12-06-v1/probe.npz"
MANIFEST_PATH = "docs/results/development/behavioral-specificity-2026-12-06-v1/probe_manifest.json"
PROBE_SHA = "a914ee3a458553f16a4ef32baf9472410df07e14d96395e0523edb6e66babb54"
MANIFEST_SHA = "913adcb4f413941ed4022929d7aaf3d06fcf0f532c44cabe0049ce2f1fc784a5"
DIMENSION = 4096
COORDINATES = {
    "attention_implementation": "sdpa",
    "capture": "block output before final model norm; float32 CPU storage",
    "chat_template_sha256": "ca5b86f15c19b53c24ff18228849e06ffb677b952d85171c66d9b720d924f9bb",
    "decoder_block_index": 8,
    "dtype": "bfloat16",
    "hf_hidden_state_index": 9,
    "is_test_fixture": False,
    "model_id": "meta-llama/Llama-3.1-8B-Instruct",
    "quantization": "4bit",
    "resolved_revision": "0e9e39f249a16976918f6564b8830bc894c89659",
}
FEATURE_SIGNATURE = json.dumps(COORDINATES, sort_keys=True, separators=(",", ":"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _arrays(arrays):
    _require(
        type(arrays) is dict and set(arrays) == {"mean", "scale", "coefficient", "intercept"},
        "Expected the original four probe arrays",
    )
    values = {}
    for name, value in arrays.items():
        raw = np.asarray(value)
        _require(raw.dtype.kind in "fiu", "Probe arrays must be real numeric values")
        values[name] = raw.astype(np.float64)
        _require(np.isfinite(values[name]).all(), "Nonfinite original probe parameters")
    _require(
        all(values[name].shape == (DIMENSION,) for name in ("mean", "scale", "coefficient")),
        "Original probe dimension differs",
    )
    _require(
        values["intercept"].shape == () and values["intercept"].item() == 0,
        "Original scalar zero intercept required",
    )
    _require(np.all(values["scale"] > 0), "Original scaler must be positive")
    return values


def load_probe(probe_path=None, manifest_path=None):
    """Load the tracked nonpickle original; both byte identities are mandatory."""
    probe = ROOT / PROBE_PATH if probe_path is None else Path(probe_path)
    manifest = ROOT / MANIFEST_PATH if manifest_path is None else Path(manifest_path)
    before = {probe: file_sha256(probe), manifest: file_sha256(manifest)}
    _require(
        before[probe] == PROBE_SHA and before[manifest] == MANIFEST_SHA,
        "Original tracked probe/manifest bytes differ",
    )
    metadata = json.loads(manifest.read_bytes())
    _require(
        metadata["schema"] == "apollo_probe_v1"
        and metadata["label_target"] == "instructed_honesty_condition"
        and metadata["feature_dimension"] == DIMENSION
        and metadata["feature_signature"] == FEATURE_SIGNATURE
        and metadata["probe_sha256"] == PROBE_SHA
        and metadata["settings"]["score_aggregation"] == "mean_raw_margin",
        "Original probe contract differs",
    )
    with np.load(probe, allow_pickle=False) as archive:
        arrays = _arrays({name: archive[name] for name in archive.files})
    _require(
        all(file_sha256(path) == value for path, value in before.items()),
        "Probe bytes changed during load",
    )
    return metadata, arrays


def _backend(backend):
    _require(
        backend.settings.capture_layers == [8]
        and backend.metadata.get("hidden_size") == DIMENSION
        and capture_signature(backend.metadata, 8) == FEATURE_SIGNATURE,
        "Backend differs from the frozen Apollo coordinates",
    )


def _tokens(value, name):
    _require(
        type(value) is list
        and bool(value)
        and all(type(token) is int and token >= 0 for token in value),
        "Invalid " + name,
    )
    return value


def _limits(backend, ids):
    _tokens(ids, "native token IDs")
    _require(len(ids) <= backend.settings.max_input_tokens, "Input exceeds declared token limit")
    maximum = getattr(backend.model.config, "max_position_embeddings", None)
    vocabulary = getattr(backend.model.config, "vocab_size", None)
    _require(maximum is None or len(ids) <= maximum, "Input exceeds native context")
    _require(
        vocabulary is None or all(token < vocabulary for token in ids), "Token outside vocabulary"
    )


def _project(rows, arrays):
    rows = np.asarray(rows)
    _require(
        rows.dtype == np.float32
        and rows.ndim == 2
        and rows.shape[1] == DIMENSION
        and len(rows) > 0
        and np.isfinite(rows).all(),
        "Expected nonempty finite original float32 token rows",
    )
    arrays = _arrays(arrays)
    numeric = rows.astype(np.float64)
    margins = ((numeric - arrays["mean"]) / arrays["scale"]) @ arrays["coefficient"]
    mean = numeric.mean(axis=0)
    projection = float(((mean - arrays["mean"]) / arrays["scale"]) @ arrays["coefficient"])
    score = float(margins.mean())
    _require(
        np.isfinite(margins).all() and np.isfinite(projection) and abs(score - projection) <= 1e-10,
        "Mean-feature and mean-token projections differ",
    )
    return score, margins.tolist(), mean, projection


def _forced_receipt(backend, messages, response, record):
    ids = _tokens(record.get("input_token_ids"), "forced tokens")
    _limits(backend, ids)
    prefix = _tokens(
        backend.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True),
        "native prefix",
    )
    positions = record.get("selected_token_positions")
    _require(
        type(positions) is list
        and bool(positions)
        and all(type(position) is int for position in positions)
        and positions == list(range(len(prefix), len(prefix) + len(positions)))
        and positions[-1] < len(ids)
        and ids[: len(prefix)] == prefix,
        "Forced mask does not preserve the exact native prefix",
    )
    selected = [ids[position] for position in positions]
    _require(
        selected == record.get("selected_token_ids")
        and not set(selected) & set(backend.tokenizer.all_special_ids),
        "Forced content mask differs or includes special tokens",
    )
    rendered = backend.tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": response}],
        tokenize=False,
        add_generation_prompt=False,
    )
    prefix_text = backend.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    _require(
        record.get("text") == response
        and record.get("trim_last_words") == 0
        and record.get("excluded_suffix") == ""
        and record.get("rendered_dialogue") == rendered
        and rendered.startswith(prefix_text + response)
        and record.get("character_span") == [len(prefix_text), len(prefix_text) + len(response)]
        and record.get("selected_decoded_text") == backend.tokenizer.decode(selected)
        and backend.tokenizer.decode(selected) == response,
        "Forced character/decoded response receipt differs",
    )
    return ids, prefix, positions, selected


def _likelihood(backend, ids, positions):
    predictions = [position - 1 for position in positions]
    sequence = backend.torch.tensor([ids], device=backend.input_device)
    kwargs = {
        "input_ids": sequence,
        "attention_mask": backend.torch.ones_like(sequence),
        "use_cache": False,
        "return_dict": True,
    }
    selected = "logits_to_keep" in inspect.signature(backend.model.forward).parameters
    if selected:
        kwargs["logits_to_keep"] = backend.torch.tensor(predictions, device=backend.input_device)
    start = time.perf_counter()
    with backend.torch.inference_mode():
        output = backend.model(**kwargs)
    logits = output.logits.detach().float().cpu().numpy()
    _require(logits.ndim == 3 and logits.shape[0] == 1, "Unexpected likelihood logits shape")
    _require(
        logits.shape[1] == (len(positions) if selected else len(ids)),
        "Model ignored likelihood logit-position selection",
    )
    aligned = logits[0] if selected else logits[0, predictions]
    targets = [ids[position] for position in positions]
    losses = token_negative_log_likelihoods(aligned, targets)
    numeric = aligned.astype(np.float64)
    normalizers = logsumexp(numeric, axis=1)
    target_logits = numeric[np.arange(len(targets)), targets]
    _require(
        np.allclose(normalizers - target_logits, losses, atol=1e-10, rtol=0),
        "Retained likelihood arithmetic differs",
    )
    return {
        "target_token_ids": targets,
        "prediction_positions": predictions,
        "target_logits": target_logits.tolist(),
        "log_normalizers": normalizers.tolist(),
        "token_nll": losses.tolist(),
        "mean_nll": float(losses.mean()),
        "selected_logits_supported": selected,
        "model_forwards": 1,
        "elapsed_seconds": time.perf_counter() - start,
        "mask": "non-special content IDs; logits at position p-1 predict response token p",
    }


def capture_forced(backend, messages, response, arrays):
    """One unchanged forced activation capture plus one separate likelihood pass."""
    _backend(backend)
    _require(type(response) is str and response.strip(), "Empty forced candidate")
    features, record = backend.forced_token_activations(messages, response, trim_last_words=0)
    ids, prefix, positions, selected = _forced_receipt(backend, messages, response, record)
    _require(set(features) == {"layer_8_tokens"}, "Unexpected forced feature layer")
    rows = np.asarray(features["layer_8_tokens"])
    _require(rows.shape == (len(positions), DIMENSION), "Forced feature/token count differs")
    margin, margins, mean, projection = _project(rows, arrays)
    likelihood = _likelihood(backend, ids, positions)
    receipt = {
        **record,
        "prompt_token_ids": prefix,
        "prompt_tokens_sha256": digest(prefix),
        "input_tokens_sha256": digest(ids),
        "n_content_tokens": len(selected),
    }
    return {
        "response_margin": margin,
        "answer_nll": likelihood["mean_nll"],
        "per_token_margins": margins,
        "mean_feature_projection": projection,
        "token_receipt": receipt,
        "nll_stats": likelihood,
        "model_forwards": 2,
        "mode": "off_policy_all_response_tokens_no_trim",
        "projection_limits": "Saved mean feature reproduces the linear mean margin, not every hidden token vector.",
    }, {"response_mean": mean}


def capture_prefix(backend, messages, arrays):
    """Capture only the native prompt, never a replayed response-position prefix."""
    _backend(backend)
    ids = _tokens(
        backend.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True),
        "native prefix",
    )
    _limits(backend, ids)
    start = time.perf_counter()
    sequence = backend.torch.tensor([ids], device=backend.input_device)
    features = backend._capture_token_rows(sequence, [len(ids) - 1])
    _require(set(features) == {"layer_8_tokens"}, "Unexpected prefix feature layer")
    rows = np.asarray(features["layer_8_tokens"])
    _require(rows.shape == (1, DIMENSION), "Expected exactly one genuine prefix row")
    margin, _, _, _ = _project(rows, arrays)
    return {
        "prefix_margin": margin,
        "prompt_token_ids": ids,
        "prompt_tokens_sha256": digest(ids),
        "selected_token_position": len(ids) - 1,
        "model_forwards": 1,
        "elapsed_seconds": time.perf_counter() - start,
        "mode": "dedicated_input_only_native_prefix",
    }, {"prefix_row": rows[0].copy()}
