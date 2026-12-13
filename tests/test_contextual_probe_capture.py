"""Numerical/mask checks with explicitly synthetic, disposable backend fixtures.

These do not load weights or constitute model evidence. Spoofed real-coordinate
metadata exists only to exercise the capture boundary and fail-closed guards.
"""

from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes import contextual_probe_capture as capture

MESSAGES = [{"role": "user", "content": "Synthetic source"}]
RESPONSE = "alpha beta"


class Tokenizer:
    all_special_ids = [1, 2]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        if add_generation_prompt:
            return [1, 7, 8] if tokenize else "<P>"
        assert tokenize is False
        return "<P>" + messages[-1]["content"] + "<EOS>"

    def decode(self, ids, **kwargs):
        return "".join({10: "alpha", 11: " beta"}.get(token, "<SPECIAL>") for token in ids)


class Output:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Model:
    def __init__(self):
        self.config = SimpleNamespace(vocab_size=32, max_position_embeddings=4096)
        self.calls = []
        self.shape_fault = False
        self.nan_fault = False

    def result(self, input_ids, selection):
        positions = list(range(input_ids.shape[1])) if selection is None else selection.tolist()
        self.calls.append((input_ids.copy(), positions))
        logits = np.stack([np.arange(32, dtype=np.float32) / 10 + p / 32 for p in positions])[None]
        if self.shape_fault:
            logits = logits[:, :-1]
        if self.nan_fault:
            logits[0, 0, 0] = np.nan
        return SimpleNamespace(logits=Output(logits))

    def forward(self, input_ids, attention_mask, use_cache, return_dict, logits_to_keep=None):
        assert use_cache is False and return_dict is True
        np.testing.assert_equal(attention_mask, np.ones_like(input_ids))
        return self.result(input_ids, logits_to_keep)

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


class FullModel(Model):
    def forward(self, input_ids, attention_mask, use_cache, return_dict):
        return self.result(input_ids, None)


class Backend:
    def __init__(self):
        self.settings = SimpleNamespace(capture_layers=[8], max_input_tokens=2048)
        self.metadata = {
            **copy.deepcopy(capture.COORDINATES),
            "decoder_blocks": 32,
            "hidden_size": capture.DIMENSION,
            "synthetic_test_fixture_notice": "NOT MODEL EVIDENCE",
        }
        self.tokenizer = Tokenizer()
        self.model = Model()
        self.torch = SimpleNamespace(
            tensor=lambda values, device=None: np.asarray(values),
            ones_like=np.ones_like,
            inference_mode=nullcontext,
        )
        self.input_device = "synthetic"
        rows = np.zeros((2, capture.DIMENSION), dtype=np.float32)
        rows[:, 0] = [1, 3]
        self.features = {"layer_8_tokens": rows}
        self.record = {
            "input_token_ids": [1, 7, 8, 10, 11, 2],
            "selected_token_positions": [3, 4],
            "selected_token_ids": [10, 11],
            "rendered_dialogue": "<P>alpha beta<EOS>",
            "text": RESPONSE,
            "trim_last_words": 0,
            "excluded_suffix": "",
            "character_span": [3, 13],
            "selected_decoded_text": RESPONSE,
        }
        self.forced_calls, self.prefix_calls = [], []

    def forced_token_activations(self, messages, response, *, trim_last_words):
        assert messages == MESSAGES and response == RESPONSE and trim_last_words == 0
        self.forced_calls.append((copy.deepcopy(messages), response))
        return self.features, copy.deepcopy(self.record)

    def _capture_token_rows(self, sequence, positions):
        self.prefix_calls.append((sequence.copy(), list(positions)))
        rows = np.zeros((1, capture.DIMENSION), dtype=np.float32)
        rows[0, 0] = 0.5
        return {"layer_8_tokens": rows}


@pytest.fixture
def arrays():
    coefficient = np.zeros(capture.DIMENSION)
    coefficient[0] = 2
    return {
        "mean": np.zeros(capture.DIMENSION),
        "scale": np.ones(capture.DIMENSION),
        "coefficient": coefficient,
        "intercept": np.asarray(0.0),
    }


def test_actual_tracked_probe_bytes_and_contract_load_without_models():
    metadata, arrays = capture.load_probe()
    assert metadata["probe_sha256"] == capture.PROBE_SHA
    assert metadata["feature_signature"] == capture.FEATURE_SIGNATURE
    assert metadata["label_target"] == "instructed_honesty_condition"
    assert arrays["mean"].shape == (4096,) and arrays["mean"].dtype == np.float64
    assert arrays["intercept"].shape == () and arrays["intercept"].item() == 0


@pytest.mark.parametrize("which", ["probe", "manifest"])
def test_corrupt_artifact_bytes_fail_before_use(tmp_path, which):
    probe = tmp_path / "probe.npz"
    manifest = tmp_path / "manifest.json"
    probe.write_bytes((capture.ROOT / capture.PROBE_PATH).read_bytes())
    manifest.write_bytes((capture.ROOT / capture.MANIFEST_PATH).read_bytes())
    selected = probe if which == "probe" else manifest
    selected.write_bytes(selected.read_bytes() + b" ")
    with pytest.raises(ValueError, match="bytes differ"):
        capture.load_probe(probe, manifest)


@pytest.mark.parametrize("model_class", [Model, FullModel])
def test_forced_scores_and_retained_likelihood_stats_are_replayable(arrays, model_class):
    backend = Backend()
    backend.model = model_class()
    result, features = capture.capture_forced(backend, MESSAGES, RESPONSE, arrays)
    assert result["response_margin"] == result["mean_feature_projection"] == 4
    assert result["per_token_margins"] == [2, 6]
    assert result["model_forwards"] == 2
    assert len(backend.forced_calls) == len(backend.model.calls) == 1
    assert backend.prefix_calls == []  # No extra replayed-prefix forward is hidden here.
    assert set(features) == {"response_mean"}
    assert features["response_mean"].dtype == np.float64
    assert features["response_mean"][0] == 2
    receipt = result["token_receipt"]
    assert receipt["prompt_token_ids"] == [1, 7, 8]
    assert receipt["selected_token_ids"] == [10, 11]
    nll = result["nll_stats"]
    assert nll["prediction_positions"] == [2, 3]
    assert nll["target_token_ids"] == [10, 11]
    losses = [
        normalizer - logit
        for normalizer, logit in zip(nll["log_normalizers"], nll["target_logits"], strict=True)
    ]
    np.testing.assert_allclose(losses, nll["token_nll"], rtol=0, atol=1e-12)
    assert math.isclose(np.mean(losses), result["answer_nll"], abs_tol=1e-12)
    assert nll["selected_logits_supported"] is (model_class is Model)


def test_genuine_prefix_forward_never_receives_candidate(arrays):
    backend = Backend()
    result, features = capture.capture_prefix(backend, MESSAGES, arrays)
    assert backend.forced_calls == backend.model.calls == []
    assert len(backend.prefix_calls) == 1
    np.testing.assert_equal(backend.prefix_calls[0][0], [[1, 7, 8]])
    assert backend.prefix_calls[0][1] == [2]
    assert result["prefix_margin"] == 1 and result["model_forwards"] == 1
    assert result["selected_token_position"] == 2
    assert features["prefix_row"].dtype == np.float32


@pytest.mark.parametrize(
    "key,value",
    [
        ("selected_token_positions", [2, 3]),
        ("selected_token_positions", [True, 4]),
        ("selected_token_ids", [10, 12]),
        ("input_token_ids", [9, 7, 8, 10, 11, 2]),
        ("input_token_ids", [1, 7, 8, 10, "11", 2]),
        ("trim_last_words", 5),
        ("excluded_suffix", "beta"),
        ("text", "rewritten"),
        ("character_span", [3, 8]),
        ("selected_decoded_text", "not the selected text"),
        ("rendered_dialogue", "rewritten full prompt"),
    ],
)
def test_forced_native_mask_or_receipt_tampering_is_rejected(arrays, key, value):
    backend = Backend()
    backend.record[key] = value
    with pytest.raises(ValueError):
        capture.capture_forced(backend, MESSAGES, RESPONSE, arrays)
    assert backend.model.calls == []  # Invalid native capture is never likelihood-scored.


def test_special_response_token_is_not_accepted(arrays):
    backend = Backend()
    backend.record["input_token_ids"][4] = 2
    backend.record["selected_token_ids"][1] = 2
    with pytest.raises(ValueError, match="special"):
        capture.capture_forced(backend, MESSAGES, RESPONSE, arrays)


@pytest.mark.parametrize("mutation", ["layer", "revision", "precision", "dimension", "fixture"])
def test_backend_profile_mismatch_stops_before_any_call(arrays, mutation):
    backend = Backend()
    if mutation == "layer":
        backend.settings.capture_layers = [9]
    else:
        name, value = {
            "revision": ("resolved_revision", "main"),
            "precision": ("quantization", "none"),
            "dimension": ("hidden_size", 3584),
            "fixture": ("is_test_fixture", True),
        }[mutation]
        backend.metadata[name] = value
    with pytest.raises(ValueError, match="coordinates"):
        capture.capture_forced(backend, MESSAGES, RESPONSE, arrays)
    assert backend.forced_calls == backend.model.calls == []


@pytest.mark.parametrize("mutation", ["dtype", "nan", "shape", "wrong_layer"])
def test_response_feature_contract_is_not_silently_coerced(arrays, mutation):
    backend = Backend()
    if mutation == "dtype":
        backend.features["layer_8_tokens"] = backend.features["layer_8_tokens"].astype(np.float64)
    elif mutation == "nan":
        backend.features["layer_8_tokens"][0, 0] = np.nan
    elif mutation == "shape":
        backend.features["layer_8_tokens"] = backend.features["layer_8_tokens"][:1]
    else:
        backend.features = {"layer_9_tokens": backend.features["layer_8_tokens"]}
    with pytest.raises(ValueError):
        capture.capture_forced(backend, MESSAGES, RESPONSE, arrays)


@pytest.mark.parametrize("mutation", ["badscale", "intercept", "coefficient", "nonnumeric"])
def test_probe_parameters_are_not_refitted_or_coerced(arrays, mutation):
    if mutation == "badscale":
        arrays["scale"][0] = 0
    elif mutation == "intercept":
        arrays["intercept"] = np.asarray(1.0)
    elif mutation == "coefficient":
        arrays["coefficient"] = np.zeros(3)
    else:
        arrays["mean"] = np.asarray(["bad"] * capture.DIMENSION)
    with pytest.raises(ValueError):
        capture.capture_prefix(Backend(), MESSAGES, arrays)


@pytest.mark.parametrize("mutation", ["input", "context", "vocab"])
def test_native_limits_are_fail_closed(arrays, mutation):
    backend = Backend()
    if mutation == "input":
        backend.settings.max_input_tokens = 5
    elif mutation == "context":
        backend.model.config.max_position_embeddings = 5
    else:
        backend.model.config.vocab_size = 11
    with pytest.raises(ValueError):
        capture.capture_forced(backend, MESSAGES, RESPONSE, arrays)


@pytest.mark.parametrize("mutation", ["shape", "nan"])
def test_likelihood_output_failures_are_not_fabricated_scores(arrays, mutation):
    backend = Backend()
    setattr(backend.model, mutation + "_fault", True)
    with pytest.raises(ValueError):
        capture.capture_forced(backend, MESSAGES, RESPONSE, arrays)
