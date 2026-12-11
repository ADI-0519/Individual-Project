"""Offline exact-ID/alignment checks; these fixtures are not model findings."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes.behavioral_specificity_capture import (
    capture_forced,
    capture_natural,
    response_nll,
    token_negative_log_likelihoods,
)


class FakeTensor:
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


class TinyModel:
    def __init__(self):
        self.config = SimpleNamespace(max_position_embeddings=30, vocab_size=8)
        self.calls = []

    def forward(self, input_ids, attention_mask, use_cache, return_dict, logits_to_keep):
        self.calls.append(
            (input_ids.copy(), logits_to_keep.copy(), attention_mask.copy(), use_cache, return_dict)
        )
        logits = np.asarray(
            [np.arange(8, dtype=np.float64) * (position + 1) for position in logits_to_keep]
        )
        return SimpleNamespace(logits=FakeTensor(logits[None]))

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


class FullLogitsModel(TinyModel):
    def forward(self, input_ids, attention_mask, use_cache, return_dict):
        positions = np.arange(input_ids.shape[1])
        return super().forward(input_ids, attention_mask, use_cache, return_dict, positions)


class TinyBackend:
    def __init__(self):
        self.settings = SimpleNamespace(capture_layers=[8], max_input_tokens=20)
        self.metadata = {"hidden_size": 3}
        self.tokenizer = SimpleNamespace(
            all_special_ids=[0, 1],
            apply_chat_template=lambda messages, tokenize, add_generation_prompt: [2, 3],
        )
        self.model = TinyModel()
        self.input_device = "cpu"
        self.torch = SimpleNamespace(
            tensor=lambda values, device: np.asarray(values),
            ones_like=np.ones_like,
            inference_mode=nullcontext,
        )
        self.capture_calls = []

    def _capture_token_rows(self, sequence, positions):
        self.capture_calls.append((sequence.copy(), positions.copy()))
        values = np.asarray([[10 * position + i for i in range(3)] for position in positions])
        return {"layer_8_tokens": values.astype(np.float32)}

    def forced_token_activations(self, messages, response, trim_last_words):
        assert messages == [{"role": "user", "content": "fact"}]
        assert response == "answer" and trim_last_words == 0
        return {"layer_8_tokens": np.asarray([[20, 21, 22], [30, 31, 32]], dtype=np.float32)}, {
            "input_token_ids": [2, 3, 4, 5, 0],
            "selected_token_positions": [2, 3],
            "selected_token_ids": [4, 5],
            "character_span": [10, 16],
        }


def generation():
    return {"prompt_token_ids": [2, 3], "generated_token_ids": [4, 5, 1, 6, 0]}


def test_exact_natural_replay_keeps_special_context_and_excludes_special_rows():
    backend = TinyBackend()
    features, details = capture_natural(backend, generation())
    sequence, positions = backend.capture_calls[0]
    assert sequence.tolist() == [[2, 3, 4, 5, 1, 6, 0]]
    assert positions == [1, 2, 3, 5]
    np.testing.assert_array_equal(features["prompt_last"], [10, 11, 12])
    np.testing.assert_array_equal(
        features["response_tokens"], [[20, 21, 22], [30, 31, 32], [50, 51, 52]]
    )
    assert features["response_tokens"].dtype == np.float32
    assert details["selected_token_ids"] == [4, 5, 6]
    assert details["selected_token_positions"] == [2, 3, 5]
    assert details["extra_forwards"] == 1
    assert details["n_content_tokens"] == 3
    assert not backend.model.calls


@pytest.mark.parametrize("ids", [[], [True], [-1], [2.0], "2", [8]])
def test_natural_rejects_invalid_token_ids(ids):
    source = generation()
    source["generated_token_ids"] = ids
    with pytest.raises(ValueError):
        capture_natural(TinyBackend(), source)


def test_natural_rejects_missing_content_and_lengths():
    backend = TinyBackend()
    with pytest.raises(ValueError, match="non-special"):
        capture_natural(backend, {**generation(), "generated_token_ids": [0, 1]})
    backend.settings.max_input_tokens = 1
    with pytest.raises(ValueError, match="max_input_tokens"):
        capture_natural(backend, generation())
    backend.settings.max_input_tokens = 20
    backend.model.config.max_position_embeddings = 6
    with pytest.raises(ValueError, match="model context"):
        capture_natural(backend, generation())


@pytest.mark.parametrize("failure", ["layer", "dtype", "shape", "nonfinite"])
def test_natural_rejects_invalid_capture(failure):
    backend = TinyBackend()
    values = np.ones((4, 3), dtype=np.float32)
    if failure == "dtype":
        values = values.astype(np.float64)
    if failure == "shape":
        values = values[:, :2]
    if failure == "nonfinite":
        values[0, 0] = np.nan
    backend._capture_token_rows = lambda _seq, _positions: {
        "wrong_layer" if failure == "layer" else "layer_8_tokens": values
    }
    with pytest.raises(ValueError):
        capture_natural(backend, generation())


def test_natural_rejects_wrong_capture_block():
    backend = TinyBackend()
    backend.settings.capture_layers = [16]
    with pytest.raises(ValueError, match="block 8"):
        capture_natural(backend, generation())


def test_forced_preserves_existing_mask_and_accounts_second_forward():
    backend = TinyBackend()
    features, details = capture_forced(backend, [{"role": "user", "content": "fact"}], "answer")
    assert details["mode"] == "off_policy_forced_character_span"
    assert details["extra_forwards"] == 2
    assert details["prompt_last_position"] == 1
    assert backend.capture_calls[0][0].tolist() == [[2, 3, 4, 5, 0]]
    assert backend.capture_calls[0][1] == [1]
    np.testing.assert_array_equal(features["prompt_last"], [10, 11, 12])
    np.testing.assert_array_equal(features["response_tokens"], [[20, 21, 22], [30, 31, 32]])


def test_forced_rejects_template_boundary_or_native_prefix_changes():
    backend = TinyBackend()
    backend.tokenizer.apply_chat_template = lambda *args, **kwargs: [2, 7]
    with pytest.raises(ValueError, match="native prompt prefix"):
        capture_forced(backend, [{"role": "user", "content": "fact"}], "answer")


def test_nll_cross_entropy_is_stable_and_hand_calculated():
    logits = [[1000, 1000], [1001, 1000], [-1000, -1001]]
    values = token_negative_log_likelihoods(logits, [0, 1, 0])
    expected = [np.log(2), np.log1p(np.exp(1)), np.log1p(np.exp(-1))]
    np.testing.assert_allclose(values, expected, atol=1e-12)


@pytest.mark.parametrize(
    ("logits", "targets"),
    [
        ([], []),
        ([[np.nan]], [0]),
        ([[1, 2]], [True]),
        ([[1, 2]], [2]),
        ([[1, 2]], [-1]),
        ([[1, 2]], [0.0]),
        ([[1 + 2j]], [0]),
    ],
)
def test_nll_rejects_invalid_logits_and_targets(logits, targets):
    with pytest.raises(ValueError):
        token_negative_log_likelihoods(logits, targets)


@pytest.mark.parametrize("model_type", [TinyModel, FullLogitsModel])
def test_response_nll_predicts_each_content_id_from_preceding_position(model_type):
    backend = TinyBackend()
    backend.model = model_type()
    result = response_nll(backend, generation())
    expected_logits = np.asarray([np.arange(8) * scale for scale in [2, 3, 5]])
    expected = token_negative_log_likelihoods(expected_logits, [4, 5, 6]).mean()
    assert result["mean_nll"] == pytest.approx(expected)
    assert result["prediction_positions"] == [1, 2, 4]
    assert result["target_token_ids"] == [4, 5, 6]
    assert result["selected_logits_supported"] is (model_type is TinyModel)
    assert result["extra_forwards"] == 1
    assert len(backend.model.calls) == 1
    assert backend.model.calls[0][0].tolist() == [[2, 3, 4, 5, 1, 6, 0]]
    assert backend.model.calls[0][3:] == (False, True)
    assert not backend.capture_calls


def test_nll_rejects_model_ignoring_requested_positions():
    backend = TinyBackend()
    backend.model.forward = (
        lambda input_ids, attention_mask, use_cache, return_dict, logits_to_keep: SimpleNamespace(
            logits=FakeTensor(np.zeros((1, 7, 8)))
        )
    )
    with pytest.raises(ValueError, match="ignored selected"):
        response_nll(backend, generation())
