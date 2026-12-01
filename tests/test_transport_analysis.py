"""Numerical transport checks with artificial features, no fitted research results."""

import copy
from itertools import product

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from latent_probes import transport_analysis as analysis
from latent_probes import transport_bank as design


def _fixture_rows():
    """Use the actual input roster; features/outcomes below are wholly synthetic."""
    root = design.ROOT / "data/belief_main/transport_v1/compiled_v1/bank.json"
    return list(design.iter_rows(design.load_bank(root)))


@pytest.fixture(scope="module")
def rows():
    return _fixture_rows()


@pytest.fixture(scope="module")
def artificial_inputs(rows):
    # Artificially encode the four labels directly; this is an algebra test,
    # explicitly not an activation capture or evidence about model information.
    bits = []
    for row in rows:
        state = row["state"]
        if row["condition"] == "asserted":
            bits.append([state["asserted"], 0, 0, 0])
        else:
            bits.append(
                [state["initial"], state["update"], state["first_receipt"] or 0, state["receipt"]]
            )
    features = 2 * np.asarray(bits, dtype=np.float64) - 1
    arrays = {"mean": np.zeros(4), "scale": np.ones(4)}
    for arm in (*analysis.ARMS, "Offset"):
        arrays[arm + "__coef"] = np.zeros((4, 4)) if arm == "A512" else 2 * np.eye(4)
        arrays[arm + "__intercept"] = np.zeros(4)
    arrays["Offset__B_offset"] = np.zeros(4)
    for value in arrays.values():
        value.flags.writeable = False
    with threadpool_limits(limits=4):
        scores = analysis.fixed_scores(rows, features, arrays)
    return features, arrays, scores


@pytest.fixture(scope="module")
def synthetic_result(rows, artificial_inputs):
    _, _, scores = artificial_inputs
    # Deliberately invalid/out-of-candidate strict answers remain incorrect,
    # independently of the available conditional YES/NO output comparator.
    output_margins = np.array([1.0 if r["gold"] else -1.0 for r in rows])
    with threadpool_limits(limits=4):
        return analysis.analyse_arrays(
            rows, scores, output_margins, np.zeros(len(rows), dtype=bool), model_key="llama"
        )


def test_full_roster_is_48_paired_contexts(rows):
    assert analysis.validate_rows(rows) == [f"transport_{i:02d}" for i in range(48)]


def test_fixed_scoring_recovers_artificial_factors_and_preserves_arrays(rows, artificial_inputs):
    features, arrays, scores = artificial_inputs
    original = {k: v.copy() for k, v in arrays.items()}
    assert set(scores) == {"A512", "Mixed512", "Ahalf256", "Offset_AB_only"}
    correction = np.array([r["condition"].startswith("correction_") for r in rows])
    expected = np.array([r["gold"] for r in rows])
    for arm in ("Mixed512", "Ahalf256"):
        assert np.array_equal(scores[arm]["verdicts"][correction], expected[correction])
        assert np.all(np.abs(scores[arm]["factor_margins"]) == 1)
    assert not np.any(scores["A512"]["verdicts"])
    assert not np.any(scores["A512"]["factor_predictions"])
    assert np.isin(features, (-1, 1)).all()
    for key in arrays:
        assert np.array_equal(arrays[key], original[key])


def test_offset_has_only_original_AB_and_never_invents_C(rows, artificial_inputs):
    features, arrays, scores = artificial_inputs
    offset = scores["Offset_AB_only"]
    assert len(offset["indices"]) == 9984
    assert {rows[i]["renderer"] for i in offset["indices"]} == {"A", "B"}
    changed = {key: value.copy() for key, value in arrays.items()}
    changed["Offset__B_offset"][:] = 3.0
    revised = analysis.fixed_scores(rows, features, changed)["Offset_AB_only"]
    for local, original in enumerate(offset["indices"]):
        expected_shift = 3.0 if rows[original]["renderer"] == "B" else 0.0
        assert np.array_equal(
            revised["factor_margins"][local] - offset["factor_margins"][local],
            np.repeat(expected_shift, 4),
        )


def test_primary_perfect_vs_constant_has_384_panels_not_independent_rows(synthetic_result):
    primary = synthetic_result["comparisons"]["C_Mixed_minus_A512"]
    assert primary["role"] == "primary"
    assert primary["contexts"] == 48
    assert primary["hard_quartets_per_condition"] == 384
    assert primary["left_accuracy"] == 1
    assert primary["right_accuracy"] == 0
    assert primary["difference"] == 1
    assert primary["conditional_percentile_interval_95"] == [1, 1]
    assert primary["bootstrap_seed"] == 20261129
    assert primary["bootstrap_draws"] == 10000
    assert len(primary["groups"]) == 48
    assert synthetic_result["comparisons"]["Mixed_C_minus_B"]["difference"] == 0
    for fmt in ("A", "B", "C"):
        hard = synthetic_result["arms"]["Mixed512"][fmt + "/correction_hard"]["aggregate"]
        assert hard["rows"] == 1536
        assert hard["quartets"] == hard["complete_quartets"] == 384
        for nuisance in ("world", "name_map"):
            assert hard["nuisance_pairs"][nuisance] == {
                "pairs": 768,
                "verdict_flips": 0,
                "both_correct": 768,
            }


def test_reports_pooled_factors_controls_and_strict_output_failures(synthetic_result):
    for arm in analysis.ARMS:
        assert len(synthetic_result["arms"][arm]) == 12
        assert len(synthetic_result["factor_diagnostics"][arm]) == 9
        for fmt, stratum in product(
            analysis.FORMATS, ("correction_all", "correction_easy", "correction_hard")
        ):
            factor = synthetic_result["factor_diagnostics"][arm][fmt + "/" + stratum]
            assert factor["aggregate"]["rows"] == (3072 if stratum == "correction_all" else 1536)
            assert len(factor["groups"]) == 48
        for fmt, condition in product(analysis.FORMATS, ("one_step", "asserted")):
            assert synthetic_result["arms"][arm][fmt + "/" + condition]["scope"] == (
                "out_of_training_construct_control"
            )
    assert not any(key.startswith("C/") for key in synthetic_result["arms"]["Offset_AB_only"])
    for entry in synthetic_result["output_baseline"].values():
        assert entry["conditional"]["row_accuracy"] == 1
        assert entry["strict_first_token"]["correct"] == 0
        assert entry["strict_first_token"]["accuracy"] == 0


def test_second_checkpoint_repeats_the_endpoint_without_claiming_second_primary(
    rows, artificial_inputs, synthetic_result
):
    _, _, scores = artificial_inputs
    margins = np.array([1.0 if row["gold"] else -1.0 for row in rows])
    with threadpool_limits(limits=4):
        secondary = analysis.analyse_arrays(
            rows, scores, margins, np.zeros(len(rows), dtype=bool), model_key="qwen"
        )
    result = secondary["comparisons"]["C_Mixed_minus_A512"]
    assert result["role"] == "named_secondary_checkpoint"
    primary = synthetic_result["comparisons"]["C_Mixed_minus_A512"]
    assert {k: v for k, v in result.items() if k != "role"} == {
        k: v for k, v in primary.items() if k != "role"
    }


def test_output_detail_keeps_vocab_ties_and_noncandidate_answers_on_full_denominator(
    rows, artificial_inputs
):
    _, _, scores = artificial_inputs
    measured = []
    for index, row in enumerate(rows):
        margin = 1.0 if row["gold"] else -1.0
        conditional_yes = 1 / (1 + np.exp(-margin))
        measured.append(
            {
                **row,
                "output_logits": {
                    "argmax_token_id": 9 if index == 0 else 7 if row["gold"] else 8,
                    "argmax_tie_count": 2 if index < 3 else 1,
                    "yes_logprob": float(np.log(0.25 * conditional_yes)),
                    "no_logprob": float(np.log(0.25 * (1 - conditional_yes))),
                },
            }
        )
    strict = np.ones(len(rows), dtype=bool)
    strict[0] = False
    with threadpool_limits(limits=4):
        result = analysis.analyse_arrays(
            measured,
            scores,
            np.array([1.0 if row["gold"] else -1.0 for row in rows]),
            strict,
            model_key="llama",
            answer_token_ids={"YES": 7, "NO": 8},
        )
    details = result["output_first_token_detail"]
    assert len(details) == 12
    assert details["A/correction_easy"]["full_vocab_argmax_ties"] == 3
    assert details["A/correction_easy"]["outside_candidate_first_tokens"] == 1
    assert details["A/correction_easy"]["candidate_first_token_rate"] == pytest.approx(1535 / 1536)
    for scope, values in details.items():
        assert values["mean_candidate_token_mass"] == pytest.approx(0.25)
        if scope != "A/correction_easy":
            assert values["full_vocab_argmax_ties"] == 0
            assert values["outside_candidate_first_tokens"] == 0
            assert values["candidate_first_token_rate"] == 1


def test_group_bootstrap_matches_independent_resampling_and_keeps_pairing():
    values = {
        f"transport_{i:02d}": {"left": (i % 9) / 8, "right": ((i * 3) % 9) / 8} for i in range(48)
    }
    result = analysis.context_contrast(values, "left", "right")
    deltas = np.array([v["left"] - v["right"] for v in values.values()])
    generator = np.random.Generator(np.random.PCG64(20261129))
    estimates = []
    for _ in range(10000):
        # One draw is an entire paired context, never a quartet or separate arm.
        selected = generator.integers(low=0, high=48, size=48)
        estimates.append(float(sum(deltas[j] for j in selected) / 48))
    assert result["difference"] == pytest.approx(float(sum(deltas) / 48))
    assert result["conditional_percentile_interval_95"] == pytest.approx(
        np.percentile(estimates, [2.5, 97.5]).tolist()
    )


@pytest.mark.parametrize("bad_value", [None, "", " "])
def test_rejects_missing_or_blank_record_identity(rows, bad_value):
    bad = list(rows)
    bad[0] = {**bad[0], "row_id": bad_value}
    with pytest.raises(ValueError):
        analysis.validate_rows(bad)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate_id",
        "duplicate_cell",
        "fit_split",
        "unknown_renderer",
        "wrong_group",
        "wrong_gold",
        "wrong_stratum",
        "boolean_factor",
        "extra_factor",
    ],
)
def test_rejects_incomplete_or_corrupted_crossed_rows(rows, mutation):
    bad = list(rows)
    if mutation == "missing":
        bad.pop()
    elif mutation == "duplicate_id":
        bad[0] = {**bad[0], "row_id": bad[1]["row_id"]}
    elif mutation == "duplicate_cell":
        bad[0] = {**bad[1], "row_id": bad[0]["row_id"]}
    else:
        bad[0] = copy.deepcopy(bad[0])
        if mutation == "fit_split":
            bad[0]["split"] = bad[0]["partition"] = "fit"
        elif mutation == "unknown_renderer":
            bad[0]["renderer"] = "D"
        elif mutation == "wrong_group":
            bad[0]["group_id"] = "old_group"
        elif mutation == "wrong_gold":
            bad[0]["gold"] = 1 - bad[0]["gold"]
        elif mutation == "wrong_stratum":
            bad[0]["condition"] = "correction_hard"
        elif mutation == "boolean_factor":
            bad[0]["state"]["initial"] = False
        else:
            bad[0]["state"]["future_goal"] = 1
    with pytest.raises(ValueError):
        analysis.validate_rows(bad)


@pytest.mark.parametrize("mutation", ["shape", "nonfinite", "bit", "fold", "roster", "arm"])
def test_rejects_malformed_scores_before_reporting(rows, artificial_inputs, mutation):
    _, _, original = artificial_inputs
    scores = {arm: dict(value) for arm, value in original.items()}
    target = scores["A512"]
    if mutation == "shape":
        target["factor_margins"] = target["factor_margins"][:, :3]
    elif mutation == "nonfinite":
        target["factor_margins"] = target["factor_margins"].copy()
        target["factor_margins"][0, 0] = np.nan
    elif mutation == "bit":
        target["factor_predictions"] = target["factor_predictions"].copy()
        target["factor_predictions"][0, 0] = 1
    elif mutation == "fold":
        target["verdicts"] = target["verdicts"].copy()
        target["verdicts"][0] = 1
    elif mutation == "roster":
        target["indices"] = target["indices"][::-1]
    else:
        scores["Invented_C_Offset"] = scores.pop("Offset_AB_only")
    with pytest.raises(ValueError):
        analysis.analyse_arrays(
            rows, scores, np.zeros(len(rows)), np.zeros(len(rows), dtype=bool), model_key="llama"
        )


@pytest.mark.parametrize("mutation", ["wrong_shape", "nonfinite", "integer_strict"])
def test_rejects_bad_output_comparators(rows, artificial_inputs, mutation):
    _, _, scores = artificial_inputs
    # Retain the real metric path: invalid comparator arrays must never produce
    # an apparently complete report, even when all supplied factor arrays agree.
    margins = np.zeros(len(rows))
    strict = np.zeros(len(rows), dtype=bool)
    if mutation == "wrong_shape":
        margins = margins[:-1]
    elif mutation == "nonfinite":
        margins[0] = np.inf
    else:
        strict = strict.astype(np.int64)
    with threadpool_limits(limits=4), pytest.raises(ValueError, match="output comparator"):
        analysis.analyse_arrays(rows, scores, margins, strict, model_key="llama")


@pytest.mark.parametrize("mutation", ["shape", "nan", "zero_scale"])
def test_frozen_map_rejects_invalid_artificial_features(rows, artificial_inputs, mutation):
    features, original, _ = artificial_inputs
    features = features.copy()
    arrays = {key: value.copy() for key, value in original.items()}
    if mutation == "shape":
        features = features[:, :3]
    elif mutation == "nan":
        features[0, 0] = np.nan
    else:
        arrays["scale"][0] = 0
    with pytest.raises(ValueError):
        analysis.fixed_scores(rows, features, arrays)


def test_uncertainty_rejects_missing_groups_or_nonquartet_context_rates():
    values = {f"transport_{i:02d}": {"left": 1.0, "right": 0.0} for i in range(48)}
    with pytest.raises(ValueError, match="48 paired"):
        analysis.context_contrast(dict(list(values.items())[:-1]), "left", "right")
    values["transport_00"]["left"] = 0.2
    with pytest.raises(ValueError, match="eight hard quartets"):
        analysis.context_contrast(values, "left", "right")
