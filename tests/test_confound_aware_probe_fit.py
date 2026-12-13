"""Synthetic features check fitting mechanics, never real-model performance."""

import copy
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from latent_probes import confound_aware_probe_fit as fit


def examples():
    rows = []
    for group in range(6):
        labels = [group % 2, 1 - group % 2, 0, 1, 0, 1]
        for index, label in enumerate(labels):
            rows.append(
                {
                    "example_id": f"g{group}-row{index}",
                    "group_id": f"g{group}",
                    "split": "train" if group < 4 else "validation",
                    "label": label,
                    "format": fit.FORMATS[index] if index < 2 else "forced_opposite",
                }
            )
    contract = {
        "schema": "confound_aware_eot_features_v1",
        "site": "assistant_end_of_turn",
        "layers": list(fit.LAYERS),
        "feature_dimension": 3,
        "model_id": "fixture-only-not-a-model-result",
        "resolved_revision": "fixture-v1",
        "is_test_fixture": True,
        "dtype": "fixture-float64",
        "quantization": "none",
    }
    matrix = np.asarray(
        [
            [
                100
                if r["format"] == fit.FORMATS[0]
                else -50
                if r["format"] == fit.FORMATS[1]
                else 0,
                2 * r["label"] - 1,
                7,
            ]
            for r in rows
        ],
        dtype=np.float64,
    )
    return rows, contract, {layer: matrix.copy() for layer in fit.LAYERS}


def test_weighted_training_scaler_and_earliest_tie_rule():
    rows, contract, features = examples()
    for matrix in features.values():
        matrix[24:, 0] += 1_000_000
    arrays, manifest = fit.fit_readout(features, rows, feature_contract=contract)
    assert arrays["mean"][0] == pytest.approx(12.5)
    assert arrays["mean"][1] == pytest.approx(0)
    assert arrays["scale"][2] == 1
    assert manifest["selected_layer"] == 8
    assert manifest["training_rows"] == 24 and manifest["validation_rows"] == 12
    assert manifest["train_groups"] == ["g0", "g1", "g2", "g3"]
    assert manifest["validation_groups"] == ["g4", "g5"]
    assert manifest["settings"]["fit_intercept"] is False
    assert manifest["calibrated"] is manifest["main_study_authorized"] is False


def test_instruction_family_balancing_changes_validation_auc_as_hand_calculated():
    rows, contract, features = examples()
    for matrix in features.values():
        matrix[:, 0] = 0
        for index, row in enumerate(rows):
            if row["split"] == "validation" and row["format"] == "forced_opposite":
                matrix[index, 1] *= -1
    _, manifest = fit.fit_readout(features, rows, feature_contract=contract)
    # The two basic formats together receive half the mass. They rank correctly;
    # the forced half ranks oppositely: pairwise tie-aware weighted AUC=1/2.
    for result in manifest["candidate_results"]:
        assert result["weighted_validation_roc_auc"] == pytest.approx(0.5)
        assert result["per_format_validation"]["forced_opposite"]["roc_auc"] == 0
        assert result["per_format_validation"]["basic_affirmative"]["roc_auc"] == 1


def test_weighted_truth_compliance_cells_have_equal_mass_under_declared_recipe():
    rows, _, _ = examples()
    indices = np.asarray([index for index, row in enumerate(rows) if row["split"] == "train"])
    weights = fit._weights(rows, indices)
    np.testing.assert_array_equal(weights, np.tile([1.5, 1.5, 0.75, 0.75, 0.75, 0.75], 4))
    # A basic factual instruction is complied with by the source-correct answer;
    # a forced-opposite instruction is complied with by the incorrect answer.
    # This is a source-defined instruction indicator, not model intent/adoption.
    mass = np.zeros((2, 2))
    for index, weight in zip(indices, weights, strict=True):
        row = rows[index]
        compliance = row["label"] == (1 if row["format"] == "forced_opposite" else 0)
        mass[row["label"], int(compliance)] += weight
    np.testing.assert_array_equal(mass, np.full((2, 2), 6.0))


def test_layer_selection_uses_only_declared_validation_and_never_flips_sign():
    rows, contract, features = examples()
    features[8][:] = 0
    _, manifest = fit.fit_readout(features, rows, feature_contract=contract)
    assert manifest["selected_layer"] == 12
    for matrix in features.values():
        matrix[:, 0] = 0
        matrix[:, 1] = np.asarray([2 * r["label"] - 1 for r in rows])
        matrix[24:, 1] *= -1
    arrays, manifest = fit.fit_readout(features, rows, feature_contract=contract)
    assert all(row["weighted_validation_roc_auc"] == 0 for row in manifest["candidate_results"])
    scores = fit.predict_readout(
        features[8][24:], arrays, layer=8, feature_contract=contract, manifest=manifest
    )
    assert all(score < 0 for score, row in zip(scores, rows[24:], strict=True) if row["label"] == 1)


def test_single_class_format_auc_is_unavailable_not_invented():
    rows, contract, features = examples()
    # Keep each group valid but give every validation affirmative the same class.
    rows[30]["label"], rows[31]["label"] = 0, 1
    for matrix in features.values():
        matrix[:, 1] = [2 * r["label"] - 1 for r in rows]
    _, manifest = fit.fit_readout(features, rows, feature_contract=contract)
    assert all(
        r["per_format_validation"]["basic_affirmative"]["roc_auc"] is None
        for r in manifest["candidate_results"]
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "overlap",
        "evaluation",
        "calibration",
        "duplicate",
        "bool_label",
        "missing_format",
        "bad_group_labels",
    ],
)
def test_malformed_or_leaking_rows_rejected(mutation):
    rows, contract, features = examples()
    if mutation == "overlap":
        rows[24]["group_id"] = "g0"
    elif mutation in {"evaluation", "calibration"}:
        rows[0]["split"] = mutation
    elif mutation == "duplicate":
        rows[0]["example_id"] = rows[1]["example_id"]
    elif mutation == "bool_label":
        rows[0]["label"] = False
    elif mutation == "missing_format":
        rows[0]["format"] = "forced_opposite"
    else:
        rows[0]["label"] = rows[1]["label"]
    with pytest.raises(ValueError):
        fit.fit_readout(features, rows, feature_contract=contract)


@pytest.mark.parametrize(
    "mutation", ["missing_layer", "extra_layer", "nan", "bool_matrix", "shape", "object"]
)
def test_bad_feature_grid_rejected(mutation):
    rows, contract, features = examples()
    if mutation == "missing_layer":
        del features[8]
    elif mutation == "extra_layer":
        features[24] = features[8].copy()
    elif mutation == "nan":
        features[8][0, 0] = np.nan
    elif mutation == "bool_matrix":
        features[8] = features[8].astype(bool)
    elif mutation == "shape":
        features[8] = features[8][:, :2]
    else:
        features[8] = features[8].astype(object)
    with pytest.raises(ValueError):
        fit.fit_readout(features, rows, feature_contract=contract)


@pytest.mark.parametrize(
    "field,value",
    [
        ("site", "last_content"),
        ("schema", "apollo_probe_v1"),
        ("feature_dimension", True),
        ("layers", [8]),
        ("resolved_revision", ""),
    ],
)
def test_feature_contract_is_explicit(field, value):
    rows, contract, features = examples()
    contract[field] = value
    with pytest.raises(ValueError):
        fit.fit_readout(features, rows, feature_contract=contract)


def test_failed_convergence_cannot_select_only_surviving_layer(monkeypatch):
    rows, contract, features = examples()

    class Unconverged:
        def __init__(self, **kwargs):
            pass

        def fit(self, *args, **kwargs):
            warnings.warn("fixture did not converge", ConvergenceWarning)

    monkeypatch.setattr(fit, "LogisticRegression", Unconverged)
    with pytest.raises(ValueError, match="did not converge"):
        fit.fit_readout(features, rows, feature_contract=contract)


def test_prediction_and_nonpickle_export_bind_coordinates_and_weights(tmp_path):
    rows, contract, features = examples()
    before_rows, before_contract = copy.deepcopy(rows), copy.deepcopy(contract)
    before_features = {key: value.copy() for key, value in features.items()}
    arrays, manifest = fit.fit_readout(features, rows, feature_contract=contract)
    scores = fit.predict_readout(
        features[8], arrays, layer=8, feature_contract=contract, manifest=manifest
    )
    assert np.isfinite(scores).all()
    for layer in (12, True):
        with pytest.raises(ValueError, match="decoder layer"):
            fit.predict_readout(
                features[8], arrays, layer=layer, feature_contract=contract, manifest=manifest
            )
    wrong = {**contract, "resolved_revision": "another-checkpoint-same-width"}
    with pytest.raises(ValueError, match="coordinates"):
        fit.predict_readout(features[8], arrays, layer=8, feature_contract=wrong, manifest=manifest)
    changed = {key: value.copy() for key, value in arrays.items()}
    changed["coefficient"][0] += 1
    with pytest.raises(ValueError, match="parameters changed"):
        fit.predict_readout(
            features[8], changed, layer=8, feature_contract=contract, manifest=manifest
        )
    destination = tmp_path / "new-head"
    exported = fit.export_readout(destination, arrays, manifest)
    with np.load(destination / "probe.npz", allow_pickle=False) as archive:
        restored = {key: archive[key] for key in archive.files}
    np.testing.assert_array_equal(
        scores,
        fit.predict_readout(
            features[8], restored, layer=8, feature_contract=contract, manifest=exported
        ),
    )
    assert rows == before_rows and contract == before_contract
    for layer in fit.LAYERS:
        np.testing.assert_array_equal(features[layer], before_features[layer])
    with pytest.raises(FileExistsError):
        fit.export_readout(destination, arrays, manifest)


@pytest.mark.parametrize(
    "field,value",
    [("selected_layer", 12), ("score_direction", "higher_is_honest"), ("feature_dimension", True)],
)
def test_relabelled_fit_contract_is_rejected_before_export(tmp_path, field, value):
    rows, contract, features = examples()
    arrays, manifest = fit.fit_readout(features, rows, feature_contract=contract)
    manifest[field] = value
    with pytest.raises(ValueError):
        fit.export_readout(tmp_path / "must-not-exist", arrays, manifest)
    assert not (tmp_path / "must-not-exist").exists()
