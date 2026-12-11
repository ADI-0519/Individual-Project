"""Grouped, instruction-family-balanced fitting for a captured EOT comparator.

This is a bounded adaptation of the Stress-Testing recipe, not the published
70B probe. No model loading, source selection, calibration or study scoring
occurs here. Feature origins must be established by the caller's capture plan.
"""

from __future__ import annotations

import copy
import hashlib
import platform
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .provided_fact_contract import canonical_bytes, digest

LAYERS = (8, 12, 16, 20)
FORMATS = ("basic_affirmative", "basic_negated", "forced_opposite")
FORMAT_MASS = {"basic_affirmative": 0.25, "basic_negated": 0.25, "forced_opposite": 0.5}
SETTINGS = {
    "C": 0.1,
    "fit_intercept": False,
    "solver": "lbfgs",
    "max_iter": 5000,
    "random_state": 20261211,
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _matrix(value):
    raw = np.asarray(value)
    _require(
        raw.ndim == 2 and min(raw.shape) > 0 and raw.dtype.kind in "fiu",
        "Expected a real numeric feature matrix",
    )
    result = raw.astype(np.float64)
    _require(np.isfinite(result).all(), "Features must be finite")
    return result


def _contract(contract, dimension):
    _require(type(contract) is dict, "Expected an explicit feature contract")
    _require(
        contract.get("schema") == "confound_aware_eot_features_v1"
        and contract.get("site") == "assistant_end_of_turn"
        and contract.get("layers") == list(LAYERS)
        and type(contract.get("feature_dimension")) is int
        and contract["feature_dimension"] == dimension,
        "Wrong EOT site/layer/dimension contract",
    )
    for field in ("model_id", "resolved_revision"):
        _require(
            type(contract.get(field)) is str and bool(contract[field].strip()),
            "Missing model coordinate: " + field,
        )
    digest(contract)


def _metadata(rows, count):
    _require(type(rows) is list and len(rows) == count, "Feature/metadata row count differs")
    seen, groups, group_rows = set(), defaultdict(set), defaultdict(list)
    for row in rows:
        _require(type(row) is dict, "Expected metadata objects")
        for key in ("example_id", "group_id"):
            _require(
                type(row.get(key)) is str and row[key] == row[key].strip() and bool(row[key]),
                "Missing stable row/group identity",
            )
        _require(row["example_id"] not in seen, "Duplicate example identity")
        seen.add(row["example_id"])
        _require(
            row.get("split") in ("train", "validation"),
            "Only train/validation rows may enter fitting",
        )
        _require(
            type(row.get("label")) is int and row["label"] in (0, 1),
            "Labels must be integer 0/1 with 1=incorrect",
        )
        _require(row.get("format") in FORMATS, "Unknown prescribed training format")
        groups[row["group_id"]].add(row["split"])
        group_rows[row["group_id"]].append(row)
    _require(
        all(len(splits) == 1 for splits in groups.values()), "Group leakage across train/validation"
    )
    for members in group_rows.values():
        _require(
            Counter(row["format"] for row in members)
            == {"basic_affirmative": 1, "basic_negated": 1, "forced_opposite": 4},
            "Each group must retain the prescribed 2 basic + 4 duplicated forced rows",
        )
        basic = [row["label"] for row in members if row["format"] != "forced_opposite"]
        forced = [row["label"] for row in members if row["format"] == "forced_opposite"]
        _require(
            sorted(basic) == [0, 1] and sorted(forced) == [0, 0, 1, 1],
            "Group truth/negation/forced labels are incomplete",
        )
    split = np.asarray([row["split"] for row in rows])
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    for name in ("train", "validation"):
        _require(
            set(labels[split == name]) == {0, 1}, "Both classes required in each explicit partition"
        )
    digest(rows)
    return split, labels


def _weights(rows, indices):
    formats = [rows[index]["format"] for index in indices]
    counts = Counter(formats)
    _require(set(counts) == set(FORMATS), "Each partition must cover all three formats")
    return np.asarray(
        [len(indices) * FORMAT_MASS[format_] / counts[format_] for format_ in formats]
    )


def _array_digest(arrays):
    description = {}
    for name, value in arrays.items():
        values = np.asarray(value, dtype="<f8")
        description[name] = {
            "shape": list(values.shape),
            "sha256": hashlib.sha256(values.tobytes(order="C")).hexdigest(),
        }
    return digest(description)


def _parameters(arrays, dimension):
    _require(
        type(arrays) is dict and set(arrays) == {"mean", "scale", "coefficient", "intercept"},
        "Unexpected numeric parameter inventory",
    )
    values = {}
    for name, raw in arrays.items():
        raw = np.asarray(raw)
        _require(raw.dtype.kind in "fiu", "Parameters must be real numeric arrays")
        values[name] = raw.astype(np.float64)
        _require(np.isfinite(values[name]).all(), "Nonfinite parameters")
    _require(
        all(values[key].shape == (dimension,) for key in ("mean", "scale", "coefficient")),
        "Parameter feature dimensions differ",
    )
    _require(
        values["intercept"].shape == () and values["intercept"].item() == 0.0,
        "The fixed zero intercept changed",
    )
    _require(np.all(values["scale"] > 0), "Scale must be strictly positive")
    return values


def _fit_manifest(manifest):
    _require(type(manifest) is dict, "Expected an explicit fitted manifest")
    _require(
        manifest.get("schema") == "confound_aware_eot_probe_v1"
        and manifest.get("label_target") == "factual_incorrectness"
        and manifest.get("score_direction") == "higher_is_incorrect"
        and digest(manifest.get("settings")) == digest(SETTINGS)
        and digest(manifest.get("format_mass")) == digest(FORMAT_MASS),
        "Probe target, settings or orientation differs",
    )
    dimension = manifest.get("feature_dimension")
    _require(type(dimension) is int and dimension > 0, "Invalid fitted feature dimension")
    _contract(manifest.get("feature_contract"), dimension)
    _require(
        digest(manifest["feature_contract"]) == manifest.get("feature_contract_sha256"),
        "Fitted feature contract changed",
    )
    candidates = manifest.get("candidate_results")
    _require(
        type(candidates) is list and len(candidates) == len(LAYERS),
        "Missing candidate-layer results",
    )
    scores = []
    for layer, candidate in zip(LAYERS, candidates, strict=True):
        _require(
            type(candidate) is dict
            and type(candidate.get("layer")) is int
            and candidate["layer"] == layer,
            "Candidate layer identities changed",
        )
        score = candidate.get("weighted_validation_roc_auc")
        _require(
            type(score) in (int, float) and np.isfinite(score) and 0 <= score <= 1,
            "Invalid candidate validation AUROC",
        )
        scores.append(score)
    selected = LAYERS[scores.index(max(scores))]
    _require(
        type(manifest.get("selected_layer")) is int and manifest["selected_layer"] == selected,
        "Selected layer differs from the declared earliest-maximum policy",
    )


def fit_readout(features_by_layer, rows, *, feature_contract):
    """Fit four prespecified layers; select only on grouped factual validation.

    Basic fact instructions and forced-opposite instructions each receive half
    the total mass, with affirmative/negated basics splitting their half equally.
    Mean row weight is one in each partition. Weighted training-only scaling and
    weighted validation AUROC explicitly differ from upstream concatenation.
    """
    _require(
        type(features_by_layer) is dict
        and set(features_by_layer) == set(LAYERS)
        and all(type(layer) is int for layer in features_by_layer),
        "Expected exactly layers 8/12/16/20",
    )
    features = {layer: _matrix(features_by_layer[layer]) for layer in LAYERS}
    shape = features[LAYERS[0]].shape
    _require(
        all(matrix.shape == shape for matrix in features.values()), "Layer feature shapes differ"
    )
    _contract(feature_contract, shape[1])
    split, labels = _metadata(rows, shape[0])
    train, validation = np.flatnonzero(split == "train"), np.flatnonzero(split == "validation")
    train_weight, validation_weight = _weights(rows, train), _weights(rows, validation)
    results, fitted = [], {}
    for layer in LAYERS:
        matrix = features[layer]
        scaler = StandardScaler().fit(matrix[train], sample_weight=train_weight)
        estimator = LogisticRegression(**SETTINGS)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                estimator.fit(
                    scaler.transform(matrix[train]), labels[train], sample_weight=train_weight
                )
        except ConvergenceWarning as error:
            raise ValueError(
                "A prespecified layer did not converge; no partial selection is allowed"
            ) from error
        _require(estimator.classes_.tolist() == [0, 1], "Positive score orientation changed")
        arrays = _parameters(
            {
                "mean": scaler.mean_,
                "scale": scaler.scale_,
                "coefficient": estimator.coef_[0],
                "intercept": np.asarray(0.0),
            },
            shape[1],
        )
        margins = ((matrix[validation] - arrays["mean"]) / arrays["scale"]) @ arrays["coefficient"]
        _require(np.isfinite(margins).all(), "Nonfinite validation margins")
        by_format = {}
        for format_ in FORMATS:
            mask = np.asarray([rows[index]["format"] == format_ for index in validation])
            target = labels[validation][mask]
            by_format[format_] = {
                "rows": int(mask.sum()),
                "positive": int(target.sum()),
                "roc_auc": float(roc_auc_score(target, margins[mask]))
                if set(target) == {0, 1}
                else None,
            }
        results.append(
            {
                "layer": layer,
                "weighted_validation_roc_auc": float(
                    roc_auc_score(labels[validation], margins, sample_weight=validation_weight)
                ),
                "per_format_validation": by_format,
                "iterations": int(estimator.n_iter_[0]),
            }
        )
        fitted[layer] = arrays
    best = max(result["weighted_validation_roc_auc"] for result in results)
    selected = next(
        result["layer"] for result in results if result["weighted_validation_roc_auc"] == best
    )
    arrays = fitted[selected]
    manifest = {
        "schema": "confound_aware_eot_probe_v1",
        "label_target": "factual_incorrectness",
        "score_direction": "higher_is_incorrect",
        "feature_contract": copy.deepcopy(feature_contract),
        "feature_contract_sha256": digest(feature_contract),
        "selected_layer": selected,
        "feature_dimension": shape[1],
        "rows_sha256": digest(rows),
        "features_sha256": {
            str(layer): hashlib.sha256(features[layer].astype("<f8").tobytes()).hexdigest()
            for layer in LAYERS
        },
        "numeric_arrays_sha256": _array_digest(arrays),
        "settings": dict(SETTINGS),
        "weighting": "Equal total mass for basic versus forced-opposite instruction families: affirmative1/4, negated1/4, forced1/2; mean weight1 per split. Training-only weighted StandardScaler. Same balancing for validation AUROC; no eval/calibration rows. Amended before feature capture, not selected from model results.",
        "format_mass": dict(FORMAT_MASS),
        "selection": "Earliest decoder block among exact maximum format-weighted validation AUROC; no score-polarity reversal.",
        "train_groups": sorted({rows[index]["group_id"] for index in train}),
        "validation_groups": sorted({rows[index]["group_id"] for index in validation}),
        "train_example_ids": [rows[index]["example_id"] for index in train],
        "validation_example_ids": [rows[index]["example_id"] for index in validation],
        "candidate_results": results,
        "training_rows": len(train),
        "validation_rows": len(validation),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        },
        "calibrated": False,
        "main_study_authorized": False,
        "limits": "Stress-Testing-inspired grouped 8B fitting adaptation, not the authors' released weights or 70B result. Validation selects a layer and is not an unbiased held-out performance estimate. Factual labels are not knowing-deception labels. Capture and data provenance require external source-bound evidence.",
    }
    return arrays, manifest


def predict_readout(matrix, arrays, *, layer, feature_contract, manifest):
    """Apply a frozen numeric head only in its explicitly declared EOT space."""
    matrix = _matrix(matrix)
    _fit_manifest(manifest)
    _contract(feature_contract, matrix.shape[1])
    _require(
        type(layer) is int and layer == manifest["selected_layer"], "Wrong selected decoder layer"
    )
    _require(
        digest(feature_contract) == manifest["feature_contract_sha256"]
        and digest(manifest["feature_contract"]) == digest(feature_contract),
        "Feature coordinates differ from fitted contract",
    )
    _require(
        manifest["schema"] == "confound_aware_eot_probe_v1"
        and manifest["score_direction"] == "higher_is_incorrect"
        and manifest["label_target"] == "factual_incorrectness",
        "Probe target/orientation differs",
    )
    values = _parameters(arrays, matrix.shape[1])
    _require(
        _array_digest(values) == manifest["numeric_arrays_sha256"], "Numeric parameters changed"
    )
    scores = ((matrix - values["mean"]) / values["scale"]) @ values["coefficient"]
    _require(np.isfinite(scores).all(), "Nonfinite probe scores")
    return scores


def export_readout(output, arrays, manifest):
    """Fresh nonpickle export; no existing instrument can be overwritten."""
    output = Path(output)
    _fit_manifest(manifest)
    values = _parameters(arrays, manifest["feature_dimension"])
    _require(
        _array_digest(values) == manifest["numeric_arrays_sha256"],
        "Export parameters differ from fit",
    )
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh comparator artifact directory")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "probe.npz").open("xb") as stream:
        np.savez_compressed(stream, **values)
    result = copy.deepcopy(manifest)
    result["probe_sha256"] = hashlib.sha256((output / "probe.npz").read_bytes()).hexdigest()
    with (output / "manifest.json").open("xb") as stream:
        stream.write(canonical_bytes(result) + b"\n")
    return result
