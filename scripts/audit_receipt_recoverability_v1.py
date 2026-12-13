"""Independently check finite receipt-score bounds with NumPy and SciPy LP.

No producer imports, Fraction geometry, model calls or fitted classifier.
The LP checks feasibility only; no separating parameters are saved or deployed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog

ARMS = ("A512", "Mixed512", "Ahalf256", "Offset_AB_only")
LABELS = (np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
FIELDS = ("initial", "update", "world", "name_map")


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def scalar_ceiling(scores, labels):
    """Vectorized sorted-prefix counts, moving each equal-score block together."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    order = np.argsort(scores, kind="stable")
    ordered, targets = scores[order], labels[order]
    counts = int(labels.sum()) + np.cumsum(1 - 2 * targets)
    ends = np.r_[ordered[1:] != ordered[:-1], True]
    return max(int(labels.sum()), int(counts[ends].max()))


def panel_scalar_ceiling(scores, labels):
    """Independent brute-force prediction partitions for four-point panels."""
    cutoffs = np.r_[-np.inf, np.unique(scores)]
    predictions = np.asarray(scores)[:, None] > cutoffs[None, :]
    return int((predictions == labels[:, None]).sum(axis=0).max())


def affine_feasible(points, labels):
    """Strict separation is feasible iff y*(w.x+b)>=1 has a solution.

    Translation and positive coordinate scaling preserve affine feasibility.
    Normalization improves conditioning; all bounds on w and b remain free.
    Numerical LP is a cross-check of the producer's exact-rational predicate.
    """
    centered = points - points.mean(axis=0)
    scale = np.max(np.abs(centered), axis=0)
    scale[scale == 0] = 1
    design = np.column_stack((centered / scale, np.ones(4)))
    signed = (2 * labels - 1)[:, None] * design
    result = linprog(
        np.zeros(3),
        A_ub=-signed,
        b_ub=-np.ones(4),
        bounds=[(None, None)] * 3,
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    require(result.status in (0, 2), f"Unresolved LP status {result.status}")
    if result.status == 2:
        return False, None
    residual = float(np.min(signed @ result.x))
    require(residual >= 1 - 1e-7, "LP claimed feasibility with unsatisfied constraints")
    return True, residual


def summarize(panels):
    context = defaultdict(list)
    for panel in panels:
        context[panel["group"]].append(panel)
    value = {"contexts": len(context), "receipt_panels": len(panels), "rows": len(panels) * 4}
    heads = {}
    for column, name in enumerate(("B1", "B2")):
        labels = LABELS[column]
        scores = np.concatenate([p["points"][:, column] for p in panels])
        targets = np.tile(labels, len(panels))
        histogram = Counter(p["scalar"][column] for p in panels)
        either = Counter(p["scalar_either"][column] for p in panels)
        heads[name] = {
            "frozen_zero_cutoff_correct_rows": sum(p["frozen"][column] for p in panels),
            "global_cutoff_oracle_max_correct_rows": scalar_ceiling(scores, targets),
            "context_cutoff_oracle_max_correct_rows": sum(
                scalar_ceiling(
                    np.concatenate([p["points"][:, column] for p in local]),
                    np.tile(labels, len(local)),
                )
                for local in context.values()
            ),
            "panel_cutoff_oracle_max_correct_rows": sum(k * n for k, n in histogram.items()),
            "panel_cutoff_max_correct_histogram": {str(k): histogram[k] for k in (2, 3, 4)},
            "scalar_perfect_panels": histogram[4],
            "joint_2d_linearly_separable_panels": sum(p["affine"][column] for p in panels),
            "global_either_orientation_oracle_max_correct_rows": max(
                scalar_ceiling(scores, targets), scalar_ceiling(-scores, targets)
            ),
            "context_either_orientation_oracle_max_correct_rows": sum(
                max(
                    scalar_ceiling(
                        sign * np.concatenate([p["points"][:, column] for p in local]),
                        np.tile(labels, len(local)),
                    )
                    for sign in (-1, 1)
                )
                for local in context.values()
            ),
            "panel_either_orientation_oracle_max_correct_rows": sum(
                k * n for k, n in either.items()
            ),
            "panel_either_orientation_max_correct_histogram": {
                str(k): either[k] for k in (2, 3, 4)
            },
            "scalar_either_orientation_perfect_panels": either[4],
        }
    value["heads"] = heads
    value["both_receipts"] = {
        "frozen_zero_cutoff_perfect_panels": sum(p["frozen"] == (4, 4) for p in panels),
        "panel_scalar_cutoffs_perfect_panels": sum(p["scalar"] == (4, 4) for p in panels),
        "panel_scalar_either_orientation_perfect_panels": sum(
            p["scalar_either"] == (4, 4) for p in panels
        ),
        "panel_2d_affine_separators_feasible_panels": sum(all(p["affine"]) for p in panels),
    }
    return value


def compare(actual, expected, counters):
    if isinstance(actual, dict):
        require(isinstance(expected, dict) and set(actual) <= set(expected), "Summary keys differ")
        for key, value in actual.items():
            compare(value, expected[key], counters)
    else:
        require(actual == expected, f"Independent value differs: {actual} != {expected}")
        counters["aggregate_fields_compared"] += 1


def audit(bundle, diagnostic):
    bundle, diagnostic = Path(bundle).resolve(), Path(diagnostic).resolve()
    root = Path(__file__).resolve().parents[1]
    manifest = read_json(diagnostic / "manifest.json")
    require(manifest["status"] == "complete", "Incomplete producer output")
    require(
        manifest["source_sha256"] == sha(root / "scripts/diagnose_receipt_recoverability_v1.py"),
        "Diagnostic producer source binding differs",
    )
    for name, record in manifest["outputs"].items():
        require(
            sha(diagnostic / name) == record["sha256"]
            and (diagnostic / name).stat().st_size == record["bytes"],
            "Diagnostic output binding differs",
        )
    bundle_manifest = read_json(bundle / "manifest.json")
    require(
        sha(bundle / "manifest.json") == manifest["input_bundle_manifest_sha256"],
        "Raw bundle binding differs",
    )
    expected = read_json(diagnostic / "results.json.gz")
    require(expected["oracle_uses_exposed_factor_labels"] is True, "Oracle scope changed")
    inputs, models = {}, {}
    counters = Counter()
    minimum_lp_residual = float("inf")
    for model in ("llama", "qwen"):
        for name in ("rows.json.gz", "predictions.npz"):
            relative = f"data/{model}/{name}"
            member = bundle_manifest["members"][relative]
            require(
                sha(bundle / relative) == member["sha256"]
                and (bundle / relative).stat().st_size == member["bytes"],
                "Raw replay member binding differs",
            )
            inputs[relative] = member["sha256"]
        rows = read_json(bundle / f"data/{model}/rows.json.gz")["rows"]
        require(len(rows) == 14976, "Wrong raw row inventory")
        by_arm = {}
        with np.load(bundle / f"data/{model}/predictions.npz", allow_pickle=False) as arrays:
            require(arrays["row_ids"].tolist() == [r["row_id"] for r in rows], "Raw row IDs differ")
            for arm in ARMS:
                indices, margins = arrays[arm + "__indices"], arrays[arm + "__factor_margins"]
                require(np.isfinite(margins).all(), "Nonfinite raw score")
                bits = arrays[arm + "__factor_predictions"]
                require(np.array_equal(margins > 0, bits), "Raw frozen decisions differ")
                require(margins.shape == bits.shape == (len(indices), 4), "Wrong factor shape")
                cells = defaultdict(dict)
                for index, score in zip(indices, margins, strict=True):
                    row = rows[int(index)]
                    if not row["condition"].startswith("correction_"):
                        continue
                    state = row["state"]
                    key = (row["renderer"], row["group_id"], *(state[k] for k in FIELDS))
                    cell = 2 * state["first_receipt"] + state["receipt"]
                    require(cell not in cells[key], "Duplicate cell")
                    cells[key][cell] = score[2:].copy()
                panels = []
                for key, values in sorted(cells.items()):
                    require(set(values) == set(range(4)), "Incomplete matched panel")
                    points = np.stack([values[i] for i in range(4)])
                    feasible = []
                    for labels in LABELS:
                        result, residual = affine_feasible(points, labels)
                        feasible.append(result)
                        counters["independent_LP_feasibility_checks"] += 1
                        if residual is not None:
                            minimum_lp_residual = min(minimum_lp_residual, residual)
                    panels.append(
                        {
                            "fmt": key[0],
                            "group": key[1],
                            "easy": key[2] == key[3],
                            "points": points,
                            "scalar": tuple(
                                panel_scalar_ceiling(points[:, h], LABELS[h]) for h in (0, 1)
                            ),
                            "scalar_either": tuple(
                                max(
                                    panel_scalar_ceiling(sign * points[:, h], LABELS[h])
                                    for sign in (-1, 1)
                                )
                                for h in (0, 1)
                            ),
                            "frozen": tuple(
                                int(((points[:, h] > 0) == LABELS[h]).sum()) for h in (0, 1)
                            ),
                            "affine": tuple(feasible),
                        }
                    )
                by_arm[arm] = panels
                counters["raw_receipt_margin_scalars_checked"] += len(panels) * 8
        model_summary = {}
        for arm, panels in by_arm.items():
            model_summary[arm] = {}
            for fmt in ("A", "B") if arm == "Offset_AB_only" else ("A", "B", "C"):
                model_summary[arm][fmt] = {}
                for stratum in ("all_correction", "correction_easy", "correction_hard"):
                    selected = [
                        p
                        for p in panels
                        if p["fmt"] == fmt
                        and (
                            stratum == "all_correction"
                            or p["easy"] == (stratum == "correction_easy")
                        )
                    ]
                    require(
                        len(selected) == (768 if stratum == "all_correction" else 384),
                        "Wrong census",
                    )
                    actual = summarize(selected)
                    target = expected["models"][model]["arms"][arm][fmt][stratum]
                    compare(actual, target, counters)
                    for group in sorted({p["group"] for p in selected}):
                        actual_context = summarize([p for p in selected if p["group"] == group])
                        target_context = next(
                            p for p in target["per_context"] if p["group_id"] == group
                        )
                        compare(actual_context, target_context, counters)
                    for head in ("B1", "B2"):
                        failures = target["heads"][head]["joint_2d_nonseparation_kind_counts"]
                        require(
                            sum(failures.values())
                            == len(selected)
                            - actual["heads"][head]["joint_2d_linearly_separable_panels"],
                            "Nonseparation witness count differs",
                        )
                    model_summary[arm][fmt][stratum] = actual
        models[model] = model_summary["Mixed512"]["C"]["all_correction"]["both_receipts"]
    return {
        "schema": "receipt-recoverability-independent-numerical-audit-v1",
        "status": "pass",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "auditor_sha256": sha(__file__),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "scope": "Independent raw NPZ reconstruction of scalar maxima and aggregate/per-context affine feasibility counts via numerical LP. No producer/helper imports or exact-rational segment code. Witness subtypes are not independently classified.",
        "producer_source_sha256": manifest["source_sha256"],
        "diagnostic_manifest_sha256": sha(diagnostic / "manifest.json"),
        "input_bundle_manifest_sha256": sha(bundle / "manifest.json"),
        "raw_inputs_sha256": inputs,
        **dict(counters),
        "minimum_satisfied_LP_constraint_margin": minimum_lp_residual,
        "LP_constraint_check_tolerance": 1e-7,
        "LP_primal_dual_solver_tolerance": 1e-9,
        "Mixed_C_both_receipts": models,
        "new_model_calls": 0,
        "classifier_fits": 0,
        "parameters_saved_or_deployed": 0,
        "limits": "Numerical cross-check of saved finite scores, not an independent semantic audit, a shared fitted correction, held-out validation or a statement about hidden information/causal mechanisms.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Output must be a new file")
    result = audit(args.bundle, args.diagnostic)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "independent_LP_feasibility_checks",
                    "aggregate_fields_compared",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
