"""Independently check receipt sensitivity from NumPy-loaded completed scores.

Does not import the diagnostic, its NPY reader, or its metric functions. This
checks saved-score arithmetic, not human semantics or new model computation.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def distribution(values):
    values = np.asarray(values, dtype=np.float64).ravel()
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "mean_absolute": float(np.abs(values).mean()),
        "quantiles_10_50_90": np.quantile(values, [0.1, 0.5, 0.9]).tolist(),
        "positive": int((values > 0).sum()),
        "negative": int((values < 0).sum()),
        "exact_zero": int((values == 0).sum()),
    }


def reconstruct(bundle):
    """Use named states and independent array operations on all four cells."""
    reconstructed = {}
    for model in ("llama", "qwen"):
        rows = read(bundle / "data" / model / "rows.json.gz")
        if isinstance(rows, dict):
            rows = rows["rows"]
        assert len(rows) == 14976
        reconstructed[model] = {}
        with np.load(bundle / "data" / model / "predictions.npz", allow_pickle=False) as archive:
            assert archive["row_ids"].tolist() == [r["row_id"] for r in rows]
            for arm in ("A512", "Mixed512", "Ahalf256", "Offset_AB_only"):
                cells = defaultdict(dict)
                for index, margins in zip(
                    archive[arm + "__indices"],
                    archive[arm + "__factor_margins"],
                    strict=True,
                ):
                    row = rows[int(index)]
                    if row["condition"] not in ("correction_easy", "correction_hard"):
                        continue
                    state = row["state"]
                    key = (
                        row["renderer"],
                        row["group_id"],
                        state["initial"],
                        state["update"],
                        state["world"],
                        state["name_map"],
                    )
                    cell = (state["first_receipt"], state["receipt"])
                    assert cell not in cells[key]
                    cells[key][cell] = margins
                assert all(set(c) == {(0, 0), (0, 1), (1, 0), (1, 1)} for c in cells.values())
                reconstructed[model][arm] = {}
                for renderer in ("A", "B") if arm == "Offset_AB_only" else ("A", "B", "C"):
                    reconstructed[model][arm][renderer] = {}
                    for stratum in ("all_correction", "correction_easy", "correction_hard"):
                        chosen = [
                            (key, value)
                            for key, value in sorted(cells.items())
                            if key[0] == renderer
                            and (
                                stratum == "all_correction"
                                or (key[2] == key[3]) == (stratum == "correction_easy")
                            )
                        ]
                        count = 768 if stratum == "all_correction" else 384
                        assert len(chosen) == count
                        assert len({key[1] for key, _ in chosen}) == 48
                        heads = {}
                        for head, axis in (("B1", 2), ("B2", 3)):
                            values = np.array(
                                [
                                    [value[cell][axis] for cell in ((0, 0), (0, 1), (1, 0), (1, 1))]
                                    for _, value in chosen
                                ]
                            )
                            assert values.shape == (count, 4) and np.isfinite(values).all()
                            first = values[:, [2, 3]] - values[:, [0, 1]]
                            second = values[:, [1, 3]] - values[:, [0, 2]]
                            own, other = (first, second) if head == "B1" else (second, first)
                            discordant = values[:, 2] - values[:, 1]
                            if head == "B2":
                                discordant = -discordant
                            result = {
                                "contexts": 48,
                                "receipt_panels": count,
                                "rows": count * 4,
                                "conditional_pairs_per_edge": count,
                                "pooled_pairs_per_own_or_other": count * 2,
                                "cell_margin_means": {
                                    cell: float(values[:, i].mean())
                                    for i, cell in enumerate(("00", "01", "10", "11"))
                                },
                                "own_record_edges": {
                                    "other_bit_0": distribution(own[:, 0]),
                                    "other_bit_1": distribution(own[:, 1]),
                                    "pooled": distribution(own),
                                },
                                "other_record_edges": {
                                    "own_bit_0": distribution(other[:, 0]),
                                    "own_bit_1": distribution(other[:, 1]),
                                    "pooled": distribution(other),
                                },
                                "discordant_own_minus_other": distribution(discordant),
                                "absolute_own_minus_other": distribution(
                                    np.abs(own).mean(axis=1) - np.abs(other).mean(axis=1)
                                ),
                                "interaction": distribution(
                                    values[:, 3] - values[:, 2] - values[:, 1] + values[:, 0]
                                ),
                                "all_four_cell_rank_diagnostics": {},
                            }
                            for role, edges, positive in (
                                ("own", own, (2, 3) if head == "B1" else (1, 3)),
                                ("other", other, (1, 3) if head == "B1" else (2, 3)),
                            ):
                                negative = tuple(i for i in range(4) if i not in positive)
                                comparisons = (
                                    values[:, positive, None] - values[:, None, negative]
                                ).reshape(count, 4)
                                wins = int((comparisons > 0).sum())
                                ties = int((comparisons == 0).sum())
                                result["all_four_cell_rank_diagnostics"][role] = {
                                    "within_panel_pairwise_comparisons": count * 4,
                                    "positive": wins,
                                    "negative": int((comparisons < 0).sum()),
                                    "exact_zero": ties,
                                    "within_panel_pairwise_rank_fraction_half_credit_ties": (
                                        wins + 0.5 * ties
                                    )
                                    / (count * 4),
                                    "strict_complete_separation_panels": int(
                                        (comparisons > 0).all(axis=1).sum()
                                    ),
                                    "both_conditional_edges_positive_panels": int(
                                        (edges > 0).all(axis=1).sum()
                                    ),
                                }
                            heads[head] = result
                        reconstructed[model][arm][renderer][stratum] = heads
    return reconstructed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), "Use a fresh receipt"
    assert not args.output.resolve().is_relative_to(args.diagnostic.resolve())
    manifest = read(args.diagnostic / "manifest.json")
    for name, expected in manifest["completed_input_sha256"].items():
        assert sha(args.bundle / name) == expected, name
    for name, expected in manifest["output_sha256"].items():
        assert sha(args.diagnostic / name) == expected, name
    actual = reconstruct(args.bundle)
    # Expected aggregate values are loaded only after independent reconstruction.
    expected = read(args.diagnostic / "results.json.gz")["models"]
    compared, maximum = 0, 0.0

    def compare(left, right):
        nonlocal compared, maximum
        if isinstance(left, dict):
            assert all(key in right for key in left)
            for key in left:
                compare(left[key], right[key])
        elif isinstance(left, list):
            assert len(left) == len(right)
            for a, b in zip(left, right, strict=True):
                compare(a, b)
        else:
            compared += 1
            if type(left) is float:
                difference = abs(left - right)
                assert np.isfinite(right) and difference <= 1e-10, (left, right)
                maximum = max(maximum, difference)
            else:
                assert type(left) is type(right) and left == right, (left, right)

    for model in actual:
        compare(actual[model], expected[model]["arms"])
    receipt = {
        "schema": "independent-receipt-sensitivity-core-audit-v1",
        "status": "pass",
        "created_at": datetime.now(UTC).isoformat(),
        "fields_compared": compared,
        "maximum_absolute_difference": maximum,
        "new_model_calls": 0,
        "classifier_fits": 0,
        "auditor_sha256": sha(__file__),
        "diagnostic_manifest_sha256": sha(args.diagnostic / "manifest.json"),
        "scope": "Independent NumPy reconstruction of all aggregate four-cell effects, "
        "sign counts and rank diagnostics across every defined arm/format/stratum/head. "
        "Does not independently check per-context summaries, bank semantics, new "
        "features, model computation or human validity.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
