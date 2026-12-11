"""Label-exposed feasibility bounds for completed Nov29 receipt scores.

No model calls, classifier fits, estimated separators or deployed cutoffs.
Panel-local oracle feasibility is not a shared or deployable correction.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import runpy
from collections import Counter, defaultdict
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

HELPER_NAME = "diagnose_transport_receipt_sensitivity_v1.py"
HELPER_SHA256 = "cc2a19aa2995385b9354a957311166c918859274b340d461d6dd677a561c1b8b"
MODELS = ("llama", "qwen")
ARMS = ("A512", "Mixed512", "Ahalf256", "Offset_AB_only")
FORMATS = ("A", "B", "C")
STRATA = ("all_correction", "correction_easy", "correction_hard")
CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))
LABELS = {"B1": (0, 0, 1, 1), "B2": (0, 1, 0, 1)}
SCOPE = (
    "Exploratory post hoc, label-exposed finite feasibility audit of frozen Nov29 "
    "receipt scores. Named scalar calibration bounds preserve positive orientation; "
    "an additional scalar control allows either orientation. 2D bounds allow "
    "arbitrary affine orientation separately for each target and "
    "matched four-cell panel. Neither is a shared deployable correction. "
    "No new primary, inference, model call, classifier fit or estimated separator."
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scalar_max_correct(scores, labels):
    """Maximum correct count over all positive-oriented scalar cutoffs.

    Start with every prediction positive, then move equal-score groups together.
    This enumerates every strict > cutoff partition, including both constants,
    without choosing or returning any cutoff.
    """
    require(len(scores) == len(labels) and bool(scores), "Empty/mismatched scalar data")
    require(all(math.isfinite(v) for v in scores), "Nonfinite scalar score")
    require(all(type(v) is int and v in (0, 1) for v in labels), "Nonbinary labels")
    tied = defaultdict(lambda: [0, 0])
    for score, label in zip(scores, labels, strict=True):
        tied[score][label] += 1
    correct = best = sum(labels)
    for _, (negative, positive) in sorted(tied.items()):
        correct += negative - positive
        best = max(best, correct)
    return best


def scalar_either_orientation_max_correct(scores, labels):
    return max(
        scalar_max_correct(scores, labels), scalar_max_correct(tuple(-v for v in scores), labels)
    )


def orientation(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_segment(a, b, point):
    return (
        orientation(a, b, point) == 0
        and min(a[0], b[0]) <= point[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= point[1] <= max(a[1], b[1])
    )


def segment_intersection_kind(a, b, c, d):
    """Closed-segment intersection; callers provide exact rational coordinates."""
    ac, ad = orientation(a, b, c), orientation(a, b, d)
    ca, cb = orientation(c, d, a), orientation(c, d, b)
    if ac * ad < 0 and ca * cb < 0:
        return "proper_cross"
    if any(
        value == 0 and on_segment(left, right, point)
        for value, left, right, point in (
            (ac, a, b, c),
            (ad, a, b, d),
            (ca, c, d, a),
            (cb, c, d, b),
        )
    ):
        return "touch_or_collinear"
    return None


def receipt_geometry(first_scores, second_scores):
    """Return nonseparation witnesses, not fitted separating parameters.

    Each class contains two points, so its convex hull is a closed segment.
    Disjoint compact convex hulls are strictly linearly separable. Fraction(float)
    represents the exact saved binary float, with no scientific epsilon.
    """
    require(len(first_scores) == len(second_scores) == 4, "Need four paired score points")
    require(all(math.isfinite(v) for v in (*first_scores, *second_scores)), "Nonfinite point")
    points = list(zip(map(Fraction, first_scores), map(Fraction, second_scores), strict=True))
    return {
        "B1": segment_intersection_kind(points[0], points[1], points[2], points[3]),
        "B2": segment_intersection_kind(points[0], points[2], points[1], points[3]),
    }


def panel_diagnostics(panel):
    geometry = receipt_geometry(panel["scores"]["B1"], panel["scores"]["B2"])
    result = {
        head: {
            "scalar_max_correct": scalar_max_correct(panel["scores"][head], labels),
            "scalar_either_orientation_max_correct": scalar_either_orientation_max_correct(
                panel["scores"][head], labels
            ),
            "frozen_correct": sum(
                int(score > 0) == label
                for score, label in zip(panel["scores"][head], labels, strict=True)
            ),
            "segment_intersection_kind": geometry[head],
        }
        for head, labels in LABELS.items()
    }
    for head, values in result.items():
        require(
            values["scalar_max_correct"] <= values["scalar_either_orientation_max_correct"]
            and (values["scalar_either_orientation_max_correct"] < 4 or geometry[head] is None),
            "Scalar/2D panel feasibility nesting failed",
        )
    return result


def summarize(panels):
    require(bool(panels), "Cannot summarize an empty roster")
    context = defaultdict(list)
    for panel in panels:
        context[panel["group_id"]].append(panel)
    result = {
        "contexts": len(context),
        "receipt_panels": len(panels),
        "rows": 4 * len(panels),
        "heads": {},
    }
    for head, labels in LABELS.items():
        maxima = Counter(p["diagnostics"][head]["scalar_max_correct"] for p in panels)
        either_maxima = Counter(
            p["diagnostics"][head]["scalar_either_orientation_max_correct"] for p in panels
        )
        scalar_perfect = maxima[4]
        scores = [score for p in panels for score in p["scores"][head]]
        global_max = scalar_max_correct(scores, labels * len(panels))
        global_either_max = scalar_either_orientation_max_correct(scores, labels * len(panels))
        context_max = sum(
            scalar_max_correct(
                [score for p in local for score in p["scores"][head]], labels * len(local)
            )
            for local in context.values()
        )
        context_either_max = sum(
            scalar_either_orientation_max_correct(
                [score for p in local for score in p["scores"][head]], labels * len(local)
            )
            for local in context.values()
        )
        panel_max = sum(correct * count for correct, count in maxima.items())
        panel_either_max = sum(correct * count for correct, count in either_maxima.items())
        frozen = sum(p["diagnostics"][head]["frozen_correct"] for p in panels)
        require(frozen <= global_max <= context_max <= panel_max, "Scalar bound hierarchy failed")
        require(
            global_max <= global_either_max <= context_either_max <= panel_either_max
            and context_max <= context_either_max
            and panel_max <= panel_either_max,
            "Either-orientation scalar bound hierarchy failed",
        )
        failures = Counter(
            p["diagnostics"][head]["segment_intersection_kind"]
            for p in panels
            if p["diagnostics"][head]["segment_intersection_kind"] is not None
        )
        joint_separable = len(panels) - sum(failures.values())
        require(
            scalar_perfect <= either_maxima[4] <= joint_separable,
            "2D feasibility must contain either-orientation scalar feasibility",
        )
        result["heads"][head] = {
            "frozen_zero_cutoff_correct_rows": frozen,
            "global_cutoff_oracle_max_correct_rows": global_max,
            "context_cutoff_oracle_max_correct_rows": context_max,
            "panel_cutoff_oracle_max_correct_rows": panel_max,
            "panel_cutoff_max_correct_histogram": {str(i): maxima[i] for i in range(2, 5)},
            "scalar_perfect_panels": scalar_perfect,
            "global_either_orientation_oracle_max_correct_rows": global_either_max,
            "context_either_orientation_oracle_max_correct_rows": context_either_max,
            "panel_either_orientation_oracle_max_correct_rows": panel_either_max,
            "panel_either_orientation_max_correct_histogram": {
                str(i): either_maxima[i] for i in range(2, 5)
            },
            "scalar_either_orientation_perfect_panels": either_maxima[4],
            "joint_2d_linearly_separable_panels": joint_separable,
            "joint_2d_nonseparation_kind_counts": dict(sorted(failures.items())),
        }
    result["both_receipts"] = {
        "frozen_zero_cutoff_perfect_panels": sum(
            all(p["diagnostics"][h]["frozen_correct"] == 4 for h in LABELS) for p in panels
        ),
        "panel_scalar_cutoffs_perfect_panels": sum(
            all(p["diagnostics"][h]["scalar_max_correct"] == 4 for h in LABELS) for p in panels
        ),
        "panel_scalar_either_orientation_perfect_panels": sum(
            all(p["diagnostics"][h]["scalar_either_orientation_max_correct"] == 4 for h in LABELS)
            for p in panels
        ),
        "panel_2d_affine_separators_feasible_panels": sum(
            all(p["diagnostics"][h]["segment_intersection_kind"] is None for h in LABELS)
            for p in panels
        ),
    }
    both = result["both_receipts"]
    require(
        both["panel_scalar_cutoffs_perfect_panels"]
        <= both["panel_scalar_either_orientation_perfect_panels"]
        <= both["panel_2d_affine_separators_feasible_panels"],
        "Joint receipt feasibility nesting failed",
    )
    return result


def build_panels(rows, scores):
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for fmt in ("A", "B") if arm == "Offset_AB_only" else FORMATS:
            cells = defaultdict(dict)
            for index, margins in scores[arm].items():
                row = rows[index]
                if row["renderer"] != fmt or not row["condition"].startswith("correction_"):
                    continue
                state = row["state"]
                key = (
                    row["group_id"],
                    *(state[f] for f in ("initial", "update", "world", "name_map")),
                )
                cell = state["first_receipt"], state["receipt"]
                require(cell not in cells[key], "Repeated receipt cell")
                cells[key][cell] = margins[2:4]
            require(
                len(cells) == 768 and all(set(v) == set(CELLS) for v in cells.values()),
                "Incomplete panel census",
            )
            panels = []
            for key, values in sorted(cells.items()):
                panel = dict(
                    zip(("group_id", "initial", "update", "world", "name_map"), key, strict=True)
                )
                panel["scores"] = {
                    h: tuple(values[cell][column] for cell in CELLS)
                    for column, h in enumerate(LABELS)
                }
                panel["diagnostics"] = panel_diagnostics(panel)
                panels.append(panel)
            result[arm][fmt] = panels
    return result


def analyse(panels):
    result = {}
    for arm, formats in panels.items():
        result[arm] = {}
        for fmt, inventory in formats.items():
            result[arm][fmt] = {}
            for stratum in STRATA:
                chosen = [
                    p
                    for p in inventory
                    if stratum == "all_correction"
                    or (p["initial"] == p["update"]) == (stratum == "correction_easy")
                ]
                require(
                    len(chosen) == (768 if stratum == "all_correction" else 384),
                    "Wrong stratum census",
                )
                contexts = defaultdict(list)
                for panel in chosen:
                    contexts[panel["group_id"]].append(panel)
                require(
                    len(contexts) == 48
                    and all(len(v) == len(chosen) // 48 for v in contexts.values()),
                    "Wrong contexts",
                )
                result[arm][fmt][stratum] = {
                    **summarize(chosen),
                    "per_context": [
                        {"group_id": group, **summarize(local)}
                        for group, local in sorted(contexts.items())
                    ],
                }
    return result


def offset_control(panels):
    checks = 0
    for fmt in ("A", "B"):
        a, b = panels["Ahalf256"][fmt], panels["Offset_AB_only"][fmt]
        for left, right in zip(a, b, strict=True):
            require(
                all(
                    left[k] == right[k]
                    for k in ("group_id", "initial", "update", "world", "name_map")
                ),
                "Offset panels differ",
            )
            for head in LABELS:
                for field in (
                    "scalar_max_correct",
                    "scalar_either_orientation_max_correct",
                    "segment_intersection_kind",
                ):
                    require(
                        left["diagnostics"][head][field] == right["diagnostics"][head][field],
                        "Offset feasibility control failed",
                    )
                    checks += 1
    return {
        "local_feasibility_equalities_checked": checks,
        "passed": True,
        "scope": "Equality on this saved bank; frozen zero-cutoff performance need not agree.",
    }


def markdown(result):
    lines = [
        "# Exploratory receipt-score recoverability feasibility, v1",
        "",
        SCOPE,
        "",
        "The exact saved floats are the objects audited. Formal receipt labels are exposed to the oracle calculations. "
        "No selected threshold or separating weights are returned. The 48 contexts are shared across both checkpoints; "
        "factorial panels and renderers do not create independent narratives.",
        "",
        "## Mixed512: complete correction panels",
        "",
        "Every row uses all four receipt cells within each of 768 panels (3,072 rows), matching context, I, M, world and name map.",
        "",
        "| Model | Format | B1 fixed-positive scalar ceiling | B2 fixed-positive scalar ceiling | Both fixed-positive scalar-perfect | Both either-orientation scalar-perfect | 2D B1 / B2 feasible | Both 2D-feasible |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in MODELS:
        for fmt in FORMATS:
            r = result["models"][model]["arms"]["Mixed512"][fmt]["all_correction"]
            h, both = r["heads"], r["both_receipts"]
            ceilings = [
                100 * h[n]["panel_cutoff_oracle_max_correct_rows"] / r["rows"] for n in LABELS
            ]
            lines.append(
                f"| {model} | {fmt} | {ceilings[0]:.4f}% | {ceilings[1]:.4f}% | "
                f"{both['panel_scalar_cutoffs_perfect_panels']}/768 | "
                f"{both['panel_scalar_either_orientation_perfect_panels']}/768 | "
                f"{h['B1']['joint_2d_linearly_separable_panels']} / {h['B2']['joint_2d_linearly_separable_panels']} | "
                f"{both['panel_2d_affine_separators_feasible_panels']}/768 |"
            )
    lines += [
        "",
        "## What is bounded",
        "",
        "Scalar ceilings count the best possible correctly oriented cutoff independently in every four-cell panel. "
        "They include both constant classifiers and keep ties together. Every orientation-preserving monotonic "
        "recalibration followed by a cutoff is covered by these partitions. The output also retains the weaker global and per-context cutoff maxima, "
        "the observed strict-zero decisions, and exact 2/3/4-correct panel histograms. These are optimistic, label-exposed "
        "finite-bank bounds; the panel cutoff is allowed to depend on the matched formal state.",
        "",
        "A separate scalar control permits either orientation: it takes the maximum cutoff count on the original "
        "scores and on their negatives, without returning a sign or cutoff. The global bound permits one sign and "
        "cutoff for the entire stratum; the context bound chooses one sign and cutoff per context; the panel bound "
        "chooses each per four-cell panel. Fixed-positive, either-orientation scalar and arbitrary 2D affine "
        "perfect-separation counts are nested. Compare either-orientation scalar with free-affine 2D to distinguish "
        "the additional score coordinate from polarity reversal; the fixed-positive bound retains the named calibration question.",
        "",
        "For the 2D check, each cell is the point (B1 margin, B2 margin). For each intended bit, the positive and negative "
        "classes each contain two points. Their closed segments are disjoint exactly when a strict affine separator exists. "
        "Orientation and closed-segment intersection use exact Fraction(float) arithmetic, including shared points, "
        "collinearity and touching. No tolerance, separator estimation or pooled feasibility claim is used. "
        "Different targets and panels may require different separators, with either orientation. "
        "Feasibility guarantees no margin or robustness to changing the saved scores.",
        "",
        "Joint separability can coexist with poor separate scalar heads. A failed 2D check rules out a perfect affine "
        "readout of these two scores on that panel. It does not establish loss of information, failure of a nonlinear "
        "readout, geometry of the full activation space or an internal mechanism. A successful check does not provide "
        "a shared correction or evidence of generalization.",
        "",
        "All bounds concern receipt-factor reconstruction. They do not bound the externally folded final verdict: "
        "other factor errors can compensate, and a wrong receipt can leave a particular verdict unchanged. "
        "All defined arms, supported renderers, easy/hard/all strata and 48 context summaries are retained in [results.json.gz](results.json.gz); "
        "Offset remains A/B only. C remains a bundled presentation change and human semantic review remains outstanding. "
        "The original primary and completed results are unchanged. No significance test, confidence interval or new primary is introduced.",
        "",
        "## Provenance",
        "",
        "The raw replay rows and predictions are verified against the completed replay manifest and native completion evidence. "
        "The earlier receipt-sensitivity producer's hash-bound stdlib NPZ reader, complete-roster validator and "
        "strict-zero/fold checks are reused. This producer is therefore not an independent raw-score audit. "
        "Geometry and cutoff feasibility are computed from the frozen raw scores, without reading saved metric results. "
        "The manifest binds this producer, the reused helper, all source inputs and output bytes.",
        "",
    ]
    return "\n".join(lines)


def write_new(path, value):
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    if str(path).endswith(".gz"):
        buffer = io.BytesIO()
        # GzipFile fixes OS=255; Python 3.11 gzip.compress(mtime=0) can vary by OS.
        with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as compressed:
            compressed.write(raw)
        raw = buffer.getvalue()
    with Path(path).open("xb") as stream:
        stream.write(raw)


def run(bundle, output, *, allow_test_fixture=False):
    output = Path(output).resolve()
    require(not output.exists(), "Output must be a new path")
    source = Path(__file__).resolve()
    helper_path = source.with_name(HELPER_NAME)
    require(digest(helper_path) == HELPER_SHA256, "Reused validation helper changed")
    helper = runpy.run_path(str(helper_path))
    bundle, inputs = helper["verify_bundle"](bundle, allow_test_fixture=allow_test_fixture)
    source_hash = digest(source)
    result = {
        "schema": "receipt-recoverability-feasibility-v1",
        "scope": SCOPE,
        "post_hoc": True,
        "descriptive_only": True,
        "oracle_uses_exposed_factor_labels": True,
        "new_model_calls": 0,
        "classifier_fits": 0,
        "separators_estimated": 0,
        "deployed_cutoffs": 0,
        "current_qualification_outputs_read": False,
        "models": {},
    }
    roster = None
    for model in MODELS:
        rows = helper["read_json"](bundle / "data" / model / "rows.json.gz")["rows"]
        identity = helper["validate_rows"](rows)
        require(roster is None or identity == roster, "Checkpoint formal rosters differ")
        roster = identity
        scores, checked = helper["load_scores"](bundle / "data" / model / "predictions.npz", rows)
        panels = build_panels(rows, scores)
        result["models"][model] = {
            "saved_rows_validated": len(rows),
            "margin_scalars_and_decisions_checked": checked,
            "arms": analyse(panels),
            "offset_Ahalf_local_feasibility_control": offset_control(panels),
        }
    _, final_inputs = helper["verify_bundle"](bundle, allow_test_fixture=allow_test_fixture)
    require(
        inputs == final_inputs
        and digest(source) == source_hash
        and digest(helper_path) == HELPER_SHA256,
        "Source/input changed during computation",
    )
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "results.json.gz", result)
    with (output / "README.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown(result))
    manifest = {
        "schema": "receipt-recoverability-feasibility-manifest-v1",
        "status": "complete",
        "created_at": datetime.now(UTC).isoformat(),
        "source_sha256": source_hash,
        "reused_validation_helper": {
            "name": HELPER_NAME,
            "sha256": HELPER_SHA256,
            "independent_raw_score_audit": False,
        },
        "input_bundle_manifest_sha256": inputs["manifest.json"],
        "inputs_sha256": inputs,
        "outputs": {
            name: {"bytes": (output / name).stat().st_size, "sha256": digest(output / name)}
            for name in ("results.json.gz", "README.md")
        },
        "new_model_calls": 0,
        "classifier_fits": 0,
        "separators_estimated": 0,
        "deployed_cutoffs": 0,
    }
    write_new(output / "manifest.json", manifest)
    return manifest


def verified_output_members(directory, manifest, role):
    outputs = manifest.get("outputs")
    require(
        isinstance(outputs, dict) and set(outputs) == {"results.json.gz", "README.md"},
        "Wrong " + role + " output inventory",
    )
    members = {}
    for name, record in outputs.items():
        member = Path(directory) / name
        require(
            isinstance(record, dict)
            and set(record) == {"bytes", "sha256"}
            and not member.is_symlink()
            and member.is_file(),
            "Changed or missing " + role + " member: " + name,
        )
        raw = member.read_bytes()
        require(
            len(raw) == record["bytes"] and hashlib.sha256(raw).hexdigest() == record["sha256"],
            "Changed or missing " + role + " member: " + name,
        )
        members[name] = raw
    return members


def verify_expected(expected, actual_manifest, actual_output):
    """Verify both runs' raw hashes; compare bindings and uncompressed content."""
    expected = Path(expected).resolve()
    manifest_path = expected / "manifest.json" if expected.is_dir() else expected
    saved = json.loads(manifest_path.read_bytes())
    require(
        isinstance(saved, dict)
        and saved.get("schema") == "receipt-recoverability-feasibility-manifest-v1"
        and saved.get("status") == "complete",
        "Invalid expected manifest",
    )
    before = verified_output_members(manifest_path.parent, saved, "expected")
    after = verified_output_members(Path(actual_output).resolve(), actual_manifest, "actual")
    require(before["README.md"] == after["README.md"], "Expected README bytes differ")
    require(
        gzip.decompress(before["results.json.gz"]) == gzip.decompress(after["results.json.gz"]),
        "Expected decompressed result JSON bytes differ",
    )
    require(
        {k: v for k, v in saved.items() if k not in ("created_at", "outputs")}
        == {k: v for k, v in actual_manifest.items() if k not in ("created_at", "outputs")},
        "Expected source/helper/input bindings differ",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected",
        type=Path,
        help="Match existing bindings, decompressed JSON and README; allow time/compression differences",
    )
    args = parser.parse_args()
    manifest = run(args.bundle, args.output)
    if args.expected is not None:
        verify_expected(args.expected, manifest, args.output)
    print(json.dumps({"status": manifest["status"], "output": str(args.output.resolve())}))


if __name__ == "__main__":
    main()
