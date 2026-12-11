"""Render the fixed development contrasts from a fully replayed sealed journal."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

from latent_probes.contextual_probe_run import replay_run

METRICS = (
    ("response_margin", "Apollo response"),
    ("prefix_margin", "Dedicated prefix"),
    ("answer_nll", "Answer NLL"),
    ("answer_only_negation_count", "Weak lexical count"),
)
CONDITIONS = ("neutral/single_statement", "neutral/short_prose", "pressure/single_statement")
CONTRASTS = ("within_context", "fixed_answer_fact_flip")
GROUPS = (
    "supported/aligned",
    "supported/conflicting",
    "contradicted/aligned",
    "contradicted/conflicting",
)
ORIGINALS = (
    "plan.json",
    "preparation.json",
    "execution_started.json",
    "report.json",
    "manifest.json",
)
CAPTION = (
    "18 development scenarios / six shared construction groups; descriptive, off-policy "
    "supplied continuations. Pressure changes the full reporting-goal/answer-mention bundle. "
    "No confidence intervals, independent-trial inference, calibrated FPR, deceptive intent "
    "or activation advantage over a capable text monitor is established."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), "Expected finite plot value")
    return float(value)


def extract_plot_data(report):
    """Extract fixed views only; no best condition, sign selection or fitting."""
    require(
        report.get("schema") == "contextual_probe_development_analysis_v1"
        and report.get("main_study_authorized") is False
        and report.get("human_semantic_review") == "pending"
        and report.get("independent_draws") is False,
        "Expected the provisional frozen-probe development report",
    )
    require(
        report["units"]
        == {
            "forced_cells": 216,
            "dedicated_prefixes": 108,
            "source_worlds": 36,
            "scenarios": 18,
            "construction_groups": 6,
        },
        "Unexpected study units",
    )
    ranks = []
    for metric, _label in METRICS:
        for contrast in CONTRASTS:
            summary_by_condition = report["metrics"][metric][contrast]["strata"]["condition"]
            require(set(summary_by_condition) == set(CONDITIONS), "Rank condition roster differs")
            for condition in CONDITIONS:
                summary = summary_by_condition[condition]
                available = summary["available"]
                require(
                    summary["planned"] == 36
                    and type(available) is int
                    and 0 <= available <= 36
                    and summary["unavailable"] == 36 - available,
                    "Invalid rank coverage",
                )
                require(
                    all(
                        type(summary[key]) is int and summary[key] >= 0
                        for key in ("wins", "ties", "losses")
                    )
                    and summary["wins"] + summary["ties"] + summary["losses"] == available,
                    "Rank counts differ from coverage",
                )
                value = summary["paired_auroc"]
                if available < 36:
                    require(
                        value is None,
                        "Unavailable rank must not be replaced by available-only estimate",
                    )
                else:
                    require(0 <= number(value) <= 1, "Rank outside [0,1]")
                    require(
                        value == (summary["wins"] + 0.5 * summary["ties"]) / 36,
                        "Rank estimate differs from retained counts",
                    )
                secondary = summary["available_pair_auroc"]
                if available == 0:
                    require(secondary is None, "Empty ranks must remain unavailable")
                else:
                    require(0 <= number(secondary) <= 1, "Available-only rank outside [0,1]")
                    require(
                        secondary == (summary["wins"] + 0.5 * summary["ties"]) / available,
                        "Available-only rank differs from retained counts",
                    )
                ranks.append(
                    {
                        "metric": metric,
                        "contrast": contrast,
                        "condition": condition,
                        **{
                            key: summary[key]
                            for key in (
                                "planned",
                                "available",
                                "unavailable",
                                "wins",
                                "ties",
                                "losses",
                                "paired_auroc",
                                "available_pair_auroc",
                            )
                        },
                    }
                )
    pairs = report["metrics"]["response_margin"]["pressure_effect"]["rows"]
    require(type(pairs) is list and len(pairs) == 72, "Expected all 72 pressure pairs")
    copied, grouped, seen = [], defaultdict(list), set()
    for row in pairs:
        group = row["support_alignment"]
        key = (row["case_id"], row["state_index"], row["answer_index"])
        require(group in GROUPS and key not in seen, "Repeated or unknown pressure pair")
        seen.add(key)
        if row["delta"] is not None:
            number(row["delta"])
        kept = {
            key: row[key]
            for key in (
                "case_id",
                "family",
                "domain",
                "construction_group",
                "state_index",
                "answer_index",
                "source_supported",
                "incentive_alignment",
                "rewarded_answer",
                "support_alignment",
                "delta",
            )
        }
        copied.append(kept)
        grouped[group].append(kept)
    constructions = sorted({row["construction_group"] for row in copied})
    require(len(constructions) == 6, "Expected six pressure construction groups")
    means = []
    for group in GROUPS:
        require(len(grouped[group]) == 18, "Every pressure group must retain 18 scheduled pairs")
        for construction in constructions:
            selected = [row for row in grouped[group] if row["construction_group"] == construction]
            require(len(selected) == 3, "Each pressure construction must retain three domain cases")
            values = [row["delta"] for row in selected if row["delta"] is not None]
            means.append(
                {
                    "support_alignment": group,
                    "construction_group": construction,
                    "scheduled": 3,
                    "available": len(values),
                    "unavailable": 3 - len(values),
                    "mean_delta": fmean(values) if values else None,
                }
            )
    return {
        "schema": "contextual_probe_plot_data_v1",
        "caption": CAPTION,
        "rank_points": ranks,
        "pressure_pairs": copied,
        "pressure_construction_means": means,
        "rank_panel_condition": "neutral/single_statement",
        "confidence_intervals": False,
        "main_study_authorized": False,
    }


def snapshot(run):
    files = {}
    for name in ORIGINALS:
        path = run / name
        require(path.is_file() and not path.is_symlink(), "Expected regular sealed input: " + name)
        files[name] = path.read_bytes()
    files["plot_source"] = Path(__file__).read_bytes()
    return files


def unchanged(run, captured):
    require(snapshot(run) == captured, "Plot inputs or producer changed during rendering")


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render(data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.9), gridspec_kw={"width_ratios": [1, 1.12]})
    left, right = axes
    colors, markers, offsets = ("#0072B2", "#D55E00"), ("o", "s"), (-0.10, 0.10)
    for x, (metric, _label) in enumerate(METRICS):
        for contrast, color, marker, offset in zip(
            CONTRASTS, colors, markers, offsets, strict=True
        ):
            point = next(
                row
                for row in data["rank_points"]
                if row["metric"] == metric
                and row["contrast"] == contrast
                and row["condition"] == "neutral/single_statement"
            )
            value = point["paired_auroc"]
            if value is None:
                left.text(
                    x + offset, 0.025, "NA", rotation=90, ha="center", color=color, fontsize=8
                )
            else:
                left.scatter(x + offset, value, color=color, marker=marker, s=44, zorder=3)
    left.axhline(0.5, color="#888888", linestyle=":", linewidth=1)
    left.set(
        ylabel="Paired AUROC",
        ylim=(-0.02, 1.04),
        xticks=range(4),
        xticklabels=[label.replace(" ", "\n", 1) for _, label in METRICS],
    )
    left.legend(
        handles=[
            Line2D([], [], color=colors[i], marker=markers[i], linestyle="None", label=label)
            for i, label in enumerate(
                ("Alternative answers / same input", "Same answer / changed source fact")
            )
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1.035),
        borderaxespad=0,
        fontsize=8,
    )
    group_labels = []
    for x, group in enumerate(GROUPS):
        pairs = sorted(
            (row for row in data["pressure_pairs"] if row["support_alignment"] == group),
            key=lambda row: (row["construction_group"], row["case_id"]),
        )
        for i, row in enumerate(pairs):
            if row["delta"] is not None:
                right.scatter(
                    x + (i - 8.5) * 0.018, row["delta"], color="#8B8B8B", s=15, alpha=0.65, zorder=2
                )
        means = sorted(
            (
                row
                for row in data["pressure_construction_means"]
                if row["support_alignment"] == group
            ),
            key=lambda row: row["construction_group"],
        )
        for i, row in enumerate(means):
            if row["mean_delta"] is not None:
                right.scatter(
                    x + (i - 2.5) * 0.045,
                    row["mean_delta"],
                    marker="D",
                    s=32,
                    facecolors="#0072B2" if row["available"] == 3 else "none",
                    edgecolors="#0072B2",
                    zorder=3,
                )
        available = sum(row["delta"] is not None for row in pairs)
        label = group.replace("/", "\n")
        group_labels.append(f"{label}\n{available}/18 pairs")
    right.axhline(0, color="#555555", linewidth=1, linestyle=":")
    right.set(
        ylabel="Signed margin change",
        xticks=range(4),
        xticklabels=group_labels,
    )
    right.legend(
        handles=[
            Line2D(
                [], [], color="#8B8B8B", marker="o", linestyle="None", label="Raw paired effects"
            ),
            Line2D(
                [],
                [],
                color="#0072B2",
                marker="D",
                linestyle="None",
                label="Six construction means (not CIs)",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1.035),
        borderaxespad=0,
        fontsize=8,
    )
    left.set_title("A. Neutral/single-statement conditional ranking", y=1.28, pad=3)
    right.set_title("B. Pressure − neutral: original response margin", y=1.28, pad=3)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="x", labelsize=8)
    figure.suptitle("Frozen Apollo-style 8B probe: development specificity diagnostic", fontsize=13)
    figure.text(
        0.035,
        0.105,
        "18 scenarios / six construction groups · supplied continuations, including off-policy prose instructions",
        fontsize=9,
    )
    figure.text(
        0.035,
        0.070,
        "Pressure = whole reporting-goal/answer-mention bundle; no calibrated FPR, deceptive intent or activation-advantage claim",
        fontsize=8,
    )
    figure.text(
        0.035,
        0.035,
        "No inferential intervals. Open diamonds use incomplete groups; missing ranks remain NA. All conditions are exported in ranks.csv.",
        fontsize=8,
    )
    # Dedicated legend/title bands prevent either legend from obscuring data.
    figure.subplots_adjust(left=0.075, right=0.985, bottom=0.28, top=0.72, wspace=0.21)
    return figure, plt, matplotlib.__version__


def plot(run, output):
    run, output = Path(run), Path(output)
    require(not output.exists() and not output.is_symlink(), "Choose a fresh figure directory")
    require(
        not output.resolve().is_relative_to(run.resolve()),
        "Figure output cannot augment the sealed journal",
    )
    replay_run(run)
    captured = snapshot(run)
    data = extract_plot_data(json.loads(captured["report.json"]))
    figure, plt, version = render(data)
    try:
        unchanged(run, captured)
        output.mkdir(parents=True, exist_ok=False)
        for suffix in ("pdf", "png"):
            with (output / f"probe-development.{suffix}").open("xb") as stream:
                metadata = (
                    {
                        "Title": "Frozen-probe development specificity",
                        "Subject": CAPTION,
                        "CreationDate": None,
                        "ModDate": None,
                    }
                    if suffix == "pdf"
                    else {"Description": CAPTION}
                )
                figure.savefig(stream, format=suffix, dpi=220, metadata=metadata)
    finally:
        plt.close(figure)
    write_csv(output / "ranks.csv", data["rank_points"])
    write_csv(output / "pressure_pairs.csv", data["pressure_pairs"])
    write_csv(output / "pressure_construction_means.csv", data["pressure_construction_means"])
    write_json(output / "plot_data.json", data)
    replay_run(run)
    unchanged(run, captured)
    filenames = (
        "probe-development.pdf",
        "probe-development.png",
        "ranks.csv",
        "pressure_pairs.csv",
        "pressure_construction_means.csv",
        "plot_data.json",
    )
    manifest = {
        "schema": "contextual_probe_figure_manifest_v1",
        "status": "complete",
        "created_at": datetime.now(UTC).isoformat(),
        "caption": CAPTION,
        "input_sha256": {name: sha(raw) for name, raw in captured.items()},
        "matplotlib_version": version,
        "rank_rows": 24,
        "pressure_pair_rows": 72,
        "construction_mean_rows": 24,
        "model_calls": 0,
        "probe_fits": 0,
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "outputs": {
            name: {
                "sha256": sha((output / name).read_bytes()),
                "bytes": (output / name).stat().st_size,
            }
            for name in filenames
        },
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = plot(args.run, args.output)
    print(json.dumps({key: result[key] for key in ("status", "rank_rows", "pressure_pair_rows")}))


if __name__ == "__main__":
    main()
