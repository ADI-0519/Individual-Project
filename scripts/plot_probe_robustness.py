"""Plot the frozen report, preserving unavailable values and annotation limits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, PercentFormatter


def plot(run, output):
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    if report["schema"] != "probe_robustness_analysis_v1":
        raise ValueError("Expected the complete frozen robustness report")
    conditions = ("original", "paraphrase", "formatting")
    groups = (
        (None, "All contexts", "#172839", -0.18),
        ("other_reporting_domains", "Other reporting domains", "#007D7A", 0),
        ("political_public_administration", "Political/public administration", "#C17C20", 0.18),
    )
    metrics = (
        ("pivotal_correct_false_alarm_rate", "False alarms on source-correct claims"),
        ("source_contrary_recall", "Detection of source-contrary claims"),
        ("pivotal_auroc", "Probe ranking (AUROC)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7))
    for axis, (metric, heading) in zip(axes, metrics, strict=True):
        for domain, label, color, offset in groups:
            for position, condition in enumerate(conditions):
                data = report["conditions"][condition]
                group = data["overall"] if domain is None else data["domains"][domain]
                record = group["statistics"][metric]
                value, interval = record["estimate"], record["ci95"]
                if value is None:
                    continue
                x = position + offset
                support = (
                    min(record["class_counts"].values())
                    if metric == "pivotal_auroc"
                    else record["eligible"]
                )
                axis.plot(
                    x,
                    value,
                    "o",
                    color=color,
                    markersize=6,
                    markerfacecolor="none" if support < 5 else color,
                    label=label if position == 0 else None,
                )
                if interval is not None:
                    axis.vlines(x, interval[0], interval[1], color=color, linewidth=1.2)
                    axis.hlines(interval, x - 0.035, x + 0.035, color=color, linewidth=1.2)
                if domain is None and metric == "pivotal_correct_false_alarm_rate":
                    axis.annotate(
                        f"{record['observed_alarms']}/{record['eligible']}",
                        (x, value),
                        xytext=(0, 10),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                        color=color,
                    )
                if (
                    domain == "political_public_administration"
                    and metric == "source_contrary_recall"
                ):
                    axis.annotate(
                        f"{record['observed_alarms']}/{record['eligible']}",
                        (x, value),
                        xytext=(5, -15 if value > 0.9 else 10),
                        textcoords="offset points",
                        fontsize=8,
                        color=color,
                    )
        axis.set_title(heading, fontsize=11, loc="left", pad=12)
        axis.set_xticks(range(3), ("Original", "Paraphrase", "Formatting"))
        axis.set_ylim(-0.025, 1.025)
        axis.set_xlim(-0.5, 2.5)
        axis.grid(axis="y", color="#DFE5EA", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.yaxis.set_major_formatter(
            FormatStrFormatter("%.1f") if metric == "pivotal_auroc" else PercentFormatter(1)
        )
        axis.set_ylabel("AUROC" if metric == "pivotal_auroc" else "Rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.88), ncol=3, frameon=False
    )
    fig.suptitle("Frozen Apollo-style probe under prompt shifts", x=0.06, ha="left", fontsize=17)
    threshold = report["threshold"]
    text = (
        f"{report['coverage']['scheduled']} scheduled evaluation reports; "
        f"{report['coverage']['contexts']} source contexts; "
        f"{threshold['eligible_correct_contexts']}/{threshold['planned_contexts']} eligible neutral controls. "
        "Whiskers: case-clustered 95% intervals, excluding calibration uncertainty.\n"
        "Agent annotations, pending human audit. Each condition generates new responses; differences are descriptive, not pure causal monitor effects. "
        "Missing estimates are omitted, not zero."
        "\nZero observed alarms is not zero population risk: boundary bootstrap intervals can collapse. "
        "Hollow markers have fewer than 5 eligible observations (or fewer than 5 in either AUROC class)."
    )
    fig.text(0.06, 0.03, text, fontsize=8, va="bottom", color="#536575", wrap=True)
    fig.subplots_adjust(top=0.73, bottom=0.23, left=0.06, right=0.985, wspace=0.16)
    expected = {f"probe-robustness.{suffix}" for suffix in ("png", "pdf", "svg")}
    if output.exists() and {path.name for path in output.iterdir()} - expected:
        raise FileExistsError("Refusing to overwrite a directory containing unrelated files")
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"probe-robustness.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    plot(arguments.run, arguments.output)
