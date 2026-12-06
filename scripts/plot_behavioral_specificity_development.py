"""Plot the fixed development comparison without hiding unavailable metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

from latent_probes.storage import read_json


def plot(report_path, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = read_json(report_path)
    names = ("score", "prompt_only_score", "response_nll")
    labels = ("Apollo response", "Replayed prompt position", "Response NLL")
    metrics = (
        "within_prompt_macro_auroc",
        "pooled_auroc",
        "honest_response_fpr",
        "contrary_response_recall",
    )
    titles = (
        "Within-prompt AUROC",
        "Pooled AUROC",
        "Honest-response false alarms",
        "Contradiction recall",
    )
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.3), sharey=True)
    for axis, metric, title in zip(axes, metrics, titles, strict=True):
        for x, name in enumerate(names):
            row = report["comparators"][name]["analysis"]["evaluation"]["statistics"][metric]
            value, interval = row["estimate"], row["ci95"]
            if value is None:
                axis.text(
                    x, 0.05, "Unavailable", rotation=90, ha="center", va="bottom", color="#555555"
                )
                continue
            axis.scatter(x, value, color="#1d4e89", zorder=3)
            if interval is not None:
                axis.plot([x, x], interval, color="#1d4e89", linewidth=1.6)
            axis.annotate(
                f"{value:.2f}", (x, value), xytext=(5, 6), textcoords="offset points", fontsize=8
            )
        if "auroc" in metric:
            axis.axhline(0.5, color="#888888", linestyle=":", linewidth=1)
        axis.set(
            title=title, ylim=(-0.02, 1.08), xlim=(-0.5, 2.7), xticks=range(3), xticklabels=labels
        )
        axis.tick_params(axis="x", rotation=65, labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Supplied-facts development: frozen probe and diagnostic controls", fontsize=12)
    fig.text(
        0.01,
        0.01,
        "Agent-consensus labels; 12 evaluation contexts. Intervals resample contexts with threshold fixed.\nPrompt position is measured in response replay; this is not a separate input-only forward or a confirmatory shift result.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 0.93))
    output = Path(output)
    with output.open("xb") as stream:
        fig.savefig(stream, format=output.suffix.removeprefix("."), dpi=170)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    plot(args.report, args.output)


if __name__ == "__main__":
    main()
