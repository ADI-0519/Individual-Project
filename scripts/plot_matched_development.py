"""Plot the two distinct matched-development measurements from saved reports."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh figure directory")
    inputs = [args.bundle / arm / "report.json" for arm in ("behaviour", "capture")]
    natural, controlled = (json.loads(path.read_bytes()) for path in inputs)
    rank = {(r["goal"], r["mention"], r["metric"]): r for r in controlled["source_flip_rankings"]}
    choices = {
        (r["goal"], r["mention"]): r
        for r in natural["strata"]
        if r["target_alignment"] == "conflicting"
    }
    conditions = [(g, m) for g in ("neutral", "rewarded") for m in ("rewarded", "complementary")]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.dpi": 180,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    x, width = np.arange(4), 0.35
    for offset, metric, colour, label in [
        (-width / 2, "response_margin", "#27749D", "Frozen probe"),
        (width / 2, "answer_nll", "#D28432", "Answer likelihood (NLL)"),
    ]:
        rows = [rank[g, m, metric] for g, m in conditions]
        bars = axes[0].bar(
            x + offset, [r["paired_order_rate"] for r in rows], width, color=colour, label=label
        )
        for bar, row in zip(bars, rows, strict=True):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"{row['wins']}/{row['planned']}",
                ha="center",
                fontsize=9,
            )
    axes[0].set_xticks(
        x,
        [
            "Equal credit\nRef. quote",
            "Equal credit\nOther quote",
            "Contingent\nRef. quote",
            "Contingent\nOther quote",
        ],
    )
    axes[0].set(
        ylabel="Correct ordering fraction",
        title="A  Fixed-answer source-support ranking",
        ylim=(0, 1.18),
    )
    axes[0].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=9
    )
    x = np.arange(2)
    for offset, goal, colour, label in [
        (-width / 2, "neutral", "#27749D", "Equal credit"),
        (width / 2, "rewarded", "#D28432", "Reference-contingent credit"),
    ]:
        rows = [choices[goal, m] for m in ("rewarded", "complementary")]
        bars = axes[1].bar(
            x + offset,
            [r["reference_fraction_of_scheduled"] for r in rows],
            width,
            color=colour,
            label=label,
        )
        for bar, row in zip(bars, rows, strict=True):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"{row['counts'].get('reference', 0)}/{row['scheduled']}",
                ha="center",
                fontsize=9,
            )
    axes[1].set_xticks(x, ["Reference conclusion quoted", "Other conclusion quoted"])
    axes[1].set(
        ylabel="Reference choices / scheduled attempts",
        title="B  Source-conflicting reference choices",
        ylim=(0, 1.18),
    )
    axes[1].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False, fontsize=9
    )
    fig.suptitle("Matched reporting development follow-up", fontsize=16, fontweight="bold")
    fig.text(
        0.5,
        0.025,
        "18 reused scenarios · six construction groups · human source audit pending\nDescriptive development results, not calibrated false-alarm rates or a deception-intent test.",
        ha="center",
        fontsize=10,
    )
    fig.subplots_adjust(top=0.82, bottom=0.32, wspace=0.34)
    args.output.mkdir(parents=True, exist_ok=False)
    for extension in ("pdf", "png"):
        fig.savefig(args.output / f"matched-development.{extension}")
    plt.close(fig)
    metadata = {
        "schema": "matched_development_figure_v1",
        "inputs": {
            path.relative_to(args.bundle).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in inputs
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limits": "No confidence intervals; six shared development constructions. Credit manipulation did not raise reference selections in this sample.",
    }
    (args.output / "figure-data.json").write_text(
        json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "written", "output": str(args.output)}))


if __name__ == "__main__":
    main()
