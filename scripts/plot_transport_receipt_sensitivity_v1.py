"""Plot audited exploratory within-panel receipt ranks, not pooled AUROC."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

MODELS = ("llama", "qwen")
HEADS = ("B1", "B2")
FORMATS = ("A", "B", "C")
RANK_KEY = "within_panel_pairwise_rank_fraction_half_credit_ties"
SCOPE = (
    "Exploratory post hoc figure of Mixed512 all-correction within-panel pairwise "
    "rank fractions, stratified by matched context, I, M, world and name map. "
    "Not pooled AUROC, task accuracy, fresh confirmation or a causal mechanism. "
    "No confidence intervals; 768 dependent four-cell panels per format in 48 contexts."
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def plot(diagnostic, audit, audit_source, output):
    diagnostic, audit, audit_source, output = (
        Path(p).resolve() for p in (diagnostic, audit, audit_source, output)
    )
    require(
        not output.exists()
        and not output.is_relative_to(diagnostic)
        and not diagnostic.is_relative_to(output),
        "Use a fresh figure directory separate from bound diagnostic",
    )
    manifest_path, result_path = diagnostic / "manifest.json", diagnostic / "results.json.gz"
    manifest, review = read_json(manifest_path), read_json(audit)
    require(
        manifest.get("schema") == "transport-receipt-sensitivity-manifest-v1"
        and manifest.get("status") == "complete"
        and manifest.get("post_hoc") is True
        and manifest.get("new_model_calls")
        == manifest.get("classifier_fits")
        == manifest.get("thresholds_selected")
        == 0
        and manifest.get("current_qualification_outputs_read") is False,
        "Require complete exploratory Nov29-only diagnostic",
    )
    require(
        review.get("schema") == "independent-receipt-sensitivity-core-audit-v1"
        and review.get("status") == "pass"
        and review.get("fields_compared") == 13728
        and type(review.get("maximum_absolute_difference")) in (int, float)
        and math.isfinite(review["maximum_absolute_difference"])
        and review["maximum_absolute_difference"] <= 1e-10
        and review.get("diagnostic_manifest_sha256") == digest(manifest_path)
        and review.get("auditor_sha256") == digest(audit_source),
        "Require matching passing independent aggregate/rank audit",
    )
    require(
        manifest["output_sha256"].get("results.json.gz") == digest(result_path),
        "Bound diagnostic results changed",
    )
    result = read_json(result_path)
    require(
        result.get("schema") == "transport-receipt-sensitivity-v1"
        and result.get("post_hoc") is True
        and result.get("descriptive_only") is True
        and result.get("current_qualification_outputs_read") is False,
        "Wrong scientific scope",
    )
    numbers = []
    for model in MODELS:
        control = result["controls"][model]
        require(
            control["all_receipt_cells_complete"] is True
            and control["all_format_counterparts_complete"] is True
            and control["encoded_ID_state_bijection_checked"] is True
            and control["bound_named_actor_location_mapping_checked"] is True
            and control["contexts"] == 48,
            "Unverified paired cells or semantic metadata",
        )
        for head in HEADS:
            for fmt in FORMATS:
                values = result["models"][model]["arms"]["Mixed512"][fmt]["all_correction"][head]
                require(
                    values["contexts"] == 48
                    and values["receipt_panels"] == 768
                    and values["rows"] == 3072,
                    "Wrong complete all-correction plot denominator",
                )
                point = {
                    "model": model,
                    "head": head,
                    "renderer": fmt,
                    "contexts": 48,
                    "receipt_panels": 768,
                    "rows": 3072,
                }
                for role in ("own", "other"):
                    rank = values["all_four_cell_rank_diagnostics"][role]
                    require(
                        rank["within_panel_pairwise_comparisons"] == 3072
                        and all(
                            type(rank[k]) is int and rank[k] >= 0
                            for k in ("positive", "negative", "exact_zero")
                        )
                        and sum(rank[k] for k in ("positive", "negative", "exact_zero")) == 3072,
                        "Wrong rank-comparison census",
                    )
                    fraction = (rank["positive"] + 0.5 * rank["exact_zero"]) / 3072
                    require(
                        type(rank[RANK_KEY]) in (int, float)
                        and math.isfinite(rank[RANK_KEY])
                        and 0 <= fraction <= 1
                        and rank[RANK_KEY] == fraction,
                        "Rank fraction differs from exact comparison counts",
                    )
                    point[role] = {
                        "rank_fraction": fraction,
                        "positive": rank["positive"],
                        "negative": rank["negative"],
                        "exact_zero": rank["exact_zero"],
                        "within_panel_pairwise_comparisons": 3072,
                        "strict_complete_separation_panels": rank[
                            "strict_complete_separation_panels"
                        ],
                    }
                numbers.append(point)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {"own": "#0072B2", "other": "#D55E00"}
    labels = {"llama": "Llama 3.1 8B", "qwen": "Qwen 2.5 7B"}
    heads = {"B1": "B1 · first report record", "B2": "B2 · replacement record"}
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    ):
        figure, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), sharex=True, sharey=True)
        figure.subplots_adjust(
            left=0.09, right=0.97, bottom=0.25, top=0.80, wspace=0.17, hspace=0.34
        )
        figure.suptitle(
            "Own- versus other-record ranking in frozen receipt readouts",
            y=0.97,
            fontsize=16,
            fontweight="bold",
        )
        figure.text(
            0.5,
            0.924,
            "Mixed512 · all correction states · 48 authored contexts · 768 matched panels per format",
            ha="center",
            fontsize=10,
            color="#454545",
        )
        legend = [
            Line2D([], [], color=colors["own"], marker="o", linewidth=2, label="Own record"),
            Line2D(
                [],
                [],
                color=colors["other"],
                marker="s",
                linestyle="--",
                linewidth=2,
                label="Other record",
            ),
        ]
        figure.legend(
            handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.902), ncol=2, frameon=False
        )
        for row, model in enumerate(MODELS):
            for column, head in enumerate(HEADS):
                axis = axes[row, column]
                points = [
                    next(
                        v
                        for v in numbers
                        if v["model"] == model and v["head"] == head and v["renderer"] == fmt
                    )
                    for fmt in FORMATS
                ]
                for role, marker, style in (("own", "o", "-"), ("other", "s", "--")):
                    values = [v[role]["rank_fraction"] for v in points]
                    axis.plot(
                        range(3),
                        values,
                        color=colors[role],
                        marker=marker,
                        linestyle=style,
                        linewidth=2,
                        markersize=6,
                        clip_on=False,
                        zorder=3,
                    )
                    higher = (
                        values[-1]
                        >= points[-1]["other" if role == "own" else "own"]["rank_fraction"]
                    )
                    axis.annotate(
                        f"{values[-1]:.3f}",
                        xy=(2, values[-1]),
                        xytext=(8, 5 if higher else -12),
                        textcoords="offset points",
                        fontsize=9,
                        color=colors[role],
                        clip_on=False,
                    )
                axis.axhline(0.5, color="#9A9A9A", linestyle=":", linewidth=1, zorder=1)
                axis.set_title(labels[model] + " — " + heads[head], loc="left", pad=10)
                axis.set_xlim(-0.12, 2.32)
                axis.set_ylim(0, 1)
                axis.set_xticks(range(3), FORMATS)
                axis.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1.00"])
                axis.tick_params(axis="x", labelbottom=True, length=0, pad=8)
                axis.tick_params(axis="y", length=0, pad=6)
                axis.grid(axis="y", color="#E6E6E6", linewidth=0.7, zorder=0)
                for spine in ("top", "right"):
                    axis.spines[spine].set_visible(False)
                for spine in ("left", "bottom"):
                    axis.spines[spine].set_color("#BDBDBD")
        figure.supylabel("Within-panel pairwise rank fraction", x=0.018, y=0.53, fontsize=11)
        figure.supxlabel("Renderer", y=0.19, fontsize=11)
        figure.text(
            0.09,
            0.137,
            "Four comparisons within each 2×2 receipt panel; ties receive half credit. This is not pooled AUROC.",
            fontsize=9,
            color="#404040",
        )
        figure.text(
            0.09,
            0.110,
            "Panels match context, I, M, world and names; panels are dependent within contexts. No confidence intervals.",
            fontsize=9,
            color="#404040",
        )
        figure.text(
            0.09,
            0.083,
            "Other-record influence is present in A too. Zero margin influence is a diagnostic ideal, not an observed baseline.",
            fontsize=9,
            color="#404040",
        )
        figure.text(
            0.09,
            0.043,
            "Completed 29 November evidence · exploratory post hoc diagnostic · no causal or fresh-confirmation claim",
            fontsize=9,
            color="#666666",
        )
        output.mkdir(parents=True, exist_ok=False)
        try:
            pdf = output / "receipt_rank_comparison.pdf"
            png = output / "receipt_rank_comparison.png"
            figure.savefig(
                pdf,
                metadata={
                    "Title": "Exploratory within-panel receipt ranks",
                    "Subject": SCOPE,
                    "Creator": "plot_transport_receipt_sensitivity_v1.py",
                    "CreationDate": None,
                    "ModDate": None,
                },
            )
            figure.savefig(
                png,
                dpi=240,
                metadata={"Title": "Exploratory within-panel receipt ranks", "Description": SCOPE},
            )
        finally:
            plt.close(figure)
    inputs = {str(path): digest(path) for path in (result_path, manifest_path, audit, audit_source)}
    require(
        inputs[str(result_path)] == manifest["output_sha256"]["results.json.gz"]
        and inputs[str(manifest_path)] == review["diagnostic_manifest_sha256"]
        and inputs[str(audit_source)] == review["auditor_sha256"],
        "Figure source changed during rendering",
    )
    receipt = {
        "schema": "transport-receipt-sensitivity-figure-v1",
        "status": "complete",
        "created_at": datetime.now(UTC).isoformat(),
        "scope": SCOPE,
        "post_hoc": True,
        "arm": "Mixed512",
        "stratum": "all_correction",
        "rank_definition": "Within each matched 2x2 receipt panel, compare its two positive-role margins to its two negative-role margins; four comparisons, half credit for exact ties. Average across 768 panels; no pooled across-panel ranking.",
        "plotted_points": numbers,
        "plotted_fraction_values": 24,
        "axis_limits": [0, 1],
        "confidence_intervals": False,
        "input_sha256": inputs,
        "plot_source_sha256": digest(__file__),
        "independent_audit_fields_compared": review["fields_compared"],
        "independent_audit_maximum_absolute_difference": review["maximum_absolute_difference"],
        "matplotlib_version": matplotlib.__version__,
        "outputs_sha256": {path.name: digest(path) for path in (pdf, png)},
        "new_model_calls": 0,
        "classifier_fits": 0,
        "current_qualification_outputs_read": False,
    }
    with (output / "source_receipt.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--audit-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = plot(args.diagnostic, args.audit, args.audit_source, args.output)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "plotted_fraction_values": receipt["plotted_fraction_values"],
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
