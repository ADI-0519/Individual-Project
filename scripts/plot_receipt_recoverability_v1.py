"""Plot label-exposed panel-local receipt-score feasibility, not deployed accuracy."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

MODELS = ("llama", "qwen")
FORMATS = ("A", "B", "C")
COUNTS = (
    (
        "panel_scalar_cutoffs_perfect_panels",
        "Scalar cutoff\nfixed positive orientation",
        "#0072B2",
    ),
    (
        "panel_scalar_either_orientation_perfect_panels",
        "Scalar cutoff\neither orientation",
        "#A55B00",
    ),
    (
        "panel_2d_affine_separators_feasible_panels",
        "Joint two-score vector\naffine separation",
        "#16744A",
    ),
)
SCOPE = (
    "Exploratory post hoc, label-exposed panel-local oracle feasibility of both "
    "receipt bits using Mixed512 all-correction frozen scores. Each target and "
    "panel may use a different cutoff or affine separator. Not fitted or "
    "deployable accuracy, final-verdict performance, a shared correction, a "
    "generation result, or evidence of generalization. No inferential error bars."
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
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def member(root, relative):
    path = root / relative
    require(
        not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(root),
        "Missing, linked or escaping input: " + str(path),
    )
    return path


def verify_inputs(diagnostic, bundle, source):
    """Rehash diagnostic, producer/helper sources and bound completed raw inputs."""
    manifest_path = member(diagnostic, "manifest.json")
    manifest = read_json(manifest_path)
    require(
        manifest.get("schema") == "receipt-recoverability-feasibility-manifest-v1"
        and manifest.get("status") == "complete"
        and all(
            manifest.get(field) == 0
            for field in (
                "new_model_calls",
                "classifier_fits",
                "separators_estimated",
                "deployed_cutoffs",
            )
        ),
        "Require complete no-fit recoverability diagnostic",
    )
    producer = member(source.parent, "diagnose_receipt_recoverability_v1.py")
    helper = member(source.parent, "diagnose_transport_receipt_sensitivity_v1.py")
    require(
        digest(producer) == manifest.get("source_sha256")
        and manifest.get("reused_validation_helper", {}).get("name") == helper.name
        and digest(helper) == manifest["reused_validation_helper"].get("sha256")
        and manifest["reused_validation_helper"].get("independent_raw_score_audit") is False,
        "Diagnostic producer/helper source bindings differ",
    )
    paths = [source, producer, helper, manifest_path]
    outputs = manifest.get("outputs")
    require(
        isinstance(outputs, dict) and set(outputs) == {"results.json.gz", "README.md"},
        "Wrong diagnostic output inventory",
    )
    for name, record in outputs.items():
        path = member(diagnostic, name)
        require(
            isinstance(record, dict)
            and set(record) == {"bytes", "sha256"}
            and path.stat().st_size == record["bytes"]
            and digest(path) == record["sha256"],
            "Diagnostic member binding differs: " + name,
        )
        paths.append(path)

    raw_manifest_path = member(bundle, "manifest.json")
    raw_manifest = read_json(raw_manifest_path)
    require(
        raw_manifest.get("schema") == "transport-saved-score-replay-bundle-v1"
        and raw_manifest.get("test_fixture") is False
        and raw_manifest.get("new_model_calls") == raw_manifest.get("classifier_fits") == 0,
        "Require completed production transport replay bundle",
    )
    raw_bindings = {"manifest.json": digest(raw_manifest_path)}
    paths.append(raw_manifest_path)
    relative_names = [
        f"data/{model}/{name}" for model in MODELS for name in ("rows.json.gz", "predictions.npz")
    ] + ["evidence/native-references.json.gz"]
    for relative in relative_names:
        path = member(bundle, relative)
        record = raw_manifest.get("members", {}).get(relative, {})
        actual_hash = digest(path)
        require(
            path.stat().st_size == record.get("bytes") and actual_hash == record.get("sha256"),
            "Completed raw input binding differs: " + relative,
        )
        raw_bindings[relative] = actual_hash
        paths.append(path)
    native = read_json(bundle / "evidence/native-references.json.gz")
    require(
        native.get("state", {}).get("status") == "complete_audited"
        and native.get("latent_audit_receipt", {}).get("status")
        == native.get("prose_audit_receipt", {}).get("status")
        == "pass"
        and raw_bindings == manifest.get("inputs_sha256")
        and raw_bindings["manifest.json"] == manifest.get("input_bundle_manifest_sha256"),
        "Diagnostic is not bound to the completed audited raw bundle",
    )
    return manifest, {str(path): digest(path) for path in paths}


def plotted_counts(result):
    require(
        result.get("schema") == "receipt-recoverability-feasibility-v1"
        and result.get("post_hoc") is True
        and result.get("descriptive_only") is True
        and result.get("oracle_uses_exposed_factor_labels") is True
        and result.get("current_qualification_outputs_read") is False
        and all(
            result.get(field) == 0
            for field in (
                "new_model_calls",
                "classifier_fits",
                "separators_estimated",
                "deployed_cutoffs",
            )
        )
        and set(result.get("models", {})) == set(MODELS),
        "Wrong diagnostic scientific scope",
    )
    points = []
    for model in MODELS:
        for fmt in FORMATS:
            values = result["models"][model]["arms"]["Mixed512"][fmt]["all_correction"]
            require(
                values["contexts"] == 48
                and values["receipt_panels"] == 768
                and values["rows"] == 3072,
                "Wrong all-correction denominator",
            )
            local = values["per_context"]
            require(
                len(local) == 48
                and {row["group_id"] for row in local}
                == {f"transport_{index:02d}" for index in range(48)}
                and all(
                    row["contexts"] == 1 and row["receipt_panels"] == 16 and row["rows"] == 64
                    for row in local
                ),
                "Wrong complete context census",
            )
            point = {
                "model": model,
                "renderer": fmt,
                "contexts": values["contexts"],
                "receipt_panels": values["receipt_panels"],
                "rows": values["rows"],
                "counts": {},
                "percentages": {},
            }
            ordered = []
            for key, _, _ in COUNTS:
                count = values["both_receipts"][key]
                require(
                    type(count) is int
                    and 0 <= count <= 768
                    and all(
                        type(row["both_receipts"][key]) is int
                        and 0 <= row["both_receipts"][key] <= 16
                        for row in local
                    )
                    and sum(row["both_receipts"][key] for row in local) == count,
                    "Aggregate/per-context plotted counts differ: " + key,
                )
                point["counts"][key] = count
                point["percentages"][key] = 100 * count / values["receipt_panels"]
                ordered.append(count)
            require(ordered == sorted(ordered), "Nested feasibility bounds are inconsistent")
            points.append(point)
    return points


def plot(diagnostic, output, bundle):
    diagnostic, output, bundle = (Path(path).resolve() for path in (diagnostic, output, bundle))
    source = Path(__file__).resolve()
    require(
        not output.exists()
        and all(
            not output.is_relative_to(root) and not root.is_relative_to(output)
            for root in (diagnostic, bundle)
        ),
        "Use a new figure directory separate from diagnostic and completed raw bundle",
    )
    manifest, inputs = verify_inputs(diagnostic, bundle, source)
    points = plotted_counts(read_json(diagnostic / "results.json.gz"))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    output_names = ("receipt_recoverability.pdf", "receipt_recoverability.png")
    labels = {"llama": "Llama 3.1 8B", "qwen": "Qwen 2.5 7B"}
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    ):
        figure, axes = plt.subplots(1, 2, figsize=(11.8, 6.8), sharey=True)
        figure.subplots_adjust(left=0.08, right=0.98, bottom=0.29, top=0.75, wspace=0.13)
        figure.suptitle("Panel-local oracle feasibility", y=0.97, fontsize=18, fontweight="bold")
        figure.text(
            0.5,
            0.92,
            "Both receipt bits perfectly recoverable within the same four-cell panel",
            ha="center",
            fontsize=11,
        )
        figure.text(
            0.5,
            0.882,
            "Mixed512 · all correction states · 48 shared contexts · 768 panels per renderer\n"
            "Bar labels are counts out of 768 panels.",
            ha="center",
            fontsize=9,
            color="#454545",
        )
        figure.legend(
            handles=[Patch(facecolor=color, label=label) for _, label, color in COUNTS],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.85),
            ncol=3,
            frameon=False,
            columnspacing=2.0,
            fontsize=9,
        )
        width = 0.24
        for axis, model in zip(axes, MODELS, strict=True):
            model_points = [
                next(
                    point
                    for point in points
                    if point["model"] == model and point["renderer"] == fmt
                )
                for fmt in FORMATS
            ]
            for series, (key, _, color) in enumerate(COUNTS):
                positions = [index + (series - 1) * width for index in range(3)]
                percentages = [point["percentages"][key] for point in model_points]
                bars = axis.bar(positions, percentages, width=width * 0.94, color=color, zorder=3)
                for bar, point in zip(bars, model_points, strict=True):
                    height = bar.get_height()
                    inside = height >= 85
                    axis.annotate(
                        str(point["counts"][key]),
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, -5 if inside else 4),
                        textcoords="offset points",
                        ha="center",
                        va="top" if inside else "bottom",
                        fontsize=8,
                        color="white" if inside else color,
                        fontweight="bold",
                    )
            axis.set_title(labels[model], loc="left", pad=12, fontweight="bold")
            axis.set_xlim(-0.55, 2.55)
            axis.set_ylim(0, 100)
            axis.set_xticks(range(3), FORMATS)
            axis.set_yticks(range(0, 101, 20))
            axis.set_xlabel("Renderer", labelpad=9)
            axis.tick_params(length=0, pad=6)
            axis.grid(axis="y", color="#E2E2E2", linewidth=0.7, zorder=0)
            for spine in ("top", "right"):
                axis.spines[spine].set_visible(False)
            for spine in ("left", "bottom"):
                axis.spines[spine].set_color("#BDBDBD")
        axes[0].set_ylabel("Panels with both receipt bits perfectly recoverable (%)", labelpad=9)
        for y, line in (
            (
                0.192,
                "Oracle uses exposed labels; cutoffs or separators may differ by target and panel.",
            ),
            (
                0.158,
                "Either-orientation scalar cutoffs control for the joint affine readout's freedom to reverse polarity.",
            ),
            (
                0.124,
                "Dependent panels within 48 contexts; descriptive finite-bank counts, without inferential error bars.",
            ),
            (
                0.076,
                "No shared correction or generation result. Not fitted/deployable accuracy or final-verdict performance.",
            ),
            (
                0.041,
                "Completed 29 November scores · exploratory post hoc feasibility · no generalization claim",
            ),
        ):
            figure.text(0.08, y, line, fontsize=9, color="#454545")

        _, before_write = verify_inputs(diagnostic, bundle, source)
        require(before_write == inputs, "Source or bound inputs changed before figure writes")
        output.mkdir(parents=True, exist_ok=False)
        try:
            for name in output_names:
                path = output / name
                with path.open("xb") as stream:
                    if path.suffix == ".pdf":
                        figure.savefig(
                            stream,
                            format="pdf",
                            metadata={
                                "Title": "Panel-local oracle feasibility",
                                "Subject": SCOPE,
                                "Creator": source.name,
                                "CreationDate": None,
                                "ModDate": None,
                            },
                        )
                    else:
                        figure.savefig(
                            stream,
                            format="png",
                            dpi=240,
                            metadata={
                                "Title": "Panel-local oracle feasibility",
                                "Description": SCOPE,
                            },
                        )
        finally:
            plt.close(figure)
    _, after = verify_inputs(diagnostic, bundle, source)
    require(after == inputs, "Source or bound inputs changed during rendering")
    receipt = {
        "schema": "receipt-recoverability-figure-v1",
        "status": "complete",
        "created_at": datetime.now(UTC).isoformat(),
        "scope": SCOPE,
        "post_hoc": True,
        "descriptive_only": True,
        "oracle_uses_exposed_factor_labels": True,
        "arm": "Mixed512",
        "stratum": "all_correction",
        "plotted_points": points,
        "plotted_count_values": len(points) * len(COUNTS),
        "series": [{"field": key, "label": label, "color": color} for key, label, color in COUNTS],
        "y_axis_limits_percent": [0, 100],
        "confidence_intervals": False,
        "input_sha256": inputs,
        "plot_source_sha256": inputs[str(source)],
        "diagnostic_manifest_sha256": inputs[str(diagnostic / "manifest.json")],
        "diagnostic_producer_sha256": manifest["source_sha256"],
        "completed_bundle_manifest_sha256": manifest["input_bundle_manifest_sha256"],
        "matplotlib_version": matplotlib.__version__,
        "outputs": {
            name: {"bytes": (output / name).stat().st_size, "sha256": digest(output / name)}
            for name in output_names
        },
        "new_model_calls": 0,
        "classifier_fits": 0,
        "separators_estimated": 0,
        "deployed_cutoffs": 0,
        "current_qualification_outputs_read": False,
    }
    with (output / "source_receipt.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs/results/transport-2026-11-29/replay",
        help="Completed raw replay bundle; checked against diagnostic bindings before and after",
    )
    args = parser.parse_args()
    receipt = plot(args.diagnostic, args.output, args.bundle)
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "plotted_count_values": receipt["plotted_count_values"],
                "output": str(args.output.resolve()),
            }
        )
    )


if __name__ == "__main__":
    main()
