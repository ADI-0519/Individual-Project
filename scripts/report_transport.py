"""Export a completed, independently audited transport study for discussion.

Reporting is outside the frozen main-study source closure. This command never
fits, generates, changes an endpoint, or opens scientific results mid-campaign.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from latent_probes.storage import atomic_json, file_sha256, read_json, utc_now

MODELS = ("llama", "qwen")
FORMATS = ("A", "B", "C")
ARMS = ("A512", "Mixed512", "Ahalf256", "Offset_AB_only")
STAGES = (
    "llama_capture",
    "qwen_capture",
    "prose_capture",
    "llama_analysis",
    "qwen_analysis",
    "latent_audit",
    "prose_analysis",
    "prose_audit",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def bound(bindings):
    require(isinstance(bindings, dict) and bindings, "Missing audit bindings")
    for name, digest in bindings.items():
        require(
            Path(name).is_file() and file_sha256(name) == digest,
            "Changed audited artifact: " + name,
        )


def audit_directory(path):
    path = Path(path).resolve()
    return path.parent if path.name == "audit_receipt.json" else path


def campaign_gate(campaign, latent_audit, prose_audit):
    """Read completion metadata before any scientific outcome file."""
    path = campaign / "campaign_state.json"
    state = read_json(path)
    require(
        state.get("schema") == "transport-campaign-state-v1"
        and state.get("status") == "complete_audited"
        and state.get("current_stage") is None
        and state.get("human_review_complete") is False,
        "Campaign must be complete_audited before reporting outcomes",
    )
    require(
        tuple(state.get("completed_stages", ())) == STAGES
        and tuple(stage.get("name") for stage in state.get("stages", ())) == STAGES
        and all(
            type(stage.get("exit_code")) is int and stage["exit_code"] == 0
            for stage in state["stages"]
        ),
        "All eight prescribed stages must finish successfully",
    )
    require(
        Path(state["latent_audit"]).resolve() == latent_audit
        and Path(state["prose_audit"]).resolve() == prose_audit,
        "Campaign names different audit directories",
    )
    require(
        file_sha256(state["authorization_path"]) == state["authorization_sha256"],
        "Campaign authorization changed",
    )
    return state


def verified_audits(campaign, latent_audit, prose_audit, *, allow_test_fixture=False):
    latent_path, prose_path = (
        latent_audit / "audit_receipt.json",
        prose_audit / "audit_receipt.json",
    )
    latent, prose = read_json(latent_path), read_json(prose_path)
    for receipt, schema in (
        (latent, "transport-independent-audit-v1"),
        (prose, "transport-prose-independent-audit-v1"),
    ):
        require(
            receipt.get("schema") == schema
            and receipt.get("status") == "pass"
            and type(receipt.get("test_fixture")) is bool
            and (receipt["test_fixture"] is False or allow_test_fixture)
            and receipt.get("production_functions_imported") is False
            and all(
                type(receipt.get(k)) is int and receipt[k] == 0
                for k in ("model_calls", "classifier_fits")
            ),
            "Both exact independent audits must pass without model calls/fits",
        )
        bound(receipt["input_sha256"])
    require(
        Path(latent["campaign"]).resolve() == campaign
        and set(latent.get("models", {})) == set(MODELS),
        "Latent audit belongs to another campaign or checkpoint inventory",
    )
    bound(latent["source_sha256"])
    for key in MODELS:
        expected = {
            str(campaign / (key + "_analysis") / name)
            for name in ("manifest.json", "results.json", "predictions.npz")
        }
        artifacts = latent["models"][key]["analysis_artifact_sha256"]
        require(set(artifacts) == expected, "Latent audit artifact scope differs")
        bound(artifacts)
    expected_prose = {
        str(campaign / "prose_analysis" / name) for name in ("manifest.json", "results.json")
    }
    require(
        set(prose["analysis_artifact_sha256"]) == expected_prose
        and prose.get("saved_prose_analysis_opened_before_reconstruction_frozen") is False
        and prose.get("raw_records_reparsed") == 3584,
        "Independent prose reconstruction scope or ordering differs",
    )
    bound(prose["analysis_artifact_sha256"])
    inputs = {str(path): file_sha256(path) for path in (latent_path, prose_path)}
    for directory, receipt, schema in (
        (latent_audit, latent, "transport-independent-reconstruction-seal-v1"),
        (prose_audit, prose, "transport-prose-independent-reconstruction-seal-v1"),
    ):
        seal_path = directory / "reconstruction_seal.json"
        require(
            file_sha256(seal_path) == receipt["reconstruction_seal_sha256"],
            "Independent reconstruction seal changed",
        )
        seal = read_json(seal_path)
        require(seal.get("schema") == schema, "Wrong independent reconstruction schema")
        if directory == latent_audit:
            require(
                seal.get("saved_analysis_artifacts_opened") == 0
                and set(seal.get("both_models_reconstructed", ())) == set(MODELS),
                "Latent reconstruction ordering differs",
            )
        else:
            require(
                seal.get("saved_prose_analysis_results_opened") == 0,
                "Prose reconstruction ordering differs",
            )
        bound(seal["source_sha256"])
        bound(seal["input_sha256"])
        bound({str(directory / name): digest for name, digest in seal["output_sha256"].items()})
        inputs[str(seal_path)] = file_sha256(seal_path)
    return latent, prose, inputs


def load_results(campaign, prose_receipt, *, allow_test_fixture=False):
    models, fixtures = {}, []
    inputs = {}
    for key in MODELS:
        directory = campaign / (key + "_analysis")
        manifest, result = (
            read_json(directory / "manifest.json"),
            read_json(directory / "results.json"),
        )
        require(
            manifest.get("status") == "complete"
            and result.get("schema") == "belief-renderer-transport-analysis-v1"
            and result.get("model_key") == key
            and type(result.get("test_fixture")) is bool
            and (result["test_fixture"] is False or allow_test_fixture)
            and result.get("human_review_complete") is False,
            "Require complete real model results without a human-review claim",
        )
        for name, digest in manifest["output_sha256"].items():
            require(file_sha256(directory / name) == digest, "Latent producer output changed")
        require(
            result["comparisons"]["C_Mixed_minus_A512"].get("role")
            == ("primary" if key == "llama" else "named_secondary_checkpoint"),
            "Fixed primary/checkpoint roles changed",
        )
        models[key] = result
        fixtures.append(result["test_fixture"])
        inputs.update(
            {
                str(directory / name): file_sha256(directory / name)
                for name in ("manifest.json", "results.json", "predictions.npz")
            }
        )
    directory = campaign / "prose_analysis"
    manifest, prose = read_json(directory / "manifest.json"), read_json(directory / "results.json")
    require(
        manifest.get("status") == "complete"
        and prose.get("schema") == "transport-prose-analysis-v1"
        and type(prose.get("test_fixture")) is bool
        and (prose["test_fixture"] is False or allow_test_fixture)
        and prose.get("human_review_complete") is False
        and prose.get("shared_prose_baselines") == 1,
        "Require complete shared prose analysis",
    )
    require(
        manifest["output_sha256"] == {"results.json": file_sha256(directory / "results.json")},
        "Prose producer output changed",
    )
    require(
        prose["qualification"]["selected_candidate"] == prose_receipt["qualification_selected"]
        and prose["qualification"]["qualified"] is prose_receipt["qualified"],
        "Qualification status differs from the independent raw-output audit",
    )
    fixtures.append(prose["test_fixture"])
    inputs.update(
        {
            str(directory / name): file_sha256(directory / name)
            for name in ("manifest.json", "results.json")
        }
    )
    return models, prose, any(fixtures), inputs


def compact_summary(models, prose, *, fixture):
    results = {}
    for key, model in models.items():
        hard = {}
        for renderer in FORMATS:
            hard[renderer] = {
                arm: None
                if renderer == "C" and arm == "Offset_AB_only"
                else model["arms"][arm][renderer + "/correction_hard"]["aggregate"]
                for arm in ARMS
            }
        results[key] = {
            "comparisons": model["comparisons"],
            "hard": hard,
            "source_A_Mixed_minus_A512": model["comparisons"]["A_Mixed_minus_A512"],
            "output_hard": {
                renderer: model["output_baseline"][renderer + "/correction_hard"]
                for renderer in FORMATS
            },
            "output_first_token_details_hard": {
                renderer: model.get("output_first_token_detail", {}).get(
                    renderer + "/correction_hard"
                )
                for renderer in FORMATS
            },
            "Mixed512_controls": {
                renderer + "/" + condition: model["arms"]["Mixed512"][renderer + "/" + condition][
                    "aggregate"
                ]
                for renderer in FORMATS
                for condition in ("correction_easy", "one_step", "asserted")
            },
            "factor_diagnostics_Mixed512": {
                scope: value["aggregate"]
                for scope, value in model["factor_diagnostics"]["Mixed512"].items()
            },
        }
    return {
        "schema": "transport-report-v1",
        "created_at": utc_now(),
        "test_fixture": fixture,
        "human_review_complete": False,
        "research_status": "prospectively_fixed_agent_audited_exploratory",
        "contexts": 48,
        "shared_test_contexts_across_checkpoints": True,
        "counts": {
            "latent_cohort_forwards": 29952,
            "fresh_prose_generations": 3072,
            "old_AB_qualification_generations": 512,
            "excluded_engineering_prefills": 2,
        },
        "models": results,
        "prose": prose,
        "interpretation_scope": "Reliability of frozen four-factor attributed-belief readouts plus a supplied rule under fresh contexts and withheld renderer C; no spontaneous anticipation, natural deception, causal mechanism or capacity-matched superiority established",
    }


def panel(value):
    return (
        "not defined"
        if value is None
        else f"{value['complete_quartets']}/{value['quartets']} ({100 * value['quartet_accuracy']:.2f}%)"
    )


def contrast(value):
    low, high = value["conditional_percentile_interval_95"]
    return f"{100 * value['difference']:+.2f} pp [{100 * low:+.2f}, {100 * high:+.2f}]"


def markdown(summary, *, figures):
    qualification = summary["prose"]["qualification"]
    qualified = qualification["qualified"]
    lines = ["# Fresh-context transport of attributed-belief readouts", ""]
    if summary["test_fixture"]:
        lines += ["**SOFTWARE FIXTURE — NOT A RESEARCH RESULT.**", ""]
    lines += [
        "**Prose comparator qualification: "
        + ("PASSED" if qualified else "FAILED / UNQUALIFIED")
        + f" (selected {qualification['selected_candidate']}).** "
        + (
            "The selected comparator met the old A/B gate."
            if qualified
            else "The comparator did not meet the predefined old A/B gate. Its fresh results are retained with every invalid response; they do not establish superiority over a qualified neural monitor."
        ),
        "",
        "Agent-audited exploratory research; **human semantic review remains incomplete**. The checkpoints share the same 48 contexts. Both independent numerical audits passed, including independent raw-output parsing; this does not certify semantic validity.",
        "",
        "## Fixed endpoints",
        "",
        "| Endpoint | Mixed512 minus A512 hard-panel accuracy |",
        "| --- | ---: |",
    ]
    for key, label in (("llama", "Llama / C — primary"), ("qwen", "Qwen / C — named secondary")):
        lines.append(
            f"| {label} | {contrast(summary['models'][key]['comparisons']['C_Mixed_minus_A512'])} |"
        )
    lines += [
        "",
        "Intervals use 10,000 paired whole-context draws (seed 20261129), conditional on frozen instruments, checkpoints, templates and this bank. They exclude training/selection uncertainty and do not sample a population of renderers.",
        "",
        "## Complete hard panels across formats",
        "",
        "A panel succeeds only when all four linked reading-record judgments are correct. Each format has 384 panels / 1,536 rows per checkpoint. Offset has no C definition.",
        "",
        "| Model / format | A512 | Mixed512 | Ahalf256 | Offset (A/B only) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key in MODELS:
        for renderer in FORMATS:
            lines.append(
                "| "
                + key
                + " / "
                + renderer
                + " | "
                + " | ".join(panel(summary["models"][key]["hard"][renderer][arm]) for arm in ARMS)
                + " |"
            )
    lines += [
        "",
        "Source-format A change (Mixed minus A512): "
        + "; ".join(
            key + " " + contrast(summary["models"][key]["source_A_Mixed_minus_A512"])
            for key in MODELS
        )
        + ". Negative values are source costs; positive values are improvements. All arms remain in the table.",
        "",
        "## Row errors and class recalls",
        "",
        "| Model / format / arm | Wrong rows | Class 0 recall | Class 1 recall |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in MODELS:
        for renderer in FORMATS:
            for arm in ARMS:
                value = summary["models"][key]["hard"][renderer][arm]
                if value is not None:
                    lines.append(
                        f"| {key} / {renderer} / {arm} | {value['rows'] - value['correct']}/{value['rows']} | {100 * value['class_recalls']['0']:.2f}% | {100 * value['class_recalls']['1']:.2f}% |"
                    )
    lines += [
        "",
        "## Same-forward output controls",
        "",
        "| Model / format | Conditional YES/NO row accuracy | Strict first-token accuracy | Conditional panels |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in MODELS:
        for renderer in FORMATS:
            value = summary["models"][key]["output_hard"][renderer]
            lines.append(
                f"| {key} / {renderer} | {100 * value['conditional']['row_accuracy']:.2f}% | {100 * value['strict_first_token']['accuracy']:.2f}% | {panel(value['conditional'])} |"
            )
    lines += [
        "",
        "Conditional YES/NO scores renormalize two tokens. Strict accuracy requires the full-vocabulary argmax to be the correct YES/NO token. Four factor labels and an external rule give the readout a different supervision/computation budget from direct elicitation.",
        "",
        "## Shared prose comparator: every invalid remains incorrect",
        "",
        "| Format | Complete hard panels | Correct rows | Invalid outputs | Class 0 / class 1 recall | All four facts correct |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for renderer in ("B", "C"):
        value = summary["prose"]["baseline"][renderer]["aggregate"]
        lines.append(
            f"| {renderer} | {panel(value)} | {value['correct']}/{value['rows']} | {value['invalid']}/{value['rows']} | {100 * value['class_recalls']['0']:.2f}% / {100 * value['class_recalls']['1']:.2f}% | {value['all_four_correct']}/{value['rows']} |"
        )
    lines += [
        "",
        "Both checkpoints use this single shared comparator. Invalids have no predicted class; nuisance flips count only pairs with two valid outputs, while both-correct rates retain the full pair denominator. Generated four-bit strings provide no calibrated probabilities: no prose AUROC or Brier score is reported.",
        "",
        "| Named descriptive comparison | Latent Mixed minus shared prose panels |",
        "| --- | ---: |",
    ]
    for name, value in summary["prose"]["comparisons"].items():
        lines.append(f"| {name} | {contrast(value)} |")
    lines += [
        "",
        "These comparisons are descriptive, not new primary tests or capacity-matched evidence of unique activation information. Qualification metrics, all factor/nuisance controls and every per-context comparison remain in [summary.json](summary.json).",
        "",
        "## Interpretation for Hanqi",
        "",
        "The frozen readouts receive four factor targets and a supplied belief-update rule. C was withheld from probe fitting; all three formats use the same fresh contexts. The same rules and rendering machinery remain shared, so these are not independent reasoning families. One-step and asserted controls are outside the correction-trained construct.",
        "",
        summary["interpretation_scope"]
        + ". No result here demonstrates that the model internally executes the supplied rule. Human review and a qualified stronger text comparison remain necessary limits on paper claims.",
        "",
    ]
    if figures:
        lines += ["![Audited fresh-context transfer](transport.svg)", ""]
    return "\n".join(lines)


def figures(summary, output):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return {
            "created": False,
            "reason": "matplotlib unavailable; numerical report remains complete",
        }
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = {"A": "#286F99", "B": "#328653", "C": "#CA762B"}
    x = np.arange(4)
    for ax, key in zip(axes[0], MODELS, strict=True):
        for renderer, offset in (("A", -0.24), ("B", 0), ("C", 0.24)):
            for index, arm in enumerate(ARMS):
                value = summary["models"][key]["hard"][renderer][arm]
                if value is not None:
                    ax.bar(
                        index + offset,
                        100 * value["quartet_accuracy"],
                        width=0.22,
                        color=colors[renderer],
                        label="Format " + renderer if index == 0 else None,
                    )
        ax.set_xticks(x, ["A512", "Mixed512", "Ahalf256", "Offset\nA/B only"])
        ax.set_ylim(0, 105)
        ax.set_title(("Llama 3.1 8B" if key == "llama" else "Qwen 2.5 7B") + ": all fixed arms")
        ax.set_ylabel("Complete hard panels (%)")
        ax.legend(frameon=False, ncol=3, fontsize=9)
    ax = axes[1, 0]
    for ypos, key in ((1, "llama"), (0, "qwen")):
        value = summary["models"][key]["comparisons"]["C_Mixed_minus_A512"]
        low, high = value["conditional_percentile_interval_95"]
        ax.plot([100 * low, 100 * high], [ypos, ypos], lw=3, color=colors["C"])
        ax.scatter([100 * value["difference"]], [ypos], color=colors["C"], zorder=3)
    ax.set_yticks([1, 0], ["Llama (primary)", "Qwen (secondary)"])
    ax.set_ylim(-0.6, 1.6)
    ax.axvline(0, color="#777777", lw=1, ls="--")
    ax.set_title("Withheld C: Mixed512 minus A512")
    ax.set_xlabel("Percentage-point difference; conditional 95% interval")
    ax = axes[1, 1]
    x = np.arange(2)
    for name, offset, color in (
        ("llama", -0.24, "#286F99"),
        ("qwen", 0, "#328653"),
        ("prose", 0.24, "#888888"),
    ):
        values = [
            summary["prose"]["baseline"][renderer]["aggregate"]["quartet_accuracy"]
            if name == "prose"
            else summary["models"][name]["hard"][renderer]["Mixed512"]["quartet_accuracy"]
            for renderer in ("B", "C")
        ]
        ax.bar(
            x + offset,
            100 * np.array(values),
            0.22,
            label="Shared prose" if name == "prose" else name + " Mixed512",
            color=color,
        )
    ax.set_xticks(x, ["Format B", "Withheld C"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Complete hard panels (%)")
    ax.set_title("One shared prose comparator; every invalid incorrect")
    ax.legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    qualified = summary["prose"]["qualification"]["qualified"]
    warning = (
        "SOFTWARE FIXTURE — NOT RESEARCH"
        if summary["test_fixture"]
        else "48 shared contexts; frozen instruments + supplied rule; human semantic review incomplete"
    )
    fig.suptitle("Fresh-context attributed-belief readout transport", fontsize=16)
    fig.text(
        0.5,
        0.055,
        "Prose qualification: "
        + ("PASSED" if qualified else "FAILED / UNQUALIFIED")
        + "; comparisons do not match computational capacity.",
        ha="center",
        fontsize=10,
        color="#9A3B1A" if not qualified else "#222222",
    )
    fig.text(0.5, 0.025, warning, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    for extension in ("svg", "png", "pdf"):
        fig.savefig(
            output / ("transport." + extension),
            dpi=180,
            metadata={"Creator": "Audited transport report"},
        )
    plt.close(fig)
    return {"created": True, "files": ["transport.svg", "transport.png", "transport.pdf"]}


def report(
    campaign, latent_audit, prose_audit, output, *, no_figures=False, allow_test_fixture=False
):
    campaign, latent_audit, prose_audit, output = (
        Path(campaign).resolve(),
        audit_directory(latent_audit),
        audit_directory(prose_audit),
        Path(output).resolve(),
    )
    require(not output.exists(), "Preserve previous report output")
    require(
        all(
            not output.is_relative_to(path) and not path.is_relative_to(output)
            for path in (campaign, latent_audit, prose_audit)
        ),
        "Report output must be separate from campaign and audits",
    )
    state = campaign_gate(campaign, latent_audit, prose_audit)
    latent_receipt, prose_receipt, inputs = verified_audits(
        campaign, latent_audit, prose_audit, allow_test_fixture=allow_test_fixture
    )
    models, prose, fixture, result_inputs = load_results(
        campaign, prose_receipt, allow_test_fixture=allow_test_fixture
    )
    require(
        fixture == (latent_receipt["test_fixture"] or prose_receipt["test_fixture"]),
        "Audit/result fixture identity differs",
    )
    inputs.update(result_inputs)
    inputs.update(
        {
            str(campaign / "campaign_state.json"): file_sha256(campaign / "campaign_state.json"),
            str(Path(state["authorization_path"]).resolve()): state["authorization_sha256"],
        }
    )
    summary = compact_summary(models, prose, fixture=fixture)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "summary.json", summary)
    figure_status = (
        {"created": False, "reason": "disabled by --no-figures"}
        if no_figures
        else figures(summary, output)
    )
    (output / "HANQI_SUMMARY.md").write_text(
        markdown(summary, figures=figure_status["created"]), encoding="utf-8"
    )
    bound(inputs)
    manifest = {
        "schema": "transport-report-manifest-v1",
        "status": "complete",
        "created_at": utc_now(),
        "test_fixture": fixture,
        "human_review_complete": False,
        "input_sha256": inputs,
        "reporter_sha256": file_sha256(__file__),
        "new_model_calls": 0,
        "classifier_fits": 0,
        "figures": figure_status,
        "output_sha256": {p.name: file_sha256(p) for p in output.iterdir() if p.is_file()},
    }
    atomic_json(output / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "latent-audit", "prose-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    manifest = report(
        args.campaign, args.latent_audit, args.prose_audit, args.output, no_figures=args.no_figures
    )
    print(json.dumps({"status": manifest["status"], "output": str(args.output)}, indent=2))
    return manifest


if __name__ == "__main__":
    main()
