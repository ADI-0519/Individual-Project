"""Synthetic report exports, complete-audit gates and explicit qualification failure."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from latent_probes.storage import file_sha256, read_json


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/report_transport.py"
    spec = importlib.util.spec_from_file_location("transport_report_tests", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def metric(rate):
    accuracy = 0.5 + rate / 2
    return {
        "rows": 1536,
        "correct": int(1536 * accuracy),
        "row_accuracy": accuracy,
        "quartets": 384,
        "complete_quartets": int(384 * rate),
        "quartet_accuracy": rate,
        "class_recalls": {"0": accuracy, "1": accuracy},
    }


def contrast(difference, *, role="named_diagnostic"):
    return {
        "difference": difference,
        "conditional_percentile_interval_95": [difference - 0.05, difference + 0.05],
        "contexts": 48,
        "bootstrap_seed": 20261129,
        "bootstrap_draws": 10000,
        "role": role,
    }


@pytest.fixture
def fixture(tmp_path):
    report = module()
    campaign, latent, prose, output = (
        tmp_path / name for name in ("campaign", "latent_audit", "prose_audit", "report")
    )
    campaign.mkdir()
    authorization = tmp_path / "authorization.json"
    write(authorization, {"fixture": "not scientific input"})
    source = tmp_path / "independent_audit_fixture.py"
    source.write_text("independent software fixture", encoding="utf-8")
    state = {
        "schema": "transport-campaign-state-v1",
        "status": "complete_audited",
        "current_stage": None,
        "human_review_complete": False,
        "completed_stages": list(report.STAGES),
        "stages": [{"name": stage, "exit_code": 0} for stage in report.STAGES],
        "latent_audit": str(latent),
        "prose_audit": str(prose),
        "authorization_path": str(authorization),
        "authorization_sha256": file_sha256(authorization),
    }
    write(campaign / "campaign_state.json", state)
    model_artifacts = {}
    for key in ("llama", "qwen"):
        data = {
            "schema": "belief-renderer-transport-analysis-v1",
            "model_key": key,
            "test_fixture": True,
            "human_review_complete": False,
            "arms": {},
            "comparisons": {
                "C_Mixed_minus_A512": contrast(
                    0.25, role="primary" if key == "llama" else "named_secondary_checkpoint"
                ),
                "A_Mixed_minus_A512": contrast(-0.125),
                "B_Mixed_minus_A512": contrast(0.25),
                "Mixed_C_minus_B": contrast(-0.125),
                "A_Mixed_minus_Offset": contrast(0.25),
                "B_Mixed_minus_Offset": contrast(0.125),
            },
            "output_baseline": {},
            "factor_diagnostics": {"Mixed512": {}},
            "output_first_token_detail": {},
        }
        for arm in report.ARMS:
            data["arms"][arm] = {}
            for renderer in ("A", "B") if arm == "Offset_AB_only" else report.FORMATS:
                rate = {
                    "A512": {"A": 0.75, "B": 0.25, "C": 0.125},
                    "Mixed512": {"A": 0.625, "B": 0.5, "C": 0.375},
                    "Ahalf256": {"A": 0.5, "B": 0.5, "C": 0.5},
                    "Offset_AB_only": {"A": 0.375, "B": 0.375},
                }[arm][renderer]
                for condition in ("correction_hard", "correction_easy", "one_step", "asserted"):
                    data["arms"][arm][renderer + "/" + condition] = {"aggregate": metric(rate)}
        for renderer in report.FORMATS:
            data["output_baseline"][renderer + "/correction_hard"] = {
                "conditional": metric(0.25),
                "strict_first_token": {"rows": 1536, "correct": 384, "accuracy": 0.25},
            }
            data["output_first_token_detail"][renderer + "/correction_hard"] = {
                "outside_candidate_first_tokens": 16,
                "mean_candidate_token_mass": 0.5,
            }
            for condition in ("correction_all", "correction_hard", "correction_easy"):
                data["factor_diagnostics"]["Mixed512"][renderer + "/" + condition] = {
                    "aggregate": {"fixture_factor_accuracy": 0.75}
                }
        directory = campaign / (key + "_analysis")
        write(directory / "results.json", data)
        (directory / "predictions.npz").write_bytes(b"explicit software fixture, no model outputs")
        write(
            directory / "manifest.json",
            {
                "status": "complete",
                "output_sha256": {
                    name: file_sha256(directory / name)
                    for name in ("results.json", "predictions.npz")
                },
            },
        )
        model_artifacts[key] = {
            "analysis_artifact_sha256": {
                str(directory / name): file_sha256(directory / name)
                for name in ("manifest.json", "results.json", "predictions.npz")
            }
        }
    baseline = metric(0.25)
    baseline.update(invalid=32, invalid_rate=32 / 1536, all_four_correct=700)
    qualification = {
        "selected_candidate": "R1",
        "qualified": False,
        "qualification_result_sha256": "fixture",
        "qualification_metrics": {
            candidate: {"passed_gate": False, "invalid_rate": 0.1 if candidate == "R0" else 0.01}
            for candidate in ("R0", "R1")
        },
    }
    prose_data = {
        "schema": "transport-prose-analysis-v1",
        "test_fixture": True,
        "human_review_complete": False,
        "shared_prose_baselines": 1,
        "qualification": qualification,
        "baseline": {
            renderer: {"aggregate": copy.deepcopy(baseline), "groups": []}
            for renderer in ("B", "C")
        },
        "comparisons": {
            key + "/" + renderer: contrast(
                0.25 if renderer == "B" else 0.125, role="named_descriptive"
            )
            for key in ("llama", "qwen")
            for renderer in ("B", "C")
        },
    }
    write(campaign / "prose_analysis/results.json", prose_data)
    write(
        campaign / "prose_analysis/manifest.json",
        {
            "status": "complete",
            "output_sha256": {
                "results.json": file_sha256(campaign / "prose_analysis/results.json")
            },
        },
    )
    latent_receipt = {
        "schema": "transport-independent-audit-v1",
        "status": "pass",
        "test_fixture": True,
        "production_functions_imported": False,
        "model_calls": 0,
        "classifier_fits": 0,
        "campaign": str(campaign),
        "models": model_artifacts,
        "input_sha256": {str(authorization): file_sha256(authorization)},
        "source_sha256": {str(source): file_sha256(source)},
    }
    prose_receipt = {
        "schema": "transport-prose-independent-audit-v1",
        "status": "pass",
        "test_fixture": True,
        "production_functions_imported": False,
        "model_calls": 0,
        "classifier_fits": 0,
        "saved_prose_analysis_opened_before_reconstruction_frozen": False,
        "raw_records_reparsed": 3584,
        "qualification_selected": "R1",
        "qualified": False,
        "input_sha256": {str(authorization): file_sha256(authorization)},
        "analysis_artifact_sha256": {
            str(campaign / "prose_analysis" / name): file_sha256(campaign / "prose_analysis" / name)
            for name in ("manifest.json", "results.json")
        },
    }
    for directory, receipt, schema in (
        (latent, latent_receipt, "transport-independent-reconstruction-seal-v1"),
        (prose, prose_receipt, "transport-prose-independent-reconstruction-seal-v1"),
    ):
        directory.mkdir()
        reconstructed = directory / "reconstructed.json"
        reconstructed.write_text("explicit reconstruction fixture", encoding="utf-8")
        seal = {
            "schema": schema,
            "source_sha256": {str(source): file_sha256(source)},
            "input_sha256": {str(authorization): file_sha256(authorization)},
            "output_sha256": {reconstructed.name: file_sha256(reconstructed)},
        }
        if directory == latent:
            seal.update(
                saved_analysis_artifacts_opened=0, both_models_reconstructed=["llama", "qwen"]
            )
        else:
            seal["saved_prose_analysis_results_opened"] = 0
        write(directory / "reconstruction_seal.json", seal)
        receipt["reconstruction_seal_sha256"] = file_sha256(directory / "reconstruction_seal.json")
        write(directory / "audit_receipt.json", receipt)
    return report, campaign, latent, prose, output


def test_running_campaign_blocks_before_any_scientific_result_open(fixture, monkeypatch):
    report, campaign, latent, prose, output = fixture
    state = read_json(campaign / "campaign_state.json")
    state["status"] = "running"
    write(campaign / "campaign_state.json", state)
    opened = []

    def guarded(path):
        opened.append(Path(path).name)
        assert Path(path).name != "results.json"
        return read_json(path)

    monkeypatch.setattr(report, "read_json", guarded)
    with pytest.raises(ValueError, match="complete_audited"):
        report.report(campaign, latent, prose, output, allow_test_fixture=True)
    assert opened == ["campaign_state.json"] and not output.exists()


def test_default_never_promotes_synthetic_fixture_to_research(fixture):
    report, campaign, latent, prose, output = fixture
    with pytest.raises(ValueError, match="Both exact independent audits"):
        report.report(campaign, latent, prose, output, no_figures=True)
    assert not output.exists()


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_stage",
        "bad_exit",
        "authorization",
        "audit_failure",
        "other_campaign",
        "latent_prediction",
        "prose_result",
        "seal",
        "reconstruction",
    ],
)
def test_every_stage_and_exact_audit_binding_is_required(fixture, mutation):
    report, campaign, latent, prose, output = fixture
    if mutation in ("missing_stage", "bad_exit"):
        path = campaign / "campaign_state.json"
        value = read_json(path)
        if mutation == "missing_stage":
            value["completed_stages"].pop()
        else:
            value["stages"][0]["exit_code"] = 1
        write(path, value)
    elif mutation in ("audit_failure", "other_campaign"):
        path = latent / "audit_receipt.json"
        value = read_json(path)
        value["status" if mutation == "audit_failure" else "campaign"] = (
            "failed" if mutation == "audit_failure" else str(campaign / "other")
        )
        write(path, value)
    else:
        path = {
            "authorization": campaign.parent / "authorization.json",
            "latent_prediction": campaign / "llama_analysis/predictions.npz",
            "prose_result": campaign / "prose_analysis/results.json",
            "seal": prose / "reconstruction_seal.json",
            "reconstruction": latent / "reconstructed.json",
        }[mutation]
        path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError):
        report.report(campaign, latent, prose, output, no_figures=True, allow_test_fixture=True)
    assert not output.exists()


def test_no_figure_report_keeps_failure_source_cost_offset_scope_and_audit_hashes(fixture):
    report, campaign, latent, prose, output = fixture
    manifest = report.report(
        campaign, latent, prose, output, no_figures=True, allow_test_fixture=True
    )
    summary = read_json(output / "summary.json")
    text = (output / "HANQI_SUMMARY.md").read_text(encoding="utf-8")
    assert summary["test_fixture"] is True and "SOFTWARE FIXTURE" in text
    assert summary["human_review_complete"] is False
    assert "FAILED / UNQUALIFIED" in text and "selected R1" in text
    assert summary["prose"]["baseline"]["C"]["aggregate"]["invalid"] == 32
    assert summary["models"]["llama"]["hard"]["C"]["Offset_AB_only"] is None
    assert summary["models"]["llama"]["source_A_Mixed_minus_A512"]["difference"] == -0.125
    assert "+25.00 pp" in text and "-12.50 pp" in text
    assert "Strict first-token" in text and "Class 0 recall" in text
    assert "48 contexts" in text and "no spontaneous anticipation" in text
    assert manifest["new_model_calls"] == manifest["classifier_fits"] == 0
    assert manifest["figures"]["created"] is False
    assert all(
        file_sha256(output / name) == digest for name, digest in manifest["output_sha256"].items()
    )
    assert str(latent / "audit_receipt.json") in manifest["input_sha256"]
    with pytest.raises(ValueError, match="Preserve previous"):
        report.report(campaign, latent, prose, output, no_figures=True, allow_test_fixture=True)


def test_qualification_metadata_must_agree_with_independent_raw_audit(fixture):
    report, campaign, latent, prose, output = fixture
    path = prose / "audit_receipt.json"
    receipt = read_json(path)
    receipt["qualified"] = True
    write(path, receipt)
    with pytest.raises(ValueError, match="Qualification status"):
        report.report(campaign, latent, prose, output, no_figures=True, allow_test_fixture=True)


def test_actual_scientific_figure_marks_fixture_and_qualification_failure(fixture):
    pytest.importorskip("matplotlib")
    report, campaign, latent, prose, output = fixture
    manifest = report.report(campaign, latent, prose, output, allow_test_fixture=True)
    assert manifest["figures"]["created"] is True
    assert {"transport.svg", "transport.png", "transport.pdf"} <= set(manifest["output_sha256"])
    svg = (output / "transport.svg").read_text(encoding="utf-8")
    assert "SOFTWARE FIXTURE" in svg and "FAILED / UNQUALIFIED" in svg


def test_cli_has_no_fixture_override():
    with pytest.raises(SystemExit):
        module().main(
            [
                "--campaign",
                "c",
                "--latent-audit",
                "a",
                "--prose-audit",
                "p",
                "--output",
                "o",
                "--allow-test-fixture",
            ]
        )
