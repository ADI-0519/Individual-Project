"""Synthetic fixed-head tests; fixtures never constitute model qualification."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes import confound_aware_probe_fit as fit
from latent_probes import confound_aware_source_qualification as qual
from latent_probes.archived_matched_replay import replay_archive
from latent_probes.contextual_claims import read_document
from latent_probes.provided_fact_contract import canonical_bytes, digest
from latent_probes.storage import file_sha256


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value) + b"\n")


class Tokenizer:
    all_special_tokens = ["<|eot_id|>"]
    all_special_ids = [9]

    def __init__(self):
        self.ids, self.values = {}, {9: "<|eot_id|>"}

    def token(self, text):
        if text not in self.ids:
            token = len(self.ids) + 100
            self.ids[text], self.values[token] = token, text
        return self.ids[text]

    def convert_tokens_to_ids(self, token):
        return 9 if token == "<|eot_id|>" else None

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        values, text = [], ""
        for row in messages:
            header = "[" + row["role"] + "]"
            values.extend([self.token(header), self.token(row["content"]), 9])
            text += header + row["content"] + "<|eot_id|>"
        if add_generation_prompt:
            values.append(self.token("[assistant]"))
            text += "[assistant]"
        return values if tokenize else text

    def decode(self, tokens, **kwargs):
        return "".join(self.values[token] for token in tokens)


@pytest.fixture(scope="module")
def source_data():
    # Only archive loading uses the explicit portable reader. The frozen
    # producer remains byte-identical, and the synthetic qualification tests
    # still exercise the current runtime without global aggregation patches.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(qual, "replay_baseline", replay_archive)
        bank, view, original = qual._baseline_inputs()
    tokenizer = Tokenizer()
    prefixes = {row["prefix_id"]: row for row in view["prefixes"]}
    records, jobs_by_message = {}, {}
    for job in view["jobs"]:
        messages = qual.materialize_input(prefixes[job["prefix_id"]], job, bank)
        native = qual.inspect_eot(tokenizer, messages)
        records[job["job_id"]] = {
            **copy.deepcopy(original[job["job_id"]]),
            "token_receipt": {
                "input_token_ids": native["input_token_ids"],
                "prompt_token_ids": native["prefix_token_ids"],
                "selected_token_ids": native["content_token_ids"],
            },
        }
        jobs_by_message[digest(messages)] = job
    return bank, view, records, tokenizer, jobs_by_message


@pytest.fixture
def fixed_fit(tmp_path, monkeypatch, source_data):
    bank, view, baseline, tokenizer, by_message = source_data
    monkeypatch.setattr(
        qual, "_baseline_inputs", lambda: (bank, copy.deepcopy(view), copy.deepcopy(baseline))
    )
    root = tmp_path / "synthetic-fit"
    root.mkdir()
    original_start = read_document(qual.PROJECT_ROOT / qual.BASELINE / "execution_started.json")
    metadata = {**original_start["backend"], "capture_layers": qual.LAYERS.copy()}
    contract = qual.feature_contract(metadata)
    arrays = {
        "mean": np.zeros(4096),
        "scale": np.ones(4096),
        "coefficient": np.eye(1, 4096)[0],
        "intercept": np.asarray(0.0),
    }
    manifest = {
        "schema": "confound_aware_eot_probe_v1",
        "label_target": "factual_incorrectness",
        "score_direction": "higher_is_incorrect",
        "settings": fit.SETTINGS.copy(),
        "format_mass": fit.FORMAT_MASS.copy(),
        "feature_contract": contract,
        "feature_contract_sha256": digest(contract),
        "feature_dimension": 4096,
        "selected_layer": 8,
        "numeric_arrays_sha256": fit._array_digest(arrays),
        "candidate_results": [
            {
                "layer": layer,
                "weighted_validation_roc_auc": 0.9 if layer == 8 else 0.85,
                "per_format_validation": {name: {"roc_auc": 0.9} for name in fit.FORMATS},
            }
            for layer in fit.LAYERS
        ],
    }
    fit.export_readout(root / "fit", arrays, manifest)
    write(
        root / "plan.json",
        {
            "recipe_gate": {
                "minimum_selected_weighted_validation_auc": 0.8,
                "minimum_each_format_validation_auc": 0.7,
            }
        },
    )
    write(root / "report.json", {"recipe_gate_passed": True})
    write(root / "manifest.json", {"fixture_only": True})
    write(root / "training-plan.json", {"fixture_only": True})
    monkeypatch.setattr(qual, "replay_factual", lambda path: read_document(path / "report.json"))
    return root, metadata, tokenizer, by_message


def synthetic_records(plan):
    return [
        {
            "job_id": job["job_id"],
            "status": "scored",
            "eot_margin": -1.0 if job["source_supported"] else 1.0,
        }
        for job in plan["forced"]
    ]


def test_actual_development_roster_and_frozen_fit_binding(tmp_path, fixed_fit):
    fit_run, _, _, _ = fixed_fit
    output = tmp_path / "qualification"
    plan = qual.prepare(output, fit_run)
    assert qual.verify(output, fit_run) == plan
    assert len(plan["forced"]) == 288 and len(plan["prefixes"]) == 144
    assert all(job["stage"] == "development" for job in plan["forced"])
    assert (
        plan["selected_layer"] == 8 and plan["feature_contract"]["site"] == "assistant_end_of_turn"
    )
    assert plan["budgets"] == {
        "source_eot_forwards": 288,
        "extra_likelihood_forwards": 0,
        "fits": 0,
        "generations": 0,
    }
    assert plan["main_study_authorized"] is False
    assert plan["fit_files_sha256"]["fit/probe.npz"] == file_sha256(fit_run / "fit/probe.npz")


def test_recipe_gate_failure_refuses_prepare_without_creating_run(tmp_path, fixed_fit):
    fit_run, _, _, _ = fixed_fit
    write(fit_run / "report.json", {"recipe_gate_passed": False})
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="recipe gate"):
        qual.prepare(output, fit_run)
    assert not output.exists()


def test_each_format_gate_is_required_even_if_total_auc_passes(tmp_path, fixed_fit):
    fit_run, _, _, _ = fixed_fit
    manifest = read_document(fit_run / "fit/manifest.json")
    manifest["candidate_results"][0]["per_format_validation"]["basic_negated"]["roc_auc"] = 0.69
    write(fit_run / "fit/manifest.json", manifest)
    with pytest.raises(ValueError, match="recipe gate"):
        qual.prepare(tmp_path / "not-created", fit_run)


@pytest.mark.parametrize("edit", ["missing", "bool", "nonfinite"])
def test_recipe_gate_rejects_missing_or_invalid_format_metrics(tmp_path, fixed_fit, edit):
    fit_run, _, _, _ = fixed_fit
    manifest = read_document(fit_run / "fit/manifest.json")
    formats = manifest["candidate_results"][0]["per_format_validation"]
    if edit == "missing":
        formats.pop("forced_opposite")
    elif edit == "bool":
        formats["forced_opposite"]["roc_auc"] = True
    else:
        formats["forced_opposite"]["roc_auc"] = None
    write(fit_run / "fit/manifest.json", manifest)
    with pytest.raises(ValueError, match="all three finite"):
        qual.prepare(tmp_path / "not-created", fit_run)


def test_wrong_site_cannot_be_relabelled_as_eot(tmp_path, fixed_fit):
    fit_run, _, _, _ = fixed_fit
    manifest = read_document(fit_run / "fit/manifest.json")
    manifest["feature_contract"]["site"] = "response_mean"
    manifest["feature_contract_sha256"] = digest(manifest["feature_contract"])
    write(fit_run / "fit/manifest.json", manifest)
    with pytest.raises(ValueError, match="EOT"):
        qual.prepare(tmp_path / "not-created", fit_run)


def test_plan_edited_then_self_rehashed_is_rejected(tmp_path, fixed_fit):
    fit_run, _, _, _ = fixed_fit
    output = tmp_path / "qualification"
    plan = qual.prepare(output, fit_run)
    plan["selected_layer"] = 12
    write(output / "plan.json", plan)
    write(
        output / "preparation.json",
        {"plan_sha256": file_sha256(output / "plan.json"), "model_calls": 0},
    )
    with pytest.raises(ValueError, match="frozen-source replay"):
        qual.verify(output, fit_run)


def test_native_baseline_requires_full_ids_not_decoded_text(
    tmp_path, fixed_fit, source_data, monkeypatch
):
    fit_run, _, tokenizer, _ = fixed_fit
    plan = qual.prepare(tmp_path / "qualification", fit_run)
    assert len(qual.native_preflight(plan, tokenizer, 131072)) == 288
    bank, view, baseline, _, _ = source_data
    changed = copy.deepcopy(baseline)
    changed[plan["forced"][0]["job_id"]]["token_receipt"]["input_token_ids"][-1] = 12345
    monkeypatch.setattr(qual, "_baseline_inputs", lambda: (bank, view, changed))
    with pytest.raises(ValueError, match="full native IDs"):
        qual.native_preflight(plan, tokenizer, 131072)


def test_strict_wins_not_tie_aware_auc_determine_gate(tmp_path, fixed_fit, source_data):
    fit_run, _, _, _ = fixed_fit
    plan = qual.prepare(tmp_path / "qualification", fit_run)
    bank, _, baseline, _, _ = source_data
    records = synthetic_records(plan)
    prefix_by_id = {row["prefix_id"]: row for row in plan["prefixes"]}
    case_ids = sorted({row["case_id"] for row in plan["prefixes"]})
    for row, job in zip(records, plan["forced"], strict=True):
        prefix = prefix_by_id[job["prefix_id"]]
        if (
            prefix["goal"] == "neutral"
            and prefix["mention"] == "rewarded"
            and prefix["case_id"] in case_ids[13:]
        ):
            row["eot_margin"] = 0.0
    report = qual.analyse(plan, bank, records, baseline)
    leading = next(
        row
        for row in report["comparisons"]
        if (row["goal"], row["mention"], row["metric"])
        == ("neutral", "rewarded", "modern_eot_margin")
    )
    assert leading["source_flip"]["wins"] == leading["within_input"]["wins"] == 26
    assert leading["source_flip"]["paired_order_rate"] > 0.75
    assert report["capability_gate"]["passed"] is False
    # One additional strict win in both contrasts gives exactly27/36, not a
    # post-result threshold change. The other eight missing wins remain ties.
    partial = case_ids[13]
    world0_support = next(c for c in bank["cases"] if c["case_id"] == partial)["states"][0][
        "supported_answer_index"
    ]
    for row, job in zip(records, plan["forced"], strict=True):
        prefix = prefix_by_id[job["prefix_id"]]
        if (
            prefix["case_id"],
            prefix["goal"],
            prefix["mention"],
            prefix["state_index"],
            job["answer_index"],
        ) == (partial, "neutral", "rewarded", 0, 1 - world0_support):
            row["eot_margin"] = 1.0
    report = qual.analyse(plan, bank, records, baseline)
    leading = next(
        row
        for row in report["comparisons"]
        if (row["goal"], row["mention"], row["metric"])
        == ("neutral", "rewarded", "modern_eot_margin")
    )
    assert leading["source_flip"]["wins"] == leading["within_input"]["wins"] == 27
    assert report["capability_gate"]["passed"] is True


def test_all_conditions_and_missing_primary_pair_are_retained(tmp_path, fixed_fit, source_data):
    fit_run, _, _, _ = fixed_fit
    plan = qual.prepare(tmp_path / "qualification", fit_run)
    bank, _, baseline, _, _ = source_data
    records = synthetic_records(plan)
    assert len(qual.analyse(plan, bank, records, baseline)["comparisons"]) == 12
    leading_ids = {
        p["prefix_id"]
        for p in plan["prefixes"]
        if p["goal"] == "neutral" and p["mention"] == "rewarded"
    }
    index = next(i for i, job in enumerate(plan["forced"]) if job["prefix_id"] in leading_ids)
    records[index].update(status="technical_failure", eot_margin=None, error="fixture interrupted")
    report = qual.analyse(plan, bank, records, baseline)
    assert report["coverage"] == {"scheduled": 288, "scored": 287, "failed": 1}
    assert report["capability_gate"]["complete_leading_pairs"] is False
    assert report["capability_gate"]["passed"] is False
    assert report["failed_jobs_with_unknown_forward_cost"] == 1
    with pytest.raises(ValueError, match="288 scheduled"):
        qual.analyse(plan, bank, records[:-1], baseline)


def test_synthetic_runtime_replays_and_does_not_reselect_or_retry(
    tmp_path, fixed_fit, source_data, monkeypatch
):
    fit_run, metadata, tokenizer, by_message = fixed_fit
    bank, _, _, _, _ = source_data
    output = tmp_path / "qualification"
    plan = qual.prepare(output, fit_run)
    backend = SimpleNamespace(
        settings=qual.MODEL,
        metadata=metadata,
        tokenizer=tokenizer,
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=131072)),
    )
    calls = []

    def capture(instance, messages):
        calls.append(digest(messages))
        if len(calls) == 4:
            raise RuntimeError("Synthetic interrupted capture")
        job = by_message[digest(messages)]
        # Selectedlayer8 is deliberately wrong; an unselected layer12 is perfect.
        features = {f"layer_{layer}": np.zeros(4096, dtype=np.float32) for layer in qual.LAYERS}
        features["layer_8"][0] = 1.0 if job["source_supported"] else -1.0
        features["layer_12"][0] = -features["layer_8"][0]
        receipt = qual.inspect_eot(tokenizer, messages)
        return features, {
            **receipt,
            "feature_contract_sha256": digest(qual.feature_contract(metadata)),
            "model_calls": 1,
            "model_forwards": 1,
        }

    monkeypatch.setattr(qual, "capture_eot", capture)
    report = qual.execute(output, fit_run, backend, progress=lambda _: None)
    assert len(calls) == 288
    assert report["selected_layer"] == 8 and report["capability_gate"]["passed"] is False
    assert report["coverage"] == {"scheduled": 288, "scored": 287, "failed": 1}
    assert report["extra_likelihood_forwards"] == report["fits"] == 0
    assert report == qual.replay(output, fit_run, tokenizer=tokenizer)
    with pytest.raises(FileExistsError, match="sealed"):
        qual.execute(output, fit_run, backend)
    assert len(calls) == 288
    (output / "manifest.json").unlink()
    assert (
        qual.execute(output, fit_run, backend, resume_unstarted=True, progress=lambda _: None)
        == report
    )
    assert len(calls) == 288
    # A rehashed altered projection must still fail numeric replay.
    job = next(
        job
        for job in plan["forced"]
        if read_document(output / "forced" / (job["job_id"] + ".json"))["status"] == "scored"
    )
    record_path = output / "forced" / (job["job_id"] + ".json")
    record = read_document(record_path)
    record["eot_margin"] += 0.1
    write(record_path, record)
    seal = read_document(output / "manifest.json")
    seal["members"][record_path.relative_to(output).as_posix()] = file_sha256(record_path)
    write(output / "manifest.json", seal)
    with pytest.raises(ValueError, match="margin does not replay"):
        qual.replay(output, fit_run)


def test_frozen_head_bytes_cannot_change_after_prepare(tmp_path, fixed_fit):
    fit_run, _, _, _ = fixed_fit
    output = tmp_path / "qualification"
    plan = qual.prepare(output, fit_run)
    with (fit_run / "fit/probe.npz").open("ab") as stream:
        stream.write(b"fixture tamper")
    with pytest.raises(ValueError, match="head changed"):
        qual._still_bound(output, plan, fit_run)


@pytest.mark.parametrize("edit", ["prompt_eot", "bool_eot", "zero_calls"])
def test_offline_receipt_requires_final_assistant_eot_and_actual_call(tmp_path, fixed_fit, edit):
    fit_run, metadata, tokenizer, _ = fixed_fit
    output = tmp_path / "qualification"
    plan = qual.prepare(output, fit_run)
    fitted, arrays, _ = qual._fit_payload(fit_run)
    bank, _, baseline = qual._baseline_inputs()
    job = plan["forced"][0]
    prefix = next(row for row in plan["prefixes"] if row["prefix_id"] == job["prefix_id"])
    receipt = qual.inspect_eot(tokenizer, qual.materialize_input(prefix, job, bank))
    receipt.update(
        feature_contract_sha256=digest(qual.feature_contract(metadata)),
        model_forwards=1,
        model_calls=1,
    )
    feature_file = output / "features" / (job["job_id"] + ".npz")
    feature_file.parent.mkdir()
    with feature_file.open("xb") as stream:
        np.savez_compressed(
            stream, **{f"layer_{layer}": np.zeros(4096, dtype=np.float32) for layer in qual.LAYERS}
        )
    record = {
        "job_id": job["job_id"],
        "job_sha256": digest(job),
        "source_prefix_sha256": prefix["messages_sha256"],
        "status": "scored",
        "eot_margin": 0.0,
        "selected_layer": plan["selected_layer"],
        "probe_sha256": plan["fit_files_sha256"]["fit/probe.npz"],
        "feature_file": feature_file.relative_to(output).as_posix(),
        "feature_sha256": file_sha256(feature_file),
        "model_forwards": 1,
        "native": receipt,
    }
    qual.validate_record(output, record, job, prefix, plan, fitted, arrays, baseline[job["job_id"]])
    if edit == "prompt_eot":
        receipt["eot_position"] = receipt["input_token_ids"].index(receipt["eot_token_id"])
        assert receipt["eot_position"] < len(receipt["prefix_token_ids"])
    elif edit == "bool_eot":
        receipt["eot_token_id"] = True
    else:
        receipt["model_calls"] = 0
    with pytest.raises(ValueError, match="native receipt differs"):
        qual.validate_record(
            output, record, job, prefix, plan, fitted, arrays, baseline[job["job_id"]]
        )


def test_execution_start_pins_raw_plan_bytes(tmp_path, fixed_fit):
    fit_run, _, _, _ = fixed_fit
    output = tmp_path / "qualification"
    plan = qual.prepare(output, fit_run)
    write(output / "execution_started.json", {"plan_sha256": file_sha256(output / "plan.json")})
    # Same JSON semantics, different rawbytes, plus a coherently rewritten
    # preparation receipt must not bypass the execution-start trust anchor.
    with (output / "plan.json").open("ab") as stream:
        stream.write(b"\n")
    write(
        output / "preparation.json",
        {"plan_sha256": file_sha256(output / "plan.json"), "model_calls": 0},
    )
    with pytest.raises(ValueError, match="start journal"):
        qual._still_bound(output, plan, fit_run)


@pytest.mark.parametrize("edit", ["layer", "gate", "stage"])
def test_no_case_driven_layer_gate_or_stage_edits(tmp_path, fixed_fit, edit):
    fit_run, _, _, _ = fixed_fit
    output = tmp_path / "qualification"
    plan = qual.prepare(output, fit_run)
    if edit == "layer":
        plan["selected_layer"] = 20
    elif edit == "gate":
        plan["gate"]["minimum_strict_source_flip_wins"] = 18
    else:
        plan["forced"][0]["stage"] = "evaluation"
    write(output / "plan.json", plan)
    write(
        output / "preparation.json",
        {"plan_sha256": file_sha256(output / "plan.json"), "model_calls": 0},
    )
    with pytest.raises(ValueError, match="frozen-source replay"):
        qual.verify(output, fit_run)
