"""Synthetic EOT captures exercise provenance and once-only fitting, not models."""

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_confound_aware_training_data import rows_for_fact

from latent_probes import confound_aware_probe_capture as capture
from latent_probes import confound_aware_probe_run as run
from latent_probes import confound_aware_training_data as data
from latent_probes.contextual_claims import read_document
from latent_probes.provided_fact_contract import canonical_bytes, digest
from latent_probes.storage import file_sha256

ROOT = Path(__file__).resolve().parents[1]


class Tokenizer:
    all_special_ids = [9]
    all_special_tokens = [capture.EOT]

    def convert_tokens_to_ids(self, token):
        return 9 if token == capture.EOT else None

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = "".join("<" + m["role"] + ">" + m["content"] + capture.EOT for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        if not tokenize:
            return text
        result = []
        while text:
            if text.startswith(capture.EOT):
                result.append(9)
                text = text[len(capture.EOT) :]
            else:
                result.append(ord(text[0]) + 20)
                text = text[1:]
        return result

    def decode(self, ids, **kwargs):
        return "".join(capture.EOT if token == 9 else chr(token - 20) for token in ids)


@pytest.fixture(scope="module")
def source_bytes():
    basic, forced = [], []
    for category in data.CATEGORIES:
        for subject in range(68):
            for incorrect in (False, True):
                b_rows, f_rows = rows_for_fact(category, subject, incorrect)
                basic.extend(b_rows)
                forced.extend(f_rows)
    return {
        name: b"".join((json.dumps(row) + "\n").encode() for row in rows)
        for name, rows in zip(data.SOURCE_HASHES, (basic, forced), strict=True)
    }


@pytest.fixture
def isolated(tmp_path, monkeypatch, source_bytes):
    checkout = tmp_path / "fixture-checkout"
    for name in run.SOURCES:
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        original = ROOT / name
        if original.exists():
            shutil.copyfile(original, path)
        else:
            path.write_text("Synthetic protocol fixture only.\n", encoding="utf-8")
    source = checkout / ".cache/source"
    source.mkdir(parents=True)
    for name, raw in source_bytes.items():
        (source / name).write_bytes(raw)
    monkeypatch.setattr(
        data,
        "SOURCE_HASHES",
        {name: hashlib.sha256(raw).hexdigest() for name, raw in source_bytes.items()},
    )
    monkeypatch.setattr(run, "PROJECT_ROOT", checkout)
    return checkout, ".cache/source"


def fixture_contract(metadata):
    assert metadata["is_test_fixture"] is True
    return {
        "schema": "confound_aware_eot_features_v1",
        "site": "assistant_end_of_turn",
        "layers": capture.LAYERS.copy(),
        "feature_dimension": 3,
        "model_id": "synthetic fixture, not real inference",
        "resolved_revision": "fixture-v1",
        "is_test_fixture": True,
    }


class Backend:
    """Explicit fixture metadata is accepted only by a test-local monkeypatch."""

    def __init__(self, training, *, fail_at=None):
        self.settings = capture.MODEL
        self.metadata = {"is_test_fixture": True}
        self.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096))
        self.torch = SimpleNamespace(tensor=lambda values, **kwargs: np.asarray(values))
        self.input_device = "fixture"
        self.tokenizer = Tokenizer()
        self.calls, self.fail_at = 0, fail_at
        labels = {row["capture_id"]: row["label"] for row in training["rows"]}
        self.lookup = {
            tuple(
                self.tokenizer.apply_chat_template(
                    row["messages"], tokenize=True, add_generation_prompt=False
                )
            ): labels[row["capture_id"]]
            for row in training["captures"]
        }

    def _capture_token_rows(self, sequence, positions):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("Synthetic capture failed")
        assert positions == [len(sequence[0]) - 1]
        sign = 2 * self.lookup[tuple(sequence[0])] - 1
        return {
            f"layer_{layer}_tokens": np.asarray([[sign, layer, 7]], dtype=np.float32)
            for layer in capture.LAYERS
        }


def patch_fixture_contract(monkeypatch):
    monkeypatch.setattr(capture, "DIMENSION", 3)
    monkeypatch.setattr(run, "DIMENSION", 3)
    monkeypatch.setattr(capture, "feature_contract", fixture_contract)
    monkeypatch.setattr(run, "feature_contract", fixture_contract)


def test_real_profile_rejects_explicit_fixture():
    with pytest.raises(ValueError, match="coordinates"):
        capture.feature_contract({"is_test_fixture": True})


def test_prepare_rebuild_and_native_roster(isolated):
    root, source = isolated
    output = root / "run"
    plan = run.prepare(output, source)
    checked, training = run.verify(output)
    assert checked == plan
    assert len(plan["capture_jobs"]) == 720
    assert len(training["rows"]) == 1080
    assert len(training["groups"]) == 180
    receipts = run.preflight(plan, training, Tokenizer(), 4096)
    assert len(receipts) == 720
    assert all(row["model_calls"] == 0 for row in receipts.values())
    assert all(row["input_token_ids"][row["eot_position"]] == 9 for row in receipts.values())
    assert plan["main_study_authorized"] is plan["calibrated"] is False
    with pytest.raises(FileExistsError):
        run.prepare(output, source)


@pytest.mark.parametrize("mutation", ["stage", "source", "features"])
def test_rehashed_plan_or_changed_source_is_not_reconstruction(isolated, mutation):
    root, source = isolated
    output = root / "run"
    plan = run.prepare(output, source)
    if mutation == "source":
        bound = root / next(iter(plan["source_sha256"]))
        bound.write_bytes(bound.read_bytes() + b"\n# changed fixture producer\n")
    else:
        plan["scope"] = "protected_evaluation" if mutation == "stage" else "factual_training"
        (output / "plan.json").write_bytes(canonical_bytes(plan))
        prep = read_document(output / "preparation.json")
        prep["plan_sha256"] = file_sha256(output / "plan.json")
        (output / "preparation.json").write_bytes(canonical_bytes(prep))
    with pytest.raises(ValueError, match="replay"):
        run.verify(output)


@pytest.mark.parametrize(
    "mutation", ["no_assistant", "special_in_content", "no_eot", "too_short_context"]
)
def test_native_readout_cannot_silently_select_other_token(mutation):
    messages = [
        {"role": "user", "content": "Question?"},
        {"role": "assistant", "content": "Answer."},
    ]
    tokenizer = Tokenizer()
    limit = 4096
    if mutation == "no_assistant":
        messages[-1]["role"] = "user"
    elif mutation == "special_in_content":
        messages[-1]["content"] += capture.EOT
    elif mutation == "no_eot":
        tokenizer.convert_tokens_to_ids = lambda _: None
    else:
        limit = 1
    with pytest.raises(ValueError):
        capture.inspect_eot(tokenizer, messages, context_limit=limit)


def test_full_720_fixture_captures_fit_and_replay(isolated, monkeypatch):
    root, source = isolated
    patch_fixture_contract(monkeypatch)
    output = root / "run"
    run.prepare(output, source)
    _, training = run.verify(output)
    backend = Backend(training)
    report = run.execute(output, backend, progress=lambda _: None)
    assert backend.calls == report["capture_forwards"] == 720
    assert report["weighted_rows"] == 1080
    assert report["training_subjects"] == 144 and report["validation_subjects"] == 36
    assert report["recipe_gate_passed"] is True
    assert report["source_reporting_qualification"] == "not_run"
    assert report["main_study_authorized"] is report["calibrated"] is False
    assert (output / "fit/manifest.json").exists()
    assert run.replay(output, refit=True) == report
    with pytest.raises(FileExistsError, match="sealed"):
        run.execute(output, backend)
    assert backend.calls == 720
    # A coherent rehash cannot hide a source/job association edit.
    job = read_document(output / "plan.json")["capture_jobs"][0]
    path = output / "captures" / (job["job_id"] + ".json")
    record = read_document(path)
    record["source_prefix_sha256"] = "0" * 64
    path.write_bytes(canonical_bytes(record))
    seal = read_document(output / "manifest.json")
    seal["members"][path.relative_to(output).as_posix()] = file_sha256(path)
    (output / "manifest.json").write_bytes(canonical_bytes(seal))
    with pytest.raises(ValueError, match="identity"):
        run.replay(output)


def test_failed_capture_blocks_fitting_without_retry(isolated, monkeypatch):
    root, source = isolated
    patch_fixture_contract(monkeypatch)
    output = root / "run"
    run.prepare(output, source)
    _, training = run.verify(output)
    backend = Backend(training, fail_at=3)
    with pytest.raises(ValueError, match="Incomplete factual feature cohort"):
        run.execute(output, backend, progress=lambda _: None)
    assert backend.calls == 720
    assert not (output / "fit").exists()
    assert not (output / "fitting_started.json").exists()
    with pytest.raises(ValueError, match="Incomplete factual feature cohort"):
        run.execute(output, backend, resume_unstarted=True, progress=lambda _: None)
    assert backend.calls == 720


def test_native_receipt_counts_one_actual_capture(isolated, monkeypatch):
    root, source = isolated
    patch_fixture_contract(monkeypatch)
    plan, training = run.compile_plan(source, "fixture")
    backend = Backend(training)
    arrays, receipt = capture.capture_eot(backend, training["captures"][0]["messages"])
    assert backend.calls == receipt["model_forwards"] == receipt["model_calls"] == 1
    assert all(value.shape == (3,) for value in arrays.values())


def test_missing_format_cannot_pass_recipe_gate():
    manifest = {
        "selected_layer": 8,
        "candidate_results": [
            {"layer": 8, "weighted_validation_roc_auc": 1.0, "per_format_validation": {}}
        ],
    }
    policy = {
        "minimum_selected_weighted_validation_auc": 0.8,
        "minimum_each_format_validation_auc": 0.7,
    }
    with pytest.raises(ValueError, match="all three format"):
        run.recipe_gate(manifest, policy)


@pytest.fixture
def one_capture(isolated, monkeypatch):
    root, source = isolated
    patch_fixture_contract(monkeypatch)
    plan, training = run.compile_plan(source, "fixture")
    backend = Backend(training)
    job = plan["capture_jobs"][0]
    arrays, native = capture.capture_eot(backend, training["captures"][0]["messages"])
    output = root / "record-only-fixture"
    (output / "features").mkdir(parents=True)
    relative = f"features/{job['job_id']}.npz"
    with (output / relative).open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    record = {
        "job_id": job["job_id"],
        "job_sha256": digest(job),
        "source_prefix_sha256": job["messages_sha256"],
        "status": "scored",
        "native": native,
        "feature_file": relative,
        "feature_sha256": file_sha256(output / relative),
    }
    run.validate_record(output, record, job)
    return output, record, job


@pytest.mark.parametrize(
    "change",
    [
        "prompt_eot",
        "bool_id",
        "content",
        "prefix",
        "bool_forwards",
        "zero_calls",
        "wrong_signature",
    ],
)
def test_rehashed_native_receipt_cannot_select_wrong_site(one_capture, change):
    output, record, job = one_capture
    native = record["native"]
    contract_hash = native["feature_contract_sha256"]
    if change == "prompt_eot":
        native["eot_position"] = native["input_token_ids"].index(9)
    elif change == "bool_id":
        native["input_token_ids"][0] = True
        native["input_tokens_sha256"] = digest(native["input_token_ids"])
    elif change == "content":
        native["content_token_ids"] = [99]
    elif change == "prefix":
        native["prefix_token_ids"][0] += 1
    elif change == "bool_forwards":
        native["model_forwards"] = True
    elif change == "zero_calls":
        native["model_calls"] = 0
    else:
        native["feature_contract_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        run.validate_record(output, record, job, contract_sha256=contract_hash)
