"""Matched-prefix journals and refusal gates using synthetic CPU backends."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes import behavior_qualification_run as run
from latent_probes import transport_capture
from latent_probes.backends import GenerationResult
from latent_probes.fresh_readout_capture import panel_sites
from latent_probes.storage import atomic_json, atomic_npz, canonical_hash, file_sha256, read_json

REAL_ROOT = Path(__file__).resolve().parents[1]
OLD_BANK = REAL_ROOT / "data/belief_main/format_adaptation_v1/compiled_v1/bank.json"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    repo = tmp_path / "repository"
    repo.mkdir()
    monkeypatch.setattr(run, "ROOT", repo)
    monkeypatch.setattr(transport_capture, "ROOT", repo)
    for relative in (
        *run.SOURCE_FILES,
        "docs/BEHAVIOR_QUALIFICATION_PROTOCOL_V2.md",
        "src/historical_fixture.py",
    ):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixed fixture source " + relative, encoding="utf-8")
    bank = repo / "bank.json"
    write(bank, read_json(OLD_BANK))
    base = run.qualification_rows(read_json(bank))
    environment = {"python": "fixture", "platform": "fixture", "packages": {"numpy": "fixture"}}
    monkeypatch.setattr(run, "environment_info", lambda: copy.deepcopy(environment))
    binding = {"fixture": True, "answer_token_ids": {"YES": 5, "NO": 6}}
    monkeypatch.setattr(run, "tokenizer_binding", lambda t: copy.deepcopy(binding))
    monkeypatch.setattr(run, "token_ids", lambda tokenizer, messages: list(tokenizer.ids))
    monkeypatch.setattr(
        run,
        "prepare_row",
        lambda tokenizer, row, max_tokens: {
            **copy.deepcopy(row),
            "prompt_token_ids": [10, 20, 30],
            "prompt_token_ids_sha256": canonical_hash([10, 20, 30]),
            "token_positions": {"account_last": 0, "query_location_last": 1, "prompt_last": 2},
        },
    )

    def fitted(directory, **kwargs):
        model = Path(directory).name.removesuffix("_fit")
        arrays = {
            "mean": np.zeros(3, dtype=np.float64),
            "scale": np.ones(3, dtype=np.float64),
            "Offset__B_offset": np.zeros(4, dtype=np.float64),
        }
        for arm in run.ARMS:
            arrays[arm + "__coef"] = np.zeros((4, 3), dtype=np.float64)
            arrays[arm + "__intercept"] = np.array([1.0, -1.0, 1.0, -1.0])
        return {"model_key": model, "site": run.MODEL_SITES[model], "hidden_size": 3}, arrays

    monkeypatch.setattr(run, "validate_bundle", fitted)
    prepared, old = tmp_path / "prepared", tmp_path / "old"
    for model in ("llama", "qwen"):
        settings = {
            "model_id": run.MODELS[model]["model_id"],
            "revision": run.MODELS[model]["revision"],
            "dtype": "bfloat16",
            "quantization": "4bit",
            "device": "cuda",
            "capture_layers": [8, 16, 24, 30] if model == "llama" else [7, 14, 21, 26],
            "max_input_tokens": 2048,
            "max_memory": None,
            "allow_cpu_offload": False,
            "local_files_only": True,
        }
        previous = {
            "model_key": model,
            "model_settings": settings,
            "model_type": "llama" if model == "llama" else "qwen2",
            "decoder_blocks": 32 if model == "llama" else 28,
            "hidden_size": 3,
            "vocab_size": 20,
            "max_position_embeddings": 32768,
            "forward_contract": {},
            "tokenizer": binding,
            "sites": panel_sites(model),
            "position_order": ["account_last", "query_location_last", "prompt_last"],
            "original_site": "fixture",
            "site": run.MODEL_SITES[model],
            "test_fixture": True,
            "engineering_row": base[0],
            "source_sha256": {
                "src/historical_fixture.py": file_sha256(repo / "src/historical_fixture.py")
            },
        }
        write(old / model / "protocol.json", previous)
        for name in ("settings.json", "coefficients.npz", "fit_manifest.json"):
            path = old / (model + "_fit") / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((model + name).encode())
        run.prepare(
            bank,
            model,
            old / model / "protocol.json",
            old / (model + "_fit"),
            prepared / model,
            protocol_path="docs/BEHAVIOR_QUALIFICATION_PROTOCOL_V2.md",
            tokenizer=SimpleNamespace(ids=[10, 20, 30]),
            bank_loader=read_json,
            test_fixture=True,
        )
    seal_path = tmp_path / "seal.json"
    run.seal(prepared, seal_path, allow_test_fixture=True)
    return SimpleNamespace(
        repo=repo,
        bank=bank,
        old=old,
        prepared=prepared,
        seal_path=seal_path,
        output=tmp_path / "captured",
        environment=environment,
    )


def test_preparation_is_exposed_development_and_preserves_user_bytes(setup):
    protocol = read_json(setup.prepared / "llama/protocol.json")
    assert protocol["development_only"] is True and protocol["confirmatory"] is False
    assert (
        protocol["preflight"]["cohort_prefills"]
        == protocol["preflight"]["cohort_generations"]
        == 512
    )
    assert protocol["preflight"]["model_weights_loaded"] is False
    original = {row["row_id"]: row for row in run.qualification_rows(read_json(setup.bank))}
    for row in protocol["planned_rows"]:
        assert row["messages"][1] == original[row["row_id"]]["messages"][1]
        assert row["messages"][0]["content"].startswith(
            original[row["row_id"]]["messages"][0]["content"]
        )
        assert row["prompt_token_ids"] == [10, 20, 30]
    assert all(Path(name).is_absolute() for name in protocol["historical_source_sha256"])


@pytest.mark.parametrize(
    "target", ["source", "bank", "llama_fit", "qwen_fit", "other_protocol", "seal"]
)
def test_changed_bound_evidence_blocks_before_any_backend(setup, target):
    targets = {
        "source": setup.repo / run.SOURCE_FILES[0],
        "bank": setup.bank,
        "llama_fit": setup.old / "llama_fit/coefficients.npz",
        "qwen_fit": setup.old / "qwen_fit/coefficients.npz",
        "other_protocol": setup.prepared / "qwen/protocol.json",
        "seal": setup.seal_path,
    }
    path = targets[target]
    path.write_bytes(path.read_bytes() + b"changed")
    calls = []
    with pytest.raises((ValueError, json.JSONDecodeError)):
        run.execute(
            setup.prepared / "llama",
            setup.output,
            seal_path=setup.seal_path,
            backend_factory=lambda s: calls.append(s),
            allow_test_fixture=True,
        )
    assert calls == [] and not setup.output.exists()


def test_real_backend_and_public_fixture_escape_are_rejected(setup):
    with pytest.raises(ValueError, match="exposed development"):
        run.execute(setup.prepared / "llama", setup.output, seal_path=setup.seal_path)
    with pytest.raises(ValueError, match="real model backend"):
        run.execute(
            setup.prepared / "llama",
            setup.output,
            seal_path=setup.seal_path,
            allow_test_fixture=True,
        )


def test_environment_drift_blocks_before_backend(setup, monkeypatch):
    monkeypatch.setattr(run, "numerical_environment", lambda: {"python": "different"})
    calls = []
    with pytest.raises(ValueError, match="environment changed"):
        run.execute(
            setup.prepared / "llama",
            setup.output,
            seal_path=setup.seal_path,
            backend_factory=lambda s: calls.append(s),
            allow_test_fixture=True,
        )
    assert calls == []


def measure(backend, protocol, digest, planned, directory, *, engineering=False):
    if not engineering:
        assert (directory.parent / "started.json").is_file()
        backend.current_attempt = directory.parent
    directory.mkdir(parents=True, exist_ok=False)
    atomic_json(
        directory / "started.json", {"row_id": planned["row_id"], "protocol_sha256": digest}
    )
    values = np.arange(36, dtype=np.float32).reshape(12, 3)
    summary = {
        "vocab_size": 20,
        "yes_logit": 2.0,
        "no_logit": -1.0,
        "yes_minus_no": 3.0,
        "argmax_token_id": 5,
    }
    atomic_npz(directory / "raw_forward.npz", features=values)
    atomic_npz(
        directory / "arrays.npz",
        features=values,
        output_candidate_logits=np.array([2.0, -1.0], dtype=np.float32),
        output_candidate_token_ids=np.array([5, 6]),
        output_summary_sha256=np.asarray(canonical_hash(summary)),
        site_token_indices=np.array([0, 1, 2] * 4),
    )
    record = {
        **planned,
        "status": "complete",
        "protocol_sha256": digest,
        "output_logits": summary,
        "arrays_sha256": file_sha256(directory / "arrays.npz"),
        "raw_forward_sha256": file_sha256(directory / "raw_forward.npz"),
        "output_candidate_order": ["YES", "NO"],
        "capture": {"hook_alignment_checked": engineering},
        "elapsed_seconds": 0.005,
    }
    atomic_json(directory / "complete.json", record)
    return record


class Backend:
    def __init__(self, *, mode="good"):
        self.mode = mode
        self.tokenizer = SimpleNamespace(ids=[10, 20, 30], eos_token_id=9)
        self.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[9]))
        self.metadata = {"fixture": True}
        self.calls = []
        self.closed = False

    def generate(self, messages, settings, seed, *, capture):
        assert (
            capture is False
            and settings.max_new_tokens == 512
            and settings.do_sample is False
            and seed == 20261130
        )
        assert (self.current_attempt / "prefill/complete.json").is_file()
        assert (self.current_attempt / "generation_started.json").is_file()
        self.calls.append(copy.deepcopy(messages))
        if self.mode == "exception":
            raise RuntimeError("synthetic generation failure")
        ids = [42] if self.mode == "prefix" else list(self.tokenizer.ids)
        generated = [1] * 512 if self.mode == "cap" else [1, 9]
        reason = "length" if self.mode == "cap" else "eos"
        if self.mode == "wrong_eos":
            generated = [1, 8]
        return GenerationResult(
            text="Reasoning.\nANSWER:NO",
            prompt_token_ids=ids,
            generated_token_ids=generated,
            finish_reason=reason,
            elapsed_seconds=0.01,
        )

    def close(self):
        self.closed = True


@pytest.fixture
def executable(setup, monkeypatch):
    monkeypatch.setattr(run, "_validate_backend", lambda b, p: None)
    monkeypatch.setattr(run, "runtime_snapshot", lambda b: {"fixture": True})
    monkeypatch.setattr(run, "_measure_row", measure)
    return setup


def test_actual_512_row_journals_pair_prefix_scores_and_completion(executable):
    fixture = executable
    backend = Backend()
    result = run.execute(
        fixture.prepared / "llama",
        fixture.output,
        seal_path=fixture.seal_path,
        backend_factory=lambda s: backend,
        allow_test_fixture=True,
    )
    assert result["status"] == "complete"
    assert (
        result["cohort_prefills"] == result["cohort_generations"] == result["completed_rows"] == 512
    )
    assert len(backend.calls) == 512 and backend.closed
    rows = read_json(fixture.output / "rows.json")
    assert (
        rows["development_only"] is True
        and rows["confirmatory"] is False
        and rows["human_review_complete"] is False
    )
    for row in rows["rows"]:
        assert row["generation"]["prompt_token_ids"] == row["prompt_token_ids"] == [10, 20, 30]
        assert row["parsed"] == {"valid": True, "verdict": 0, "invalid_reason": None}
        assert set(row["latent"]) == set(run.ARMS)
        assert row["mixed_verdict"] == row["latent"]["Mixed512"]["verdict"] == 0
        assert row["capture_elapsed_seconds"] == 0.005
        assert (fixture.output / "journal" / row["attempt_id"] / "raw_generation.json").is_file()
    with np.load(fixture.output / "features.npz", allow_pickle=False) as arrays:
        assert arrays["features"].shape == (512, 3)
        assert len(set(arrays["attempt_ids"].tolist())) == 512
        np.testing.assert_array_equal(arrays["features"][0], [12, 13, 14])
    with pytest.raises(ValueError, match="execution claim"):
        run.execute(
            fixture.prepared / "llama",
            fixture.output.with_name("new_name_after_success"),
            seal_path=fixture.seal_path,
            backend_factory=lambda s: backend,
            allow_test_fixture=True,
        )
    assert len(backend.calls) == 512


def test_length_stops_are_retained_as_invalid_without_retry(executable):
    fixture = executable
    backend = Backend(mode="cap")
    run.execute(
        fixture.prepared / "llama",
        fixture.output,
        seal_path=fixture.seal_path,
        backend_factory=lambda s: backend,
        allow_test_fixture=True,
    )
    rows = read_json(fixture.output / "rows.json")["rows"]
    assert len(backend.calls) == 512 and len(rows) == 512
    assert all(not row["parsed"]["valid"] and row["parsed"]["verdict"] is None for row in rows)
    assert all(len(row["generation"]["generated_token_ids"]) == 512 for row in rows)


@pytest.mark.parametrize(
    "mode,error",
    [
        ("prefix", "prefix differs"),
        ("wrong_eos", "finish reason"),
        ("exception", "synthetic generation"),
    ],
)
def test_generation_failure_preserves_attempt_and_cannot_repeat(executable, mode, error):
    fixture = executable
    backend = Backend(mode=mode)
    with pytest.raises((ValueError, RuntimeError), match=error):
        run.execute(
            fixture.prepared / "llama",
            fixture.output,
            seal_path=fixture.seal_path,
            backend_factory=lambda s: backend,
            allow_test_fixture=True,
        )
    manifest = read_json(fixture.output / "manifest.json")
    assert manifest["status"] == "failed_preserved" and manifest["completed_rows"] == 0
    journal = next((fixture.output / "journal").iterdir())
    assert (journal / "started.json").is_file() and (journal / "generation_started.json").is_file()
    assert (journal / "prefill/complete.json").is_file() and (journal / "failure.json").is_file()
    if mode != "exception":
        assert (journal / "raw_generation.json").is_file()
    assert backend.closed and len(backend.calls) == 1
    with pytest.raises(ValueError, match="no retry"):
        run.execute(
            fixture.prepared / "llama",
            fixture.output,
            seal_path=fixture.seal_path,
            backend_factory=lambda s: backend,
            allow_test_fixture=True,
        )
    assert len(backend.calls) == 1


def test_changed_prefix_before_prefill_starts_no_generation(executable):
    fixture = executable
    backend = Backend()
    backend.tokenizer.ids = [99]
    with pytest.raises(ValueError, match="before prefill"):
        run.execute(
            fixture.prepared / "llama",
            fixture.output,
            seal_path=fixture.seal_path,
            backend_factory=lambda s: backend,
            allow_test_fixture=True,
        )
    assert backend.calls == []
    journal = next((fixture.output / "journal").iterdir())
    assert (journal / "started.json").is_file() and not (journal / "prefill").exists()


def test_model_plan_cannot_retry_into_a_different_new_output(executable):
    fixture = executable
    backend = Backend(mode="exception")
    with pytest.raises(RuntimeError, match="synthetic generation"):
        run.execute(
            fixture.prepared / "llama",
            fixture.output,
            seal_path=fixture.seal_path,
            backend_factory=lambda s: backend,
            allow_test_fixture=True,
        )
    claim = read_json(fixture.prepared / "llama/execution_claim.json")
    assert claim["output"] == str(fixture.output)
    other = fixture.output.with_name("different_output_name")
    with pytest.raises(ValueError, match="execution claim"):
        run.execute(
            fixture.prepared / "llama",
            other,
            seal_path=fixture.seal_path,
            backend_factory=lambda s: backend,
            allow_test_fixture=True,
        )
    assert not other.exists() and len(backend.calls) == 1


def test_empty_unknown_execution_claim_blocks_backend(executable):
    fixture = executable
    (fixture.prepared / "llama/execution_claim.json").write_bytes(b"")
    calls = []
    with pytest.raises(ValueError, match="execution claim"):
        run.execute(
            fixture.prepared / "llama",
            fixture.output,
            seal_path=fixture.seal_path,
            backend_factory=lambda s: calls.append(s),
            allow_test_fixture=True,
        )
    assert calls == [] and not fixture.output.exists()


def test_checkpoint_execution_claims_are_independent(executable):
    fixture = executable
    calls = []

    def stop(settings):
        calls.append(settings.model_id)
        raise RuntimeError("backend construction stopped by fixture")

    for model in ("llama", "qwen"):
        with pytest.raises(RuntimeError, match="construction stopped"):
            run.execute(
                fixture.prepared / model,
                fixture.output.with_name(model + "_attempt"),
                seal_path=fixture.seal_path,
                backend_factory=stop,
                allow_test_fixture=True,
            )
        assert (fixture.prepared / model / "execution_claim.json").is_file()
    assert calls == [run.MODELS[model]["model_id"] for model in ("llama", "qwen")]


def test_engineering_failure_blocks_entire_cohort(executable, monkeypatch):
    fixture = executable
    backend = Backend()
    calls = []

    def fail(backend, protocol, digest, planned, directory, *, engineering=False):
        calls.append(engineering)
        directory.mkdir()
        atomic_json(directory / "started.json", {"engineering": engineering})
        raise RuntimeError("engineering failed")

    monkeypatch.setattr(run, "_measure_row", fail)
    with pytest.raises(RuntimeError, match="engineering failed"):
        run.execute(
            fixture.prepared / "llama",
            fixture.output,
            seal_path=fixture.seal_path,
            backend_factory=lambda s: backend,
            allow_test_fixture=True,
        )
    assert calls == [True] and not (fixture.output / "journal").exists()
    assert backend.calls == [] and backend.closed


def test_cli_has_neither_resume_nor_fixture_escape():
    from scripts import run_behavior_qualification

    for flag in ("--resume", "--allow-test-fixture"):
        with pytest.raises(SystemExit):
            run_behavior_qualification.main(
                ["execute", "--prepared", "p", "--seal", "s", "--output", "o", flag]
            )
