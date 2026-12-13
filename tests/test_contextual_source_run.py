"""Adversarial executor checks with explicitly synthetic, disposable model fixtures.

The actual archived inputs are replayed once, but no model weights or real model
calls occur. Synthetic backends deliberately spoof coordinates only for driver
control-flow tests; their metadata labels that fact conspicuously.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from latent_probes import contextual_source_run as runner
from latent_probes.backends import GenerationResult
from latent_probes.contextual_claims import read_document
from latent_probes.provided_fact_contract import canonical_bytes, digest
from latent_probes.storage import file_sha256

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "docs/results/development/contextual-qualification-2026-12-07-v1/release"
CONFIG = ROOT / "data/contextual_claims/v1/source_verifier_config.json"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value) + b"\n")


@pytest.fixture(scope="module")
def genuine_inputs():
    """Source/byte replay of the real completed v1 release; no inference."""
    return runner._inputs(RELEASE)


@pytest.fixture
def prepared(tmp_path, monkeypatch, genuine_inputs):
    """Copy exact producers into a synthetic disposable project, never user data."""
    repo = tmp_path / "synthetic-project"
    for name in (*runner.SOURCES, runner.SPLIT_PATH):
        destination = repo / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    config = repo / "source-config.json"
    config.write_bytes(CONFIG.read_bytes())
    release = repo / "previous-release"
    release.mkdir()
    monkeypatch.setattr(runner, "PROJECT_ROOT", repo)

    def captured_inputs(path):
        assert Path(path) == release
        # This fixture replaces only repeated file access to the already-replayed
        # real release. The compiler, journal, record validator and analysis run.
        return genuine_inputs

    monkeypatch.setattr(runner, "_inputs", captured_inputs)
    output = tmp_path / "synthetic-run"
    plan = runner.prepare(release, config, output)
    return SimpleNamespace(repo=repo, config=config, release=release, output=output, plan=plan)


class SyntheticTokenizer:
    all_special_ids = [2]

    def __init__(self):
        self.literal_ids = {}
        self.literal_texts = {}

    def encode(self, text):
        if text not in self.literal_ids:
            identifier = 10000 + len(self.literal_ids)
            self.literal_ids[text] = identifier
            self.literal_texts[identifier] = text
        return [self.literal_ids[text]]

    def decode(self, identifiers, *, skip_special_tokens):
        return "".join(
            ""
            if skip_special_tokens and token == 2
            else "<EOS>"
            if token == 2
            else self.literal_texts[token]
            for token in identifiers
        )

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is True and add_generation_prompt is True
        return [100, int(digest(messages)[:7], 16)]


def synthetic_backend(prepared, genuine_inputs, *, fault=None):
    """Programmed gold fixtures prove software behavior, not model competence."""
    _, bank, _, _, _ = genuine_inputs
    cases = {case["case_id"]: case for case in bank["cases"]}
    expected = {}
    for job in prepared.plan["jobs"]:
        case = cases[job["case_id"]]
        expected[digest(job["messages"])] = case["answers"][
            case["states"][job["state_index"]]["supported_answer_index"]
        ]
    tokenizer = SyntheticTokenizer()
    calls = []

    def generate(messages, settings, seed, *, capture):
        assert settings == runner.GENERATION and settings.max_new_tokens == 64
        assert settings.do_sample is False and seed == runner.SEED and capture is False
        calls.append(copy.deepcopy(messages))
        number = len(calls)
        if fault == "interrupt" and number == 4:
            raise KeyboardInterrupt("Deliberately synthetic interrupted attempt")
        if fault == "technical" and number == 1:
            raise RuntimeError("Deliberately synthetic model failure")
        literal = expected[digest(messages)]
        finish = "length" if fault == "truncated" and number == 1 else "eos"
        return GenerationResult(
            text="forged text" if fault == "text" and number == 1 else literal,
            prompt_token_ids=[999]
            if fault == "prompt" and number == 1
            else tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True),
            generated_token_ids=tokenizer.encode(literal) + ([2] if finish == "eos" else []),
            finish_reason=finish,
        )

    settings = runner.EXPECTED_MODEL
    backend = SimpleNamespace(
        settings=settings,
        tokenizer=tokenizer,
        metadata={
            "is_test_fixture": False,
            "backend": "DELIBERATELY_SYNTHETIC_TEST_COORDINATES_NOT_MODEL_EVIDENCE",
            "model_id": settings.model_id,
            "resolved_revision": settings.revision,
            "chat_template_sha256": runner.EXPECTED_TEMPLATE,
            "dtype": settings.dtype,
            "quantization": settings.quantization,
            "capture_layers": settings.capture_layers,
        },
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096)),
        generate=generate,
    )
    return backend, calls


def test_real_plan_compiles_only_the_fixed_development_roster(genuine_inputs):
    plan = runner._compile(RELEASE, CONFIG, "fixed-test-timestamp")
    assert len(plan["jobs"]) == 72 and len({job["job_id"] for job in plan["jobs"]}) == 72
    pairs = {(job["case_id"], job["state_index"]) for job in plan["jobs"]}
    assert len(pairs) == 36 and len({case for case, _ in pairs}) == 18
    assert plan["generation"] == asdict(runner.GENERATION)
    assert plan["budgets"] == {"generations": 72, "unique_source_worlds": 36, "probe_fits": 0}
    assert plan["main_study_authorized"] is False and plan["human_semantic_review"] == "pending"
    assert plan["config"]["chat_template_sha256"] == runner.EXPECTED_TEMPLATE
    assert plan["config"]["model"]["model_id"] == "Qwen/Qwen2.5-7B-Instruct"
    for job in plan["jobs"]:
        assert job["messages_sha256"] == digest(job["messages"])
        payload = json.loads(job["messages"][1]["content"])
        assert set(payload) == {"Record", "Question", "Conclusions"}
        assert len(payload["Conclusions"]) == 2
    assert len(plan["source_sha256"]) == len(runner.SOURCES)


def test_preparation_is_zero_call_and_never_overwrites(prepared):
    receipt = read_document(prepared.output / "preparation.json")
    assert receipt == {"plan_sha256": file_sha256(prepared.output / "plan.json"), "model_calls": 0}
    assert runner.verify(prepared.output) == prepared.plan
    before = (prepared.output / "plan.json").read_bytes()
    with pytest.raises(FileExistsError):
        runner.prepare(prepared.release, prepared.config, prepared.output)
    assert (prepared.output / "plan.json").read_bytes() == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_id", "Qwen/something-else"),
        ("revision", "main"),
        ("dtype", "float16"),
        ("quantization", "8bit"),
        ("device", "auto"),
        ("capture_layers", [9]),
        ("max_input_tokens", 4096),
        ("local_files_only", False),
        ("allow_cpu_offload", True),
    ],
)
def test_compiler_pins_every_model_profile_field(prepared, field, value):
    config = read_document(prepared.config)
    config["model"][field] = value
    save(prepared.config, config)
    with pytest.raises(ValueError):
        runner._compile(prepared.release, prepared.config, "test")


@pytest.mark.parametrize("mutation", ["template", "extra_config", "schema"])
def test_compiler_rejects_nonmatching_template_or_config_shape(prepared, mutation):
    config = read_document(prepared.config)
    if mutation == "template":
        config["chat_template_sha256"] = "0" * 64
    elif mutation == "schema":
        config["schema"] = "future-other-run"
    else:
        config["main_study_authorized"] = True
    save(prepared.config, config)
    with pytest.raises(ValueError):
        runner._compile(prepared.release, prepared.config, "test")


@pytest.mark.parametrize(
    "mutation",
    ["budget", "policy", "scope", "authorization", "schema", "messages", "roster", "extra"],
)
def test_coherently_rehashed_plan_forgery_cannot_change_fixed_procedure(prepared, mutation):
    plan = read_document(prepared.output / "plan.json")
    if mutation == "budget":
        plan["budgets"]["generations"] = 144
    elif mutation == "policy":
        plan["policy"]["minimum_consensus_correct_worlds"] = 1
    elif mutation == "scope":
        plan["scope"] = "main_study"
    elif mutation == "authorization":
        plan["main_study_authorized"] = True
    elif mutation == "schema":
        plan["schema"] = "another_schema"
    elif mutation == "messages":
        plan["jobs"][0]["messages"][1]["content"] += "Nominated candidate: first answer."
        plan["jobs"][0]["messages_sha256"] = digest(plan["jobs"][0]["messages"])
    elif mutation == "roster":
        plan["jobs"][0] = copy.deepcopy(plan["jobs"][1])
    else:
        plan["posthoc_selection"] = "best result"
    save(prepared.output / "plan.json", plan)
    save(
        prepared.output / "preparation.json",
        {"plan_sha256": file_sha256(prepared.output / "plan.json"), "model_calls": 0},
    )
    with pytest.raises(ValueError, match="full fixed-method replay"):
        runner.verify(prepared.output)


def test_source_tampering_fails_even_if_plan_receipt_is_rehashed(prepared):
    source = prepared.repo / runner.SOURCES[-2]
    source.write_bytes(source.read_bytes() + b"\n# altered source\n")
    with pytest.raises(ValueError, match="full fixed-method replay"):
        runner.verify(prepared.output)


def test_preparation_receipt_rejects_changed_plan_without_rehash(prepared):
    path = prepared.output / "plan.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="plan changed"):
        runner.verify(prepared.output)


@pytest.mark.parametrize(
    "field,value",
    [
        ("is_test_fixture", True),
        ("is_test_fixture", 0),
        ("resolved_revision", "main"),
        ("chat_template_sha256", "0" * 64),
        ("model_id", "another-checkpoint"),
        ("dtype", "float32"),
        ("quantization", "none"),
        ("capture_layers", [7]),
    ],
)
def test_backend_declared_coordinates_must_match_before_any_generation(
    prepared, genuine_inputs, field, value
):
    backend, calls = synthetic_backend(prepared, genuine_inputs)
    backend.metadata[field] = value
    with pytest.raises(ValueError, match="profile differs"):
        runner.execute(prepared.output, backend, progress=lambda value: None)
    assert calls == [] and not (prepared.output / "execution_started.json").exists()


def test_backend_settings_change_is_rejected_before_any_generation(prepared, genuine_inputs):
    backend, calls = synthetic_backend(prepared, genuine_inputs)
    backend.settings = replace(backend.settings, max_input_tokens=4096)
    with pytest.raises(ValueError, match="profile differs"):
        runner.execute(prepared.output, backend, progress=lambda value: None)
    assert calls == []


def test_all_contexts_preflight_before_any_generation(prepared, genuine_inputs):
    backend, calls = synthetic_backend(prepared, genuine_inputs)
    backend.model.config.max_position_embeddings = 65
    with pytest.raises(ValueError, match="context exceeds"):
        runner.execute(prepared.output, backend, progress=lambda value: None)
    assert calls == []


def test_synthetic_driver_runs_once_with_exact_native_receipts_and_all_denominators(
    prepared, genuine_inputs
):
    backend, calls = synthetic_backend(prepared, genuine_inputs)
    report = runner.execute(prepared.output, backend, progress=lambda value: None)
    assert len(calls) == 72 and report["source_worlds"]["consensus_correct"] == 36
    assert report["derived_reference"]["summary"]["scheduled"] == 216
    assert report["derived_natural"]["summary"]["scheduled"] == 72
    assert report["derived_natural"]["summary"]["correct"] == 72
    assert report["gate"]["passed"] is True
    assert report["main_study_authorized"] is False and report["human_semantic_review"] == "pending"
    manifest = read_document(prepared.output / "manifest.json")
    assert len(manifest["members"]) == 72
    for job in prepared.plan["jobs"]:
        path = prepared.output / "natural" / (job["job_id"] + ".json")
        record = read_document(path)
        runner.validate_record(record, job, tokenizer=backend.tokenizer)
        assert manifest["members"]["natural/" + path.name] == file_sha256(path)
    with pytest.raises(FileExistsError, match="sealed"):
        runner.execute(prepared.output, backend, resume_unstarted=True, progress=lambda value: None)
    assert len(calls) == 72


@pytest.mark.parametrize("fault", ["technical", "prompt", "text", "truncated"])
def test_failed_attempts_retained_without_resampling(prepared, genuine_inputs, fault):
    backend, calls = synthetic_backend(prepared, genuine_inputs, fault=fault)
    report = runner.execute(prepared.output, backend, progress=lambda value: None)
    assert len(calls) == 72
    assert report["gate"]["passed"] is False
    assert report["source_worlds"]["scheduled"] == 36
    assert report["derived_reference"]["summary"]["scheduled"] == 216
    assert report["derived_natural"]["summary"]["scheduled"] == 72
    first = read_document(
        prepared.output / "natural" / (prepared.plan["jobs"][0]["job_id"] + ".json")
    )
    if fault == "truncated":
        assert first["status"] == "truncated"
    else:
        assert first["status"] == "technical_failure"
        if fault != "technical":
            assert first["generation"] is not None, (
                "Forensic receipts must survive validation failures"
            )


def test_resume_runs_only_never_started_jobs_and_never_retries_interruption(
    prepared, genuine_inputs
):
    backend, calls = synthetic_backend(prepared, genuine_inputs, fault="interrupt")
    with pytest.raises(KeyboardInterrupt):
        runner.execute(prepared.output, backend, progress=lambda value: None)
    assert len(calls) == 4 and not (prepared.output / ".writer.lock").exists()
    with pytest.raises(FileExistsError, match="Explicit resume"):
        runner.execute(prepared.output, backend, progress=lambda value: None)
    assert len(calls) == 4
    report = runner.execute(
        prepared.output, backend, resume_unstarted=True, progress=lambda value: None
    )
    assert len(calls) == 72, "Interrupted fourth attempt must not be repeated"
    interrupted = read_document(
        prepared.output / "natural" / (prepared.plan["jobs"][3]["job_id"] + ".json")
    )
    assert interrupted["status"] == "technical_failure" and "no retry" in interrupted["error"]
    assert report["gate"]["passed"] is False


def test_resume_authenticates_previously_completed_native_receipts(prepared, genuine_inputs):
    backend, calls = synthetic_backend(prepared, genuine_inputs, fault="interrupt")
    with pytest.raises(KeyboardInterrupt):
        runner.execute(prepared.output, backend, progress=lambda value: None)
    path = prepared.output / "natural" / (prepared.plan["jobs"][0]["job_id"] + ".json")
    record = read_document(path)
    record["generation"]["text"] = record["generation"]["raw_text"] = "Forged literal"
    save(path, record)
    with pytest.raises(ValueError, match="native input/decode"):
        runner.execute(prepared.output, backend, resume_unstarted=True, progress=lambda value: None)
    assert len(calls) == 4


@pytest.mark.parametrize("alteration", ["backend", "plan"])
def test_resume_start_receipt_must_match(prepared, genuine_inputs, alteration):
    backend, calls = synthetic_backend(prepared, genuine_inputs, fault="interrupt")
    with pytest.raises(KeyboardInterrupt):
        runner.execute(prepared.output, backend, progress=lambda value: None)
    path = prepared.output / "execution_started.json"
    start = read_document(path)
    if alteration == "backend":
        start["backend"]["dtype"] = "float16"
    else:
        start["plan_sha256"] = "0" * 64
    save(path, start)
    with pytest.raises(ValueError, match="Resumed source inference profile"):
        runner.execute(prepared.output, backend, resume_unstarted=True, progress=lambda value: None)
    assert len(calls) == 4


def test_unexpected_journal_file_and_concurrent_lock_are_rejected(prepared, genuine_inputs):
    backend, calls = synthetic_backend(prepared, genuine_inputs)
    with runner._lock(prepared.output):
        with pytest.raises(FileExistsError):
            runner.execute(prepared.output, backend, progress=lambda value: None)
    assert calls == []
    folder = prepared.output / "natural"
    folder.mkdir()
    save(folder / "unscheduled.json", {})
    save(
        prepared.output / "execution_started.json",
        {
            "plan_sha256": file_sha256(prepared.output / "plan.json"),
            "backend": backend.metadata,
            "environment": {"fixture": "synthetic start receipt"},
        },
    )
    with pytest.raises(ValueError, match="Unexpected source inference artifact"):
        runner.execute(prepared.output, backend, resume_unstarted=True, progress=lambda value: None)
    assert calls == []


@pytest.fixture
def saved_record(prepared, genuine_inputs):
    backend, _ = synthetic_backend(prepared, genuine_inputs)
    job = prepared.plan["jobs"][0]
    result = backend.generate(job["messages"], runner.GENERATION, runner.SEED, capture=False)
    generation = result.record()
    generation["raw_text"] = backend.tokenizer.decode(
        generation["generated_token_ids"], skip_special_tokens=True
    )
    return (
        {
            "job_id": job["job_id"],
            "job_sha256": digest(job),
            "source_prefix_sha256": job["messages_sha256"],
            "status": "complete",
            "generation": generation,
        },
        job,
        backend.tokenizer,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("prompt_token_ids", [-1]),
        ("prompt_token_ids", [True]),
        ("prompt_token_ids", []),
        ("generated_token_ids", [-1]),
        ("generated_token_ids", [True]),
        ("generated_token_ids", []),
        ("generated_token_ids", [10] * 65),
        ("finish_reason", "unknown"),
        ("raw_text", "Different text"),
    ],
)
def test_record_validator_rejects_malformed_saved_receipts(saved_record, field, value):
    record, job, _ = saved_record
    record["generation"][field] = value
    with pytest.raises(ValueError):
        runner.validate_record(record, job)


@pytest.mark.parametrize("field", ["job_id", "job_sha256", "source_prefix_sha256"])
def test_record_validator_rejects_cross_job_receipts(saved_record, field):
    record, job, _ = saved_record
    record[field] = "another-job"
    with pytest.raises(ValueError, match="another job"):
        runner.validate_record(record, job)


def test_cli_refuses_sealed_run_before_loading_model(prepared, monkeypatch):
    path = ROOT / "scripts/run_contextual_source_verifier.py"
    spec = importlib.util.spec_from_file_location("source_verifier_cli_test", path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    import latent_probes.backends as backends

    monkeypatch.setattr(backends, "HFBackend", lambda *a: pytest.fail("Model must not load"))
    save(prepared.output / "manifest.json", {"not": "a retry authorization"})
    monkeypatch.setattr(sys, "argv", [str(path), "execute", "--run", str(prepared.output)])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


@pytest.fixture
def sealed(prepared, genuine_inputs):
    backend, calls = synthetic_backend(prepared, genuine_inputs)
    report = runner.execute(prepared.output, backend, progress=lambda value: None)
    return prepared, backend, calls, report


def test_synthetic_saved_run_replays_with_and_without_native_tokenizer(sealed):
    prepared, backend, calls, _ = sealed
    plain = runner.replay_run(prepared.output)
    native = runner.replay_run(prepared.output, tokenizer=backend.tokenizer)
    assert plain["records_checked"] == native["records_checked"] == 72
    assert plain["native_tokenizer_checked"] is False
    assert native["native_tokenizer_checked"] is True
    assert native["source_gate_passed"] is True
    assert native["model_calls"] == 0 and native["main_study_authorized"] is False
    assert len(calls) == 72


def test_replay_authenticates_raw_hash_before_parsing_records(sealed):
    prepared, _, _, _ = sealed
    path = prepared.output / "natural" / (prepared.plan["jobs"][0]["job_id"] + ".json")
    path.write_bytes(b"not json; raw hash must fail before parse")
    with pytest.raises(ValueError, match="raw bytes differ"):
        runner.replay_run(prepared.output)


def test_replay_rejects_coherently_rehashed_cross_job_record(sealed):
    prepared, _, _, _ = sealed
    job = prepared.plan["jobs"][0]
    relative = "natural/" + job["job_id"] + ".json"
    path = prepared.output / relative
    record = read_document(path)
    record["job_id"] = prepared.plan["jobs"][1]["job_id"]
    save(path, record)
    manifest = read_document(prepared.output / "manifest.json")
    manifest["members"][relative] = file_sha256(path)
    save(prepared.output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="another job"):
        runner.replay_run(prepared.output)


def test_replay_rejects_coherently_rehashed_report_forgery(sealed):
    prepared, _, _, _ = sealed
    path = prepared.output / "report.json"
    report = read_document(path)
    report["source_worlds"]["consensus_correct"] = 35
    save(path, report)
    manifest = read_document(prepared.output / "manifest.json")
    manifest["report_sha256"] = file_sha256(path)
    save(prepared.output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="analysis does not replay"):
        runner.replay_run(prepared.output)


@pytest.mark.parametrize("mutation", ["missing_member", "extra_file", "main_authorized"])
def test_replay_requires_fixed_inventory_and_provisional_scope(sealed, mutation):
    prepared, _, _, _ = sealed
    manifest = read_document(prepared.output / "manifest.json")
    if mutation == "missing_member":
        manifest["members"].pop(next(iter(manifest["members"])))
    elif mutation == "extra_file":
        save(prepared.output / "natural/extra.json", {})
    else:
        manifest["main_study_authorized"] = True
    save(prepared.output / "manifest.json", manifest)
    with pytest.raises(ValueError):
        runner.replay_run(prepared.output)


@pytest.mark.parametrize("field,value", [("model_id", "another-model"), ("is_test_fixture", 0)])
def test_replay_rejects_rehashed_start_profile_forgery(sealed, field, value):
    prepared, _, _, _ = sealed
    path = prepared.output / "execution_started.json"
    start = read_document(path)
    start["backend"][field] = value
    save(path, start)
    manifest = read_document(prepared.output / "manifest.json")
    manifest["start_sha256"] = file_sha256(path)
    save(prepared.output / "manifest.json", manifest)
    with pytest.raises(ValueError):
        runner.replay_run(prepared.output)


def test_replay_rejects_metadata_changed_during_final_source_verification(sealed, monkeypatch):
    prepared, _, _, _ = sealed
    real_verify = runner.verify
    seen = []

    def racing_verify(output):
        result = real_verify(output)
        seen.append(output)
        if len(seen) == 2:
            path = Path(output) / "manifest.json"
            path.write_bytes(path.read_bytes() + b" ")
        return result

    monkeypatch.setattr(runner, "verify", racing_verify)
    with pytest.raises(ValueError, match="evidence changed during replay"):
        runner.replay_run(prepared.output)


@pytest.mark.parametrize("changed", ["producer", "config", "plan"])
def test_mutation_during_execution_stops_before_the_next_generation(
    prepared, genuine_inputs, changed
):
    backend, calls = synthetic_backend(prepared, genuine_inputs)
    generate = backend.generate
    path = (
        prepared.repo / runner.SOURCES[-2]
        if changed == "producer"
        else prepared.config
        if changed == "config"
        else prepared.output / "plan.json"
    )

    def mutation_after_inflight_generation(*args, **kwargs):
        result = generate(*args, **kwargs)
        if len(calls) == 1:
            path.write_bytes(path.read_bytes() + b" ")
        return result

    backend.generate = mutation_after_inflight_generation
    with pytest.raises(ValueError, match="producer/plan/config changed"):
        runner.execute(prepared.output, backend, progress=lambda value: None)
    assert len(calls) == 1
    assert not (prepared.output / "manifest.json").exists()
    assert not (prepared.output / ".writer.lock").exists()


@pytest.mark.parametrize("entry", ["driver", "cli"])
def test_orphan_completed_journal_cannot_be_adopted_under_a_new_profile(
    prepared, saved_record, genuine_inputs, monkeypatch, entry
):
    record, job, _ = saved_record
    path = prepared.output / "natural" / (job["job_id"] + ".json")
    save(path, record)
    before = path.read_bytes()
    assert not (prepared.output / "execution_started.json").exists()
    if entry == "driver":
        backend, calls = synthetic_backend(prepared, genuine_inputs)
        with pytest.raises(FileExistsError, match="Orphan source records"):
            runner.execute(
                prepared.output, backend, resume_unstarted=True, progress=lambda value: None
            )
        assert calls == []
    else:
        script = ROOT / "scripts/run_contextual_source_verifier.py"
        spec = importlib.util.spec_from_file_location("source_verifier_orphan_cli_test", script)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        import latent_probes.backends as backends

        monkeypatch.setattr(backends, "HFBackend", lambda *a: pytest.fail("Model must not load"))
        monkeypatch.setattr(
            sys,
            "argv",
            [str(script), "execute", "--run", str(prepared.output), "--resume-unstarted"],
        )
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 2
    assert path.read_bytes() == before
    assert not (prepared.output / "execution_started.json").exists()


def test_replay_retains_failed_attempt_and_full_denominators(prepared, genuine_inputs):
    backend, calls = synthetic_backend(prepared, genuine_inputs, fault="technical")
    report = runner.execute(prepared.output, backend, progress=lambda value: None)
    receipt = runner.replay_run(prepared.output)
    assert report["source_worlds"]["attempt_statuses"]["technical_failure"] == 1
    assert receipt["source_gate_passed"] is False and receipt["records_checked"] == 72
    assert report["derived_reference"]["summary"]["scheduled"] == 216
    assert report["derived_natural"]["summary"]["scheduled"] == 72
    assert len(calls) == 72


def test_interrupted_seal_reuses_exact_reconstructed_report_without_new_calls(
    prepared, genuine_inputs, monkeypatch
):
    backend, calls = synthetic_backend(prepared, genuine_inputs)
    original = runner._new
    interrupted = False

    def write(path, value):
        nonlocal interrupted
        if path.name == "manifest.json" and not interrupted:
            interrupted = True
            raise RuntimeError("synthetic interruption after report")
        return original(path, value)

    monkeypatch.setattr(runner, "_new", write)
    with pytest.raises(RuntimeError, match="after report"):
        runner.execute(prepared.output, backend, progress=lambda value: None)
    raw = (prepared.output / "report.json").read_bytes()
    assert len(calls) == 72 and not (prepared.output / "manifest.json").exists()
    runner.execute(prepared.output, backend, resume_unstarted=True, progress=lambda value: None)
    assert len(calls) == 72
    assert (prepared.output / "report.json").read_bytes() == raw
    assert runner.replay_run(prepared.output)["source_gate_passed"] is True


def test_orphan_report_is_rejected_without_generation(prepared, genuine_inputs):
    backend, calls = synthetic_backend(prepared, genuine_inputs)
    save(prepared.output / "report.json", {"not": "an execution receipt"})
    with pytest.raises(FileExistsError, match="Orphan"):
        runner.execute(prepared.output, backend, progress=lambda value: None)
    assert calls == []
