"""Capture authorization, exact journals and fatal attempts without model weights."""

import copy
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from latent_probes import transport_capture as capture
from latent_probes.storage import atomic_json, atomic_npz, canonical_hash, file_sha256, read_json


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def row(renderer, *, group="new_00"):
    return {
        "row_id": "new_00_asserted_" + renderer,
        "group_id": group,
        "partition": "test",
        "split": "test",
        "renderer": renderer,
        "condition": "asserted",
        "state": {
            "group_id": group,
            "mechanism": "asserted",
            "asserted": 1,
            "world": 0,
            "name_map": 0,
        },
        "gold": 1,
        "messages": [{"role": "user", "content": "Fixture " + renderer}],
    }


@pytest.fixture
def setup(tmp_path, monkeypatch):
    repo = tmp_path / "repository"
    repo.mkdir()
    monkeypatch.setattr(capture, "ROOT", repo)
    for relative in (*capture.POLICY_FILES, "docs/protocol.md"):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("frozen fixture " + relative, encoding="utf-8")
    bank = repo / "data/bank.json"
    write(bank, {"fixture": "bank"})
    old_source = tmp_path / "historical_source.py"
    old_source.write_text("historical fixture", encoding="utf-8")
    historical = {str(old_source): file_sha256(old_source)}
    environment = {"python": "fixture", "platform": "fixture", "packages": {"numpy": "fixture"}}
    monkeypatch.setattr(capture, "environment_info", lambda: copy.deepcopy(environment))
    monkeypatch.setattr(capture, "tokenizer_binding", lambda _: {"fixture": "tokenizer"})

    def prepared(_tokenizer, record, *, max_tokens):
        assert max_tokens == 2048
        return {
            **record,
            "prompt_token_ids": [1, 2, 3],
            "prompt_token_ids_sha256": canonical_hash([1, 2, 3]),
            "token_positions": {"account_last": 0, "query_location_last": 1, "prompt_last": 2},
        }

    monkeypatch.setattr(capture, "prepare_row", prepared)

    def fitted(directory, **kwargs):
        key = Path(directory).name.removesuffix("_fit")
        return {
            "model_key": key,
            "site": capture.MODEL_SITES[key],
            "hidden_size": 3,
            "training_group_ids": ["fit_00"],
        }, {}

    monkeypatch.setattr(capture, "validate_bundle", fitted)
    prep = tmp_path / "prepared"
    old = tmp_path / "historical"
    for key in ("llama", "qwen"):
        settings = {
            "model_id": capture.MODELS[key]["model_id"],
            "revision": capture.MODELS[key]["revision"],
            "dtype": "bfloat16",
            "quantization": "4bit",
            "device": "cuda",
            "capture_layers": [8, 16, 24, 30] if key == "llama" else [7, 14, 21, 26],
            "max_input_tokens": 2048,
            "max_memory": None,
            "allow_cpu_offload": False,
            "local_files_only": True,
        }
        previous = {
            "model_key": key,
            "model_settings": settings,
            "model_type": key,
            "decoder_blocks": 32,
            "hidden_size": 3,
            "vocab_size": 20,
            "max_position_embeddings": 32768,
            "forward_contract": {"fixture": True},
            "tokenizer": {"fixture": "tokenizer"},
            "sites": capture.panel_sites(key),
            "position_order": ["account_last", "query_location_last", "prompt_last"],
            "original_site": "fixture",
            "site": capture.MODEL_SITES[key],
            "test_fixture": True,
            "engineering_row": row("A", group="engineering"),
            "source_sha256": historical,
        }
        write(old / key / "protocol.json", previous)
        for name in ("settings.json", "coefficients.npz", "fit_manifest.json"):
            path = old / (key + "_fit") / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((key + name).encode())
        capture.prepare(
            bank,
            key,
            old / key / "protocol.json",
            old / (key + "_fit"),
            prep / key,
            protocol_path="docs/protocol.md",
            tokenizer=object(),
            bank_loader=lambda p: {},
            row_builder=lambda b: [row(v) for v in "ABC"],
            test_fixture=True,
        )
    review = repo / "docs/review.json"
    write(
        review,
        {
            "schema": "transport-semantic-review-v1",
            "status": "pass",
            "human_review_complete": False,
            "bank_sha256": file_sha256(bank),
            "input_sha256": {"data/bank.json": file_sha256(bank)},
        },
    )
    protocol = read_json(prep / "llama/protocol.json")
    auth_path = tmp_path / "authorization.json"
    auth = {
        "schema": "transport-execution-authorization-v1",
        "bank_sha256": file_sha256(bank),
        "source_sha256": protocol["source_sha256"],
        "models": {
            key: {"prepared_protocol_sha256": file_sha256(prep / key / "protocol.json")}
            for key in ("llama", "qwen")
        },
        "review_receipt_sha256": {"docs/review.json": file_sha256(review)},
        "human_review_complete": False,
        "research_status": capture.STATUS,
        "primary": capture.PRIMARY,
        "model_call_policy": capture.CALL_POLICY,
        "fixed_inventory_per_model": capture.EXPECTED_ROWS,
    }
    write(auth_path, auth)
    return SimpleNamespace(
        repo=repo,
        bank=bank,
        old_source=old_source,
        old=old,
        prepared=prep,
        protocol=protocol,
        authorization=auth,
        auth_path=auth_path,
        review=review,
        output=tmp_path / "captured",
        environment=environment,
    )


def test_preparation_contains_three_formats_and_no_weight_calls(setup):
    preflight = setup.protocol["preflight"]
    assert preflight["rows"] == 3 and preflight["contexts"] == 1
    assert preflight["model_weights_loaded"] is False
    assert preflight["cohort_forwards"] == preflight["fitting_calls"] == 0
    assert {r["renderer"] for r in setup.protocol["planned_rows"]} == {"A", "B", "C"}


def test_authorization_accepts_both_prepared_models(setup):
    protocol, auth = capture.verify_authorization(
        setup.prepared / "llama", setup.auth_path, allow_test_fixture=True
    )
    assert protocol == setup.protocol and auth == setup.authorization


def test_real_capture_rejects_fixture_protocol(setup):
    with pytest.raises(ValueError, match="fixture"):
        capture.verify_authorization(setup.prepared / "llama", setup.auth_path)


def test_prepared_protocol_byte_mutation_is_rejected(setup):
    path = setup.prepared / "llama/protocol.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Prepared protocol changed"):
        capture.verify_authorization(
            setup.prepared / "llama", setup.auth_path, allow_test_fixture=True
        )


def test_runtime_change_blocks_backend_and_leaves_no_capture_attempt(setup, monkeypatch):
    monkeypatch.setattr(capture, "environment_info", lambda: {"python": "changed"})
    calls = []
    with pytest.raises(ValueError, match="runtime environment changed"):
        capture.capture(
            setup.prepared / "llama",
            setup.output,
            authorization_path=setup.auth_path,
            backend_factory=lambda s: calls.append(s),
            allow_test_fixture=True,
        )
    assert calls == [] and not setup.output.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("revision", "mutable-main"),
        ("dtype", "float16"),
        ("quantization", "none"),
        ("device", "auto"),
        ("allow_cpu_offload", True),
        ("max_input_tokens", 4096),
    ],
)
def test_preparation_rejects_changed_historical_numerical_policy(setup, field, value):
    path = setup.old / "llama/protocol.json"
    previous = read_json(path)
    previous["model_settings"][field] = value
    write(path, previous)
    output = setup.prepared.parent / ("rejected_" + field)
    with pytest.raises(ValueError, match="fixed NF4 policy"):
        capture.prepare(
            setup.bank,
            "llama",
            path,
            setup.old / "llama_fit",
            output,
            protocol_path="docs/protocol.md",
            tokenizer=object(),
            bank_loader=lambda p: {},
            row_builder=lambda b: [row(v) for v in "ABC"],
            test_fixture=True,
        )
    assert not output.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", "wrong"),
        ("bank_sha256", "wrong"),
        ("human_review_complete", True),
        ("research_status", "confirmatory"),
        ("primary", "other"),
        ("model_call_policy", "retry"),
        ("fixed_inventory_per_model", 3),
        ("models", {}),
        ("source_sha256", {}),
        ("review_receipt_sha256", {}),
    ],
)
def test_authorization_policy_mutation_stops_before_backend(setup, field, value):
    setup.authorization[field] = value
    write(setup.auth_path, setup.authorization)
    calls = []
    with pytest.raises(ValueError):
        capture.capture(
            setup.prepared / "llama",
            setup.output,
            authorization_path=setup.auth_path,
            backend_factory=lambda s: calls.append(s),
            allow_test_fixture=True,
        )
    assert calls == [] and not setup.output.exists()


@pytest.mark.parametrize(
    "target",
    ["source", "historical_source", "bank", "other_protocol", "llama_fit", "qwen_fit", "review"],
)
def test_every_bound_input_mutation_blocks_capture(setup, target):
    targets = {
        "source": setup.repo / capture.POLICY_FILES[0],
        "historical_source": setup.old_source,
        "bank": setup.bank,
        "other_protocol": setup.prepared / "qwen/protocol.json",
        "llama_fit": setup.old / "llama_fit/coefficients.npz",
        "qwen_fit": setup.old / "qwen_fit/coefficients.npz",
        "review": setup.review,
    }
    path = targets[target]
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError):
        capture.verify_authorization(
            setup.prepared / "llama", setup.auth_path, allow_test_fixture=True
        )


def test_failed_review_with_correct_hash_is_rejected(setup):
    review = read_json(setup.review)
    review["status"] = "fail"
    write(setup.review, review)
    setup.authorization["review_receipt_sha256"]["docs/review.json"] = file_sha256(setup.review)
    write(setup.auth_path, setup.authorization)
    with pytest.raises(ValueError, match="Semantic review"):
        capture.verify_authorization(
            setup.prepared / "llama", setup.auth_path, allow_test_fixture=True
        )


def test_semantic_receipt_requires_unchanged_nested_annotation_bytes(setup):
    annotation = setup.repo / "data/blind_answers.json"
    write(annotation, {"answers": [1, 0, 1]})
    review = read_json(setup.review)
    review["input_sha256"]["data/blind_answers.json"] = file_sha256(annotation)
    write(setup.review, review)
    setup.authorization["review_receipt_sha256"]["docs/review.json"] = file_sha256(setup.review)
    write(setup.auth_path, setup.authorization)
    capture.verify_authorization(setup.prepared / "llama", setup.auth_path, allow_test_fixture=True)
    write(annotation, {"answers": [0, 0, 1]})
    with pytest.raises(ValueError, match="Changed source: data/blind_answers"):
        capture.verify_authorization(
            setup.prepared / "llama", setup.auth_path, allow_test_fixture=True
        )


@pytest.mark.parametrize(
    "mutation", ["missing_format", "duplicate", "gold", "fitting", "partition", "full_inventory"]
)
def test_roster_rejects_invalid_or_incomplete_states(mutation):
    records = [row(v) for v in "ABC"]
    if mutation == "missing_format":
        records.pop()
    elif mutation == "duplicate":
        records.append(records[0])
    elif mutation == "gold":
        records[0]["gold"] = 0
    elif mutation == "fitting":
        pass
    elif mutation == "partition":
        records[0]["partition"] = "fit"
    with pytest.raises(ValueError):
        capture.validate_rows(
            records,
            test_fixture=mutation != "full_inventory",
            fitting_groups=["new_00"] if mutation == "fitting" else (),
        )


def test_full_fixed_48_context_inventory_accepts_every_formal_state():
    records = []
    for index in range(48):
        group = f"fresh_{index:02}"
        states = []
        for i, m, b1, b2, world, names in itertools.product((0, 1), repeat=6):
            state = {
                "group_id": group,
                "mechanism": "correction",
                "initial": i,
                "update": m,
                "first_receipt": b1,
                "receipt": b2,
                "world": world,
                "name_map": names,
            }
            condition = "correction_hard" if i != m else "correction_easy"
            gold = 1 - m if b2 else m if b1 else i
            states.append((condition, state, gold))
        for i, m, b2, world, names in itertools.product((0, 1), repeat=5):
            states.append(
                (
                    "one_step",
                    {
                        "group_id": group,
                        "mechanism": "message",
                        "initial": i,
                        "update": m,
                        "first_receipt": None,
                        "receipt": b2,
                        "world": world,
                        "name_map": names,
                    },
                    m if b2 else i,
                )
            )
        for asserted, world, names in itertools.product((0, 1), repeat=3):
            states.append(
                (
                    "asserted",
                    {
                        "group_id": group,
                        "mechanism": "asserted",
                        "asserted": asserted,
                        "world": world,
                        "name_map": names,
                    },
                    asserted,
                )
            )
        assert len(states) == 104
        for state_index, (condition, state, gold) in enumerate(states):
            for renderer in "ABC":
                records.append(
                    {
                        "row_id": f"{group}_{state_index}_{renderer}",
                        "group_id": group,
                        "condition": condition,
                        "state": state,
                        "gold": gold,
                        "renderer": renderer,
                        "split": "test",
                        "partition": "test",
                    }
                )
    assert len(records) == capture.EXPECTED_ROWS
    capture.validate_rows(records)


def test_repo_binding_rejects_absolute_or_escaping_names(setup):
    for name in (str(setup.bank), "../outside"):
        with pytest.raises(ValueError, match="Unsafe"):
            capture.check_repo({name: "x"})


def test_backend_failure_is_durably_preserved_and_never_retried(setup):
    calls = []

    def fail(settings):
        calls.append(settings)
        raise RuntimeError("simulated load OOM")

    for _ in range(2):
        with pytest.raises((RuntimeError, ValueError)):
            capture.capture(
                setup.prepared / "llama",
                setup.output,
                authorization_path=setup.auth_path,
                backend_factory=fail,
                allow_test_fixture=True,
            )
    assert len(calls) == 1
    manifest = read_json(setup.output / "manifest.json")
    assert manifest["status"] == "failed_preserved" and manifest["completed_rows"] == 0
    assert manifest["error_type"] == "RuntimeError"


def fake_measure(_backend, protocol, digest, planned, directory, *, engineering=False):
    directory.mkdir(parents=True, exist_ok=False)
    atomic_json(
        directory / "started.json", {"row_id": planned["row_id"], "protocol_sha256": digest}
    )
    features = np.arange(36, dtype=np.float32).reshape(12, 3)
    candidates = np.array([2, -1], dtype=np.float32)
    summary = {
        "vocab_size": 20,
        "yes_logit": 2.0,
        "no_logit": -1.0,
        "yes_minus_no": 3.0,
        "argmax_token_id": 5,
    }
    atomic_npz(directory / "raw_forward.npz", features=features)
    atomic_npz(
        directory / "arrays.npz",
        features=features,
        output_candidate_logits=candidates,
        output_candidate_token_ids=np.array([5, 6]),
        output_summary_sha256=np.asarray(canonical_hash(summary)),
        site_token_indices=np.array([0, 1, 2] * 4),
    )
    result = {
        **planned,
        "status": "complete",
        "protocol_sha256": digest,
        "arrays_sha256": file_sha256(directory / "arrays.npz"),
        "raw_forward_sha256": file_sha256(directory / "raw_forward.npz"),
        "output_logits": summary,
        "output_candidate_order": ["YES", "NO"],
        "capture": {"hook_alignment_checked": engineering},
    }
    atomic_json(directory / "complete.json", result)
    return result


@pytest.fixture
def working_capture(setup, monkeypatch):
    for key in ("llama", "qwen"):
        path = setup.prepared / key / "protocol.json"
        protocol = read_json(path)
        protocol["tokenizer"]["answer_token_ids"] = {"YES": 5, "NO": 6}
        write(path, protocol)
        preparation = read_json(path.parent / "preparation.json")
        preparation["protocol_sha256"] = file_sha256(path)
        write(path.parent / "preparation.json", preparation)
        setup.authorization["models"][key]["prepared_protocol_sha256"] = file_sha256(path)
    write(setup.auth_path, setup.authorization)
    monkeypatch.setattr(capture, "_validate_backend", lambda *args: None)
    monkeypatch.setattr(capture, "runtime_snapshot", lambda b: {"fixture": True})
    monkeypatch.setattr(capture, "_measure_row", fake_measure)
    closed = []
    backend = SimpleNamespace(close=lambda: closed.append(True))
    return SimpleNamespace(**vars(setup), backend=backend, closed=closed)


def test_successful_capture_retains_exact_selected_site_and_c_only_renderer(working_capture):
    fixture = working_capture
    result = capture.capture(
        fixture.prepared / "llama",
        fixture.output,
        authorization_path=fixture.auth_path,
        backend_factory=lambda s: fixture.backend,
        allow_test_fixture=True,
    )
    assert result["status"] == "complete" and result["completed_rows"] == 3
    with np.load(fixture.output / "features.npz", allow_pickle=False) as arrays:
        assert arrays["features"].dtype == np.float32
        assert arrays["features"].shape == (3, 3)
        np.testing.assert_array_equal(arrays["features"], [[12, 13, 14]] * 3)
        assert arrays["strict_first_token_correct"].tolist() == [True] * 3
        assert arrays["output_margins"].tolist() == [3.0] * 3
    rows = read_json(fixture.output / "rows.json")["rows"]
    assert [r["renderer"] for r in rows] == list("ABC")
    assert len(list((fixture.output / "journal").iterdir())) == 3
    assert (fixture.output / "engineering/complete.json").is_file()
    assert fixture.closed == [True]


def test_engineering_failure_makes_no_cohort_calls_and_closes_backend(working_capture, monkeypatch):
    fixture = working_capture
    calls = []

    def fail(backend, protocol, digest, planned, directory, *, engineering=False):
        calls.append(engineering)
        directory.mkdir(parents=True)
        (directory / "started.json").write_text("{}", encoding="utf-8")
        raise RuntimeError("engineering OOM")

    monkeypatch.setattr(capture, "_measure_row", fail)
    with pytest.raises(RuntimeError, match="engineering OOM"):
        capture.capture(
            fixture.prepared / "llama",
            fixture.output,
            authorization_path=fixture.auth_path,
            backend_factory=lambda s: fixture.backend,
            allow_test_fixture=True,
        )
    assert calls == [True] and fixture.closed == [True]
    assert not (fixture.output / "journal").exists()
    assert read_json(fixture.output / "manifest.json")["completed_rows"] == 0


def test_midrun_authorization_change_preserves_rows_and_blocks_aggregate_claim(
    working_capture, monkeypatch
):
    fixture = working_capture

    def mutate(*args, **kwargs):
        record = fake_measure(*args, **kwargs)
        if not kwargs.get("engineering"):
            fixture.auth_path.write_bytes(fixture.auth_path.read_bytes() + b" ")
        return record

    monkeypatch.setattr(capture, "_measure_row", mutate)
    with pytest.raises(ValueError, match="Authorization changed"):
        capture.capture(
            fixture.prepared / "llama",
            fixture.output,
            authorization_path=fixture.auth_path,
            backend_factory=lambda s: fixture.backend,
            allow_test_fixture=True,
        )
    assert read_json(fixture.output / "manifest.json")["status"] == "failed_preserved"
    assert len(list((fixture.output / "journal").iterdir())) == 3
    assert not (fixture.output / "features.npz").exists()


def test_cli_has_no_resume_or_fixture_escape_hatch(monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import run_transport_capture

    with pytest.raises(SystemExit):
        run_transport_capture.main(
            ["capture", "--prepared", "x", "--output", "y", "--authorization", "z", "--resume"]
        )
