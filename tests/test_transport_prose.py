"""Finite neural comparator policy, parsing, selection and exclusive journals."""

import copy
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from latent_probes import transport_capture
from latent_probes import transport_prose as prose
from latent_probes.backends import GenerationResult
from latent_probes.storage import file_sha256, read_json

REAL_ROOT = Path(__file__).resolve().parents[1]
OLD_BANK = REAL_ROOT / "data/belief_main/format_adaptation_v1/compiled_v1/bank.json"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    "candidate,text,reason,bits",
    [
        ("R0", "0101", "eos", [0, 1, 0, 1]),
        ("R0", " \n0101\t", "eos", [0, 1, 0, 1]),
        ("R0", "0101", "length", None),
        ("R0", "0 1 0 1", "eos", None),
        ("R0", "FACTORS:0101", "eos", None),
        ("R0", "```0101```", "eos", None),
        ("R0", "01010", "eos", None),
        ("R0", "０１０１", "eos", None),
        ("R1", "A short explanation.\nFACTORS:0101", "eos", [0, 1, 0, 1]),
        ("R1", "Reasoning\n  FACTORS:0101  \n", "eos", [0, 1, 0, 1]),
        ("R1", "FACTORS: 0101", "eos", None),
        ("R1", "FACTORS:0101\nextra", "eos", None),
        ("R1", "FACTORS:0101", "length", None),
        ("R1", "0101", "eos", None),
        ("R1", "", "eos", None),
    ],
)
def test_strict_parsers_and_capped_invalids(candidate, text, reason, bits):
    parsed = prose.parse_output(text, candidate, finish_reason=reason)
    assert parsed["valid"] is (bits is not None)
    assert parsed["factor_predictions"] == bits
    if bits is None:
        assert parsed["verdict"] is None and parsed["invalid_reason"]
    else:
        assert parsed["verdict"] == 0  # R2=1: inverse of M=1.


def test_message_builder_accepts_only_quoted_prose_and_declared_policy():
    messages = [
        {"role": "system", "content": "Original instruction"},
        {"role": "user", "content": "Original account and question"},
    ]
    payload = prose.monitor_messages(messages, "R0")
    assert json.loads(payload[1]["content"].split("\n", 1)[1]) == messages
    assert set(payload[0]) == set(payload[1]) == {"role", "content"}
    for forbidden in ("state", "gold", "spans", "row_id"):
        altered = copy.deepcopy(messages)
        altered[1][forbidden] = "unavailable metadata"
        with pytest.raises(ValueError, match="role/content"):
            prose.monitor_messages(altered, "R0")
    with pytest.raises(ValueError):
        prose.monitor_messages(messages, "new_rescue_candidate")


def test_policy_is_finite_uses_old_formats_and_frozen_budgets():
    policy = prose.policy()
    assert policy["candidate_order"] == ["R0", "R1"]
    assert policy["qualification_renderers"] == ["A", "B"]
    assert policy["candidates"]["R0"]["max_new_tokens"] == 8
    assert policy["candidates"]["R1"]["max_new_tokens"] == 128
    assert policy["retries"] == 0 and policy["seed"] == 20261129
    assert "archive renderer" not in prose.DEFINITIONS


def test_old_qualification_roster_covers_all_paths_and_prescribed_nuisance_values():
    rows = prose.qualification_rows(read_json(OLD_BANK))
    assert len(rows) == 256 and len({r["row_id"] for r in rows}) == 256
    assert Counter(r["renderer"] for r in rows) == {"A": 128, "B": 128}
    for group in range(8):
        selected = [r for r in rows if r["group_id"] == f"adapt_test_{group:02d}"]
        assert len(selected) == 32
        assert {r["state"]["world"] for r in selected} == {(group // 2) % 2}
        assert {r["state"]["name_map"] for r in selected} == {group % 2}
        assert (
            len({tuple(r["state"][field] for field in prose.FACTOR_FIELDS) for r in selected}) == 16
        )


def perfect_records():
    records = prose.qualification_rows(read_json(OLD_BANK))
    return [
        {
            **r,
            "valid": True,
            "factor_predictions": [r["state"][f] for f in prose.FACTOR_FIELDS],
            "verdict": r["gold"],
        }
        for r in records
    ]


def test_qualification_metrics_use_complete_linked_panels_and_full_invalid_denominator():
    rows = perfect_records()
    metrics = prose.qualification_metrics(rows)
    assert metrics["passed_gate"] is True
    for value in metrics["formats"].values():
        assert value["factor_accuracy"] == [1] * 4
        assert value["complete_quartets"] == value["quartets"] == 32
    for r in rows[:6]:
        r.update(valid=False, factor_predictions=None, verdict=None)
    metrics = prose.qualification_metrics(rows)
    assert metrics["invalid"] == 6 and metrics["invalid_rate"] == 6 / 256
    assert metrics["passed_gate"] is False
    assert sum(sum(v["factor_correct"]) for v in metrics["formats"].values()) == 250 * 4


def test_missing_or_duplicated_receipt_path_is_rejected():
    rows = perfect_records()
    with pytest.raises(ValueError, match="256"):
        prose.qualification_metrics(rows[:-1])
    first = rows[0]
    replacement = next(
        r
        for r in rows
        if r["group_id"] == first["group_id"]
        and r["renderer"] == first["renderer"]
        and r["state"]["initial"] == first["state"]["initial"]
        and r["state"]["update"] == first["state"]["update"]
        and r["state"]["receipt"] != first["state"]["receipt"]
    )
    rows[0] = replacement
    with pytest.raises(ValueError, match="linked"):
        prose.qualification_metrics(rows)


def test_selection_is_deterministic_and_retains_unqualified_best():
    perfect = prose.qualification_metrics(perfect_records())
    assert prose.select_candidate({"R0": perfect, "R1": perfect}) == "R0"
    failed = copy.deepcopy(perfect)
    failed["passed_gate"] = False
    assert prose.select_candidate({"R0": failed, "R1": perfect}) == "R1"
    failed["formats"]["A"]["quartet_rate"] = 0.5
    worse = copy.deepcopy(failed)
    worse["formats"]["B"]["quartet_rate"] = 0.25
    assert prose.select_candidate({"R0": worse, "R1": failed}) == "R1"


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    repo = tmp_path / "repository"
    repo.mkdir()
    monkeypatch.setattr(transport_capture, "ROOT", repo)
    monkeypatch.setattr(prose, "ROOT", repo)
    for relative in (*prose.POLICY_FILES, "docs/protocol.md"):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("frozen fixture " + relative, encoding="utf-8")
    bank = repo / "bank.json"
    write(bank, read_json(OLD_BANK))
    source = tmp_path / "historical.py"
    source.write_text("historical fixture", encoding="utf-8")
    previous = {
        "model_key": "qwen",
        "model_settings": {
            "model_id": prose.MODELS["qwen"]["model_id"],
            "revision": prose.MODELS["qwen"]["revision"],
            "dtype": "bfloat16",
            "quantization": "4bit",
            "device": "cuda",
            "capture_layers": [7, 14, 21, 26],
            "max_input_tokens": 2048,
            "max_memory": None,
            "allow_cpu_offload": False,
            "local_files_only": True,
        },
        "model_type": "qwen2",
        "decoder_blocks": 28,
        "hidden_size": 3584,
        "vocab_size": 152064,
        "max_position_embeddings": 32768,
        "forward_contract": {},
        "tokenizer": {"fixture": True},
        "sites": [],
        "position_order": [],
        "original_site": "fixture",
        "source_sha256": {str(source): file_sha256(source)},
        "test_fixture": True,
    }
    old_protocol = tmp_path / "old_protocol.json"
    write(old_protocol, previous)
    environment = {"python": "fixture", "platform": "fixture", "packages": {}}
    monkeypatch.setattr(prose, "environment_info", lambda: copy.deepcopy(environment))
    monkeypatch.setattr(prose, "tokenizer_binding", lambda t: {"fixture": True})
    monkeypatch.setattr(prose, "token_ids", lambda t, m: [1, 2, 3])
    monkeypatch.setattr(prose, "_validate_backend", lambda b, p: None)
    monkeypatch.setattr(prose, "runtime_snapshot", lambda b: {"fixture": True})
    plan = tmp_path / "qualification_prepared"
    protocol = prose.prepare_qualification(
        bank,
        old_protocol,
        plan,
        protocol_path="docs/protocol.md",
        tokenizer=object(),
        bank_loader=read_json,
        test_fixture=True,
    )
    return SimpleNamespace(
        repo=repo,
        bank=bank,
        source=source,
        previous=previous,
        old_protocol=old_protocol,
        plan=plan,
        protocol=protocol,
        output=tmp_path / "qualification_results",
    )


class FakeBackend:
    def __init__(self, *, failure=False, capped=False):
        self.tokenizer = object()
        self.calls = []
        self.closed = False
        self.failure = failure
        self.capped = capped

    def generate(self, messages, settings, seed, *, capture):
        self.calls.append((messages, settings, seed, capture))
        if self.failure:
            raise RuntimeError("synthetic generation failure")
        text = "0000" if settings.max_new_tokens == 8 else "Reasoning.\nFACTORS:0000"
        return GenerationResult(
            text=text,
            prompt_token_ids=[1, 2, 3],
            generated_token_ids=[1, 2],
            finish_reason="length" if self.capped else "eos",
        )

    def close(self):
        self.closed = True


def test_preparation_qualifies_only_old_formats_without_model_calls(prepared):
    assert prepared.protocol["preflight"]["rows"] == 512
    assert prepared.protocol["preflight"]["model_weights_loaded"] is False
    assert {r["renderer"] for r in prepared.protocol["planned_rows"]} == {"A", "B"}
    assert Counter(r["candidate"] for r in prepared.protocol["planned_rows"]) == {
        "R0": 256,
        "R1": 256,
    }


def test_actual_journal_pipeline_retains_both_failed_candidate_scores(prepared):
    backend = FakeBackend()
    manifest = prose.qualify(
        prepared.plan, prepared.output, backend_factory=lambda s: backend, allow_test_fixture=True
    )
    assert manifest["status"] == "complete" and manifest["completed_rows"] == 512
    assert len(backend.calls) == 512 and backend.closed
    assert all(
        seed == 20261129 and capture is False and settings.do_sample is False
        for _, settings, seed, capture in backend.calls
    )
    result = read_json(prepared.output / "result.json")
    assert result["qualified"] is False and result["selected_candidate"] == "R0"
    assert set(result["metrics"]) == {"R0", "R1"}
    records = read_json(prepared.output / "rows.json")["rows"]
    assert records[0]["parsed"] == {"valid": True, "factors": [0] * 4, "verdict": 0, "reason": None}
    assert records[0]["record"]["prompt_token_ids"] == [1, 2, 3]
    assert len(list((prepared.output / "journal").iterdir())) == 512
    with pytest.raises(ValueError, match="attempt exists"):
        prose.qualify(
            prepared.plan,
            prepared.output,
            backend_factory=lambda s: backend,
            allow_test_fixture=True,
        )
    assert len(backend.calls) == 512


def test_capped_outputs_all_retained_as_invalid_with_no_repair_or_retries(prepared):
    backend = FakeBackend(capped=True)
    prose.qualify(
        prepared.plan, prepared.output, backend_factory=lambda s: backend, allow_test_fixture=True
    )
    result = read_json(prepared.output / "result.json")
    assert all(value["invalid"] == 256 for value in result["metrics"].values())
    assert len(backend.calls) == 512


def test_failed_generation_preserves_started_failure_and_no_repeat(prepared):
    backend = FakeBackend(failure=True)
    with pytest.raises(RuntimeError):
        prose.qualify(
            prepared.plan,
            prepared.output,
            backend_factory=lambda s: backend,
            allow_test_fixture=True,
        )
    assert backend.closed and len(backend.calls) == 1
    assert read_json(prepared.output / "manifest.json")["status"] == "failed_preserved"
    journal = next((prepared.output / "journal").iterdir())
    assert (journal / "started.json").is_file() and (journal / "failure.json").is_file()
    assert not (journal / "raw_generation.json").exists()


@pytest.mark.parametrize("mutation", ["protocol", "source", "input", "policy"])
def test_changed_inputs_or_policy_block_before_model(prepared, mutation):
    if mutation == "protocol":
        path = prepared.plan / "protocol.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif mutation == "source":
        path = prepared.repo / prose.POLICY_FILES[0]
        path.write_bytes(b"changed")
    elif mutation == "input":
        prepared.bank.write_bytes(b"changed")
    else:
        protocol = read_json(prepared.plan / "protocol.json")
        protocol["policy"]["retries"] = 1
        write(prepared.plan / "protocol.json", protocol)
    calls = []
    with pytest.raises(ValueError):
        prose.qualify(
            prepared.plan,
            prepared.output,
            backend_factory=lambda s: calls.append(s),
            allow_test_fixture=True,
        )
    assert calls == [] and not prepared.output.exists()


def test_qualification_cannot_run_fresh_plan_or_real_backend_fixture(prepared):
    with pytest.raises(ValueError, match="rejects fixture"):
        prose.qualify(prepared.plan, prepared.output)
    protocol = read_json(prepared.plan / "protocol.json")
    protocol["phase"] = "fresh_BC_hard"
    write(prepared.plan / "protocol.json", protocol)
    with pytest.raises(ValueError, match="cannot use fresh"):
        prose.qualify(prepared.plan, prepared.output, allow_test_fixture=True)


@pytest.fixture
def fresh_plan(prepared, monkeypatch):
    backend = FakeBackend()
    prose.qualify(
        prepared.plan,
        prepared.output,
        backend_factory=lambda s: backend,
        allow_test_fixture=True,
    )
    template = next(
        row
        for row in prose.qualification_rows(read_json(OLD_BANK))
        if row["condition"] == "correction_hard" and row["renderer"] == "B"
    )
    rows = []
    for renderer in ("B", "C"):
        record = copy.deepcopy(template)
        record.update(
            renderer=renderer,
            group_id="fresh_00",
            row_id="fresh_00_hard_" + renderer,
        )
        record["state"]["group_id"] = "fresh_00"
        rows.append(record)
    bank = prepared.repo / "fresh_bank.json"
    write(bank, {"fixture": "fresh"})
    output = prepared.plan.parent / "fresh_prepared"
    protocol = prose.prepare_fresh(
        bank,
        prepared.output / "result.json",
        prepared.old_protocol,
        output,
        protocol_path="docs/protocol.md",
        tokenizer=object(),
        bank_loader=read_json,
        row_builder=lambda bank: rows,
        test_fixture=True,
    )
    auth_path = prepared.plan.parent / "main_authorization.json"
    auth = {
        "bank_sha256": file_sha256(bank),
        "source_sha256": protocol["source_sha256"],
        "prose": {
            "prepared_protocol_sha256": file_sha256(output / "protocol.json"),
            "qualification_result_sha256": protocol["qualification_result_sha256"],
        },
    }
    write(auth_path, auth)
    monkeypatch.setattr(prose, "verify_authorization", lambda *a, **k: ({}, read_json(auth_path)))
    return SimpleNamespace(
        **vars(prepared),
        fresh_prepared=output,
        fresh_protocol=protocol,
        fresh_output=output.parent / "fresh_results",
        fresh_bank=bank,
        auth_path=auth_path,
        auth=auth,
    )


def test_fresh_preparation_freezes_selected_unqualified_policy_and_has_no_calls(fresh_plan):
    fixture = fresh_plan
    assert fixture.fresh_protocol["selected_candidate"] == "R0"
    assert fixture.fresh_protocol["qualified"] is False
    assert fixture.fresh_protocol["preflight"]["model_calls"] == 0
    assert {r["renderer"] for r in fixture.fresh_protocol["planned_rows"]} == {"B", "C"}
    assert {r["candidate"] for r in fixture.fresh_protocol["planned_rows"]} == {"R0"}
    assert (
        prose.verify_preparation(fixture.fresh_prepared, allow_test_fixture=True)
        == fixture.fresh_protocol
    )


def test_authorized_fresh_executor_keeps_invalids_and_reports_all_rows(fresh_plan):
    fixture = fresh_plan
    backend = FakeBackend(capped=True)
    result = prose.execute_fresh(
        fixture.fresh_prepared,
        fixture.fresh_output,
        authorization_path=fixture.auth_path,
        latent_prepared_dir=fixture.plan.parent / "latent/llama",
        backend_factory=lambda s: backend,
        allow_test_fixture=True,
    )
    assert result["status"] == "complete" and result["completed_rows"] == 2
    rows = read_json(fixture.fresh_output / "rows.json")["rows"]
    assert len(rows) == 2 and all(not row["parsed"]["valid"] for row in rows)
    assert all(row["parsed"]["verdict"] is None for row in rows)
    assert [r["renderer"] for r in rows] == ["B", "C"]


@pytest.mark.parametrize("field", ["prepared_protocol_sha256", "qualification_result_sha256"])
def test_fresh_authorization_requires_both_extra_hashes_before_backend(fresh_plan, field):
    fixture = fresh_plan
    fixture.auth["prose"][field] = "changed"
    write(fixture.auth_path, fixture.auth)
    calls = []
    with pytest.raises(ValueError, match="not authorized"):
        prose.execute_fresh(
            fixture.fresh_prepared,
            fixture.fresh_output,
            authorization_path=fixture.auth_path,
            latent_prepared_dir=fixture.plan.parent / "latent/llama",
            backend_factory=lambda s: calls.append(s),
            allow_test_fixture=True,
        )
    assert calls == [] and not fixture.fresh_output.exists()


def test_qualification_result_mutation_blocks_main_before_backend(fresh_plan):
    fixture = fresh_plan
    path = fixture.output / "result.json"
    path.write_bytes(path.read_bytes() + b" ")
    calls = []
    with pytest.raises(ValueError, match="Changed input"):
        prose.execute_fresh(
            fixture.fresh_prepared,
            fixture.fresh_output,
            authorization_path=fixture.auth_path,
            latent_prepared_dir=fixture.plan.parent / "latent/llama",
            backend_factory=lambda s: calls.append(s),
            allow_test_fixture=True,
        )
    assert calls == []
