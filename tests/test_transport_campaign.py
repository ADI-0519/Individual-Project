"""Coordinator authorization and failure boundaries, with no model execution."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from latent_probes import transport_capture
from latent_probes.storage import atomic_json, file_sha256, read_json

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "transport_campaign_contract", ROOT / "scripts/run_transport_campaign.py"
)
campaign = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(campaign)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    repo = tmp_path / "repository"
    repo.mkdir()
    monkeypatch.setattr(campaign, "ROOT", repo)
    monkeypatch.setattr(transport_capture, "ROOT", repo)
    monkeypatch.setattr(campaign, "CAPTURE_SOURCES", ("policy/capture.py",))
    monkeypatch.setattr(campaign, "PROSE_SOURCES", ("policy/prose.py",))
    monkeypatch.setattr(campaign, "CORE_FILES", ("policy/analysis.py", "docs/protocol.md"))
    for relative in (*campaign.CAPTURE_SOURCES, *campaign.PROSE_SOURCES, *campaign.CORE_FILES):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Synthetic source " + relative, encoding="utf-8")
    bank = repo / "data/belief_main/transport_v1/compiled_v1/bank.json"
    atomic_json(bank, {"test_fixture": True, "context": "input-only bank"})
    author = bank.parents[1] / "author.json"
    atomic_json(author, {"test_fixture": True, "draft": "synthetic"})
    monkeypatch.setattr(campaign, "BANK", bank)
    monkeypatch.setattr(campaign, "PROTOCOL", repo / "docs/protocol.md")
    for relative in (
        "data/belief_main/transport_v1/semantic_review_receipt_v2.json",
        "docs/validation/2026-11-29-transport-input-review-v1.json",
    ):
        atomic_json(repo / relative, {"fixture_only": True})

    def native(path):
        assert not Path(path).is_relative_to(repo)
        return Path(path)

    monkeypatch.setattr(campaign, "native", native)
    calls = []

    def plan(path, key, source_paths):
        result = {
            "model_key": key,
            "bank_sha256": file_sha256(bank),
            "source_sha256": {name: file_sha256(repo / name) for name in source_paths},
            "frozen_fit": str(tmp_path / "frozen" / (key + "_fit")),
        }
        path.mkdir(parents=True)
        atomic_json(path / "protocol.json", result)
        atomic_json(path / "seal.json", {"protocol_sha256": file_sha256(path / "protocol.json")})
        return result

    def prepare(bank_path, model, old_protocol, frozen_fit, output, **kwargs):
        assert bank_path == bank
        assert old_protocol == tmp_path / "frozen" / model / "protocol.json"
        assert frozen_fit == tmp_path / "frozen" / (model + "_fit")
        assert kwargs["protocol_path"] == campaign.PROTOCOL
        calls.append((model, kwargs["source_paths"]))
        return plan(output, model, kwargs["source_paths"])

    def prepare_fresh(bank_path, qualification, old_protocol, output, **kwargs):
        assert bank_path == bank
        assert old_protocol == tmp_path / "frozen/qwen/protocol.json"
        calls.append(("prose", kwargs["source_paths"]))
        result = plan(output, "qwen", kwargs["source_paths"])
        result["qualification_result_sha256"] = file_sha256(qualification)
        atomic_json(output / "protocol.json", result)
        atomic_json(
            output / "seal.json", {"protocol_sha256": file_sha256(output / "protocol.json")}
        )
        return result

    monkeypatch.setattr(campaign, "prepare", prepare)
    monkeypatch.setattr(campaign, "prepare_fresh", prepare_fresh)

    def verify_preparation(path):
        result = read_json(path / "protocol.json")
        if file_sha256(path / "protocol.json") != read_json(path / "seal.json")["protocol_sha256"]:
            raise ValueError("Changed prose preparation")
        campaign.check_repo(result["source_sha256"])
        return result

    def verify_authorization(path, authorization):
        auth = read_json(authorization)
        campaign.check_repo(auth["source_sha256"])
        for key, value in auth["models"].items():
            if (
                file_sha256(path.parent / key / "protocol.json")
                != value["prepared_protocol_sha256"]
            ):
                raise ValueError("Changed latent preparation")
        return read_json(path / "protocol.json"), auth

    monkeypatch.setattr(campaign, "verify_preparation", verify_preparation)
    monkeypatch.setattr(campaign, "verify_authorization", verify_authorization)
    qualification = tmp_path / "old_qualification/result.json"
    atomic_json(
        qualification,
        {
            "schema": "transport-prose-qualification-result-v1",
            "status": "complete",
            "test_fixture": False,
            "qualified": False,
            "selected_candidate": "R1",
        },
    )
    raw = qualification.parent / "synthetic_raw_generation.json"
    atomic_json(raw, {"test_fixture": True, "raw": "artificial audit binding"})
    auditor = repo / "scripts/audit_transport_prose.py"
    auditor.parent.mkdir(parents=True, exist_ok=True)
    auditor.write_text("# Independent synthetic audit source\n", encoding="utf-8")
    audit = tmp_path / "qualification_audit/audit_receipt.json"
    atomic_json(
        audit,
        {
            "schema": "transport-prose-qualification-independent-audit-v1",
            "phase": "old_AB_qualification",
            "status": "pass",
            "test_fixture": False,
            "production_functions_imported": False,
            "model_calls": 0,
            "classifier_fits": 0,
            "raw_records_reparsed": 512,
            "qualification_result_sha256": file_sha256(qualification),
            "auditor_sha256": file_sha256(auditor),
            "input_sha256": {str(p): file_sha256(p) for p in (qualification, raw)},
        },
    )
    return SimpleNamespace(
        repo=repo,
        bank=bank,
        author=author,
        source=repo / "policy/capture.py",
        prepared=tmp_path / "prepared",
        frozen=tmp_path / "frozen",
        qualification=qualification,
        qualification_raw=raw,
        auditor=auditor,
        qualification_audit=audit,
        auth=tmp_path / "authorization.json",
        campaign=tmp_path / "campaign",
        calls=calls,
        prepare_fresh=prepare_fresh,
    )


def _prepare(setup):
    return campaign.prepare_all(setup.prepared, setup.frozen, setup.qualification)


def _authorize(setup):
    _prepare(setup)
    return campaign.authorize(setup.prepared, setup.auth, setup.qualification_audit)


def test_source_closure_unites_capture_prose_analysis_and_all_fresh_inputs(setup):
    sources = campaign.common_sources()
    assert sources == sorted(set(sources))
    assert set(campaign.CAPTURE_SOURCES + campaign.PROSE_SOURCES + campaign.CORE_FILES) <= set(
        sources
    )
    assert setup.bank.relative_to(setup.repo).as_posix() in sources
    assert setup.author.relative_to(setup.repo).as_posix() in sources
    setup.source.unlink()
    with pytest.raises(ValueError, match="Missing"):
        campaign.common_sources()


def test_prepare_three_matched_plans_without_requiring_positive_qualification(setup):
    result = _prepare(setup)
    assert [key for key, _ in setup.calls] == ["llama", "qwen", "prose"]
    assert setup.calls[0][1] == setup.calls[1][1] == setup.calls[2][1]
    assert result["status"] == "prepared_no_cohort_calls"
    assert result["qualified_prose"] is False
    assert result["selected_prose_candidate"] == "R1"
    assert result["inventory"] == {"llama": 14976, "qwen": 14976, "prose": 3072}
    for key, expected in result["prepared_protocol_sha256"].items():
        assert file_sha256(setup.prepared / key / "protocol.json") == expected
    with pytest.raises(ValueError, match="preserve"):
        _prepare(setup)


@pytest.mark.parametrize("change", [{"status": "running"}, {"test_fixture": True}])
def test_incomplete_or_fixture_selection_blocks_before_any_preparation(setup, change):
    selected = read_json(setup.qualification)
    selected.update(change)
    atomic_json(setup.qualification, selected)
    with pytest.raises(ValueError, match="real old-format qualification"):
        _prepare(setup)
    assert setup.calls == []
    assert not setup.prepared.exists()


@pytest.mark.parametrize("difference", ["source", "bank"])
def test_prepare_rejects_a_forked_prose_source_closure_or_bank(setup, monkeypatch, difference):
    def differing(*args, **kwargs):
        result = setup.prepare_fresh(*args, **kwargs)
        if difference == "source":
            result["source_sha256"] = {**result["source_sha256"], "extra.py": "0" * 64}
        else:
            result["bank_sha256"] = "0" * 64
        return result

    monkeypatch.setattr(campaign, "prepare_fresh", differing)
    with pytest.raises(ValueError):
        _prepare(setup)
    assert setup.prepared.is_dir()
    assert not (setup.prepared / "campaign_preparation.json").exists()


def test_authorization_binds_every_plan_and_independent_old_raw_audit(setup):
    auth = _authorize(setup)
    assert auth["models"].keys() == {"llama", "qwen"}
    assert auth["prose"]["qualification_audit_sha256"] == file_sha256(setup.qualification_audit)
    assert auth["prose"]["qualification_result_sha256"] == file_sha256(setup.qualification)
    assert auth["new_cohort_calls_before_authorization"] == 0
    assert auth["human_review_complete"] is False
    assert auth["fixed_inventory_per_model"] == 14976
    with pytest.raises(ValueError, match="existing authorization"):
        campaign.authorize(setup.prepared, setup.auth, setup.qualification_audit)


@pytest.mark.parametrize("mutation", ["source", "latent_plan", "prose_plan", "selection"])
def test_pre_authorization_tampering_creates_no_authorization(setup, mutation):
    _prepare(setup)
    if mutation == "source":
        setup.source.write_text("changed after preparation", encoding="utf-8")
    elif mutation == "selection":
        atomic_json(setup.qualification, {"changed": True})
    else:
        key = "llama" if mutation == "latent_plan" else "prose"
        atomic_json(setup.prepared / key / "protocol.json", {"changed": True})
    with pytest.raises(ValueError):
        campaign.authorize(setup.prepared, setup.auth, setup.qualification_audit)
    assert not setup.auth.exists()


@pytest.mark.parametrize(
    "mutation",
    [
        "failed",
        "unbound_result",
        "wrong_schema",
        "fixture",
        "changed_raw",
        "auditor_changed",
        "incomplete_count",
        "production_imports",
    ],
)
def test_passing_word_alone_cannot_authorize_a_bad_qualification_audit(setup, mutation):
    _prepare(setup)
    audit = read_json(setup.qualification_audit)
    if mutation == "failed":
        audit["status"] = "failed_preserved"
    elif mutation == "unbound_result":
        audit["input_sha256"] = {}
    elif mutation == "wrong_schema":
        audit["schema"] = "unrelated-check"
    elif mutation == "fixture":
        audit["test_fixture"] = True
    elif mutation == "auditor_changed":
        setup.auditor.write_text("changed independent checker", encoding="utf-8")
    elif mutation == "incomplete_count":
        audit["raw_records_reparsed"] = 511
    elif mutation == "production_imports":
        audit["production_functions_imported"] = True
    else:
        atomic_json(setup.qualification_raw, {"changed after independent audit": True})
    atomic_json(setup.qualification_audit, audit)
    with pytest.raises(ValueError):
        campaign.authorize(setup.prepared, setup.auth, setup.qualification_audit)
    assert not setup.auth.exists()


def test_exact_stage_order_collects_all_outputs_before_either_analysis(setup, monkeypatch):
    _authorize(setup)
    commands = []

    def subprocess_run(command, **kwargs):
        assert kwargs == {"cwd": setup.repo, "check": False}
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(campaign.subprocess, "run", subprocess_run)
    result = campaign.execute(setup.prepared, setup.frozen, setup.campaign, setup.auth)
    assert result["completed_stages"] == [
        "llama_capture",
        "qwen_capture",
        "prose_capture",
        "llama_analysis",
        "qwen_analysis",
        "latent_audit",
        "prose_analysis",
        "prose_audit",
    ]
    assert result["status"] == "complete_audited"
    assert len(commands) == 8
    assert [command[1] for command in commands[:3]] == [
        "scripts/run_transport_capture.py",
        "scripts/run_transport_capture.py",
        "scripts/run_transport_prose.py",
    ]
    analysis = commands[6]
    assert analysis[analysis.index("--latent-audit") + 1] == str(result["latent_audit"])
    assert commands[7][commands[7].index("--qualification") + 1] == str(setup.qualification.parent)
    with pytest.raises(ValueError, match="do not resume"):
        campaign.execute(setup.prepared, setup.frozen, setup.campaign, setup.auth)


@pytest.mark.parametrize("mutation", ["source", "latent_plan", "prose_plan", "qual_audit"])
def test_post_authorization_tampering_blocks_before_any_stage(setup, monkeypatch, mutation):
    _authorize(setup)
    if mutation == "source":
        setup.source.write_text("changed before execute", encoding="utf-8")
    elif mutation == "qual_audit":
        atomic_json(setup.qualification_audit, {"changed": True})
    else:
        key = "llama" if mutation == "latent_plan" else "prose"
        atomic_json(setup.prepared / key / "protocol.json", {"changed": True})
    commands = []
    monkeypatch.setattr(
        campaign.subprocess,
        "run",
        lambda command, **kwargs: commands.append(command) or SimpleNamespace(returncode=0),
    )
    with pytest.raises(ValueError):
        campaign.execute(setup.prepared, setup.frozen, setup.campaign, setup.auth)
    assert commands == []
    assert not setup.campaign.exists()


def test_wrong_frozen_instrument_root_is_rejected_before_expensive_capture(setup, monkeypatch):
    _authorize(setup)
    calls = []
    monkeypatch.setattr(
        campaign.subprocess,
        "run",
        lambda command, **kwargs: calls.append(command) or SimpleNamespace(returncode=0),
    )
    with pytest.raises(ValueError):
        campaign.execute(
            setup.prepared, setup.frozen.with_name("wrong_frozen"), setup.campaign, setup.auth
        )
    assert calls == []
    assert not setup.campaign.exists()


@pytest.mark.parametrize("failure", ["nonzero", "exception"])
def test_stage_failure_preserves_receipt_and_never_retries_or_runs_analysis(
    setup, monkeypatch, failure
):
    _authorize(setup)
    commands = []

    def subprocess_run(command, **kwargs):
        commands.append(command)
        if len(commands) == 2:
            if failure == "exception":
                raise OSError("synthetic worker launch failure")
            return SimpleNamespace(returncode=7)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(campaign.subprocess, "run", subprocess_run)
    with pytest.raises((ValueError, OSError)):
        campaign.execute(setup.prepared, setup.frozen, setup.campaign, setup.auth)
    state = read_json(setup.campaign / "campaign_state.json")
    assert state["status"] == "failed_preserved"
    assert state["completed_stages"] == ["llama_capture"]
    assert state["current_stage"] == "qwen_capture"
    assert len(commands) == len(state["stages"]) == 2
    if failure == "nonzero":
        assert state["stages"][-1]["exit_code"] == 7
    with pytest.raises(ValueError, match="do not resume"):
        campaign.execute(setup.prepared, setup.frozen, setup.campaign, setup.auth)
    assert len(commands) == 2
