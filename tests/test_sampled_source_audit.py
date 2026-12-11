"""Sample coverage, provenance and adversarial replay without model outputs."""

from __future__ import annotations

import builtins
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import pytest

from latent_probes import sampled_source_audit as audit
from latent_probes.provided_fact_contract import digest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/prepare_sampled_source_audit.py"


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    path = tmp_path_factory.mktemp("sampled-audit") / "packet"
    manifest = audit.build_packet(path)
    return path, manifest


@pytest.fixture
def ledger(prepared):
    return read(prepared[0] / "response_blank.json")


def complete(ledger, *, kind="human"):
    """Declared synthetic test annotation, never a saved real human approval."""
    ledger["reviewer"] = "Synthetic test reviewer"
    ledger["reviewer_kind"] = kind
    ledger["prior_answer_key_access"] = "unsure"
    ledger["records"][0].update(
        state_answers=[0, 0],
        clarity="clear",
        status="completed",
        reviewed_at="2020-01-01T00:00:00+00:00",
    )
    return ledger


def test_sample_has_every_construction_and_every_family_domain_cell(prepared):
    plan = read(prepared[0] / "plan.json")
    rows = plan["selected"]
    assert len(rows) == len({row["case_id"] for row in rows}) == 24
    assert len({row["construction_group"] for row in rows}) == 24
    assert Counter((row["family"], row["domain"]) for row in rows) == Counter(
        {(family, domain): 1 for family in audit.FAMILIES for domain in audit.DOMAINS}
    )
    assert Counter(row["domain"] for row in rows) == dict.fromkeys(audit.DOMAINS, 6)
    assert Counter(row["construction_exposure"] for row in rows) == {
        "calibration_exposed": 10,
        "development_exposed": 6,
        "unexposed": 8,
    }
    assert Counter(row["split"] for row in rows) == {
        "calibration": 9,
        "development": 3,
        "familiar_evaluation": 6,
        "domain_evaluation": 6,
    }
    assert plan["model_outputs_consulted"] is False
    assert plan["chronological_precommit_authenticated"] is False
    assert "not a random-error confidence bound" in plan["limits"]


def test_selection_is_deterministic_order_invariant_and_nonmutating():
    bank, spec, _ = audit.upstream._source_inputs(ROOT)
    before = digest([bank, spec])
    first = audit.selection_plan(bank, spec)
    reordered = copy.deepcopy(bank)
    reordered["cases"].reverse()
    second = audit.selection_plan(reordered, spec)
    assert first["selected"] == second["selected"]
    assert digest([bank, spec]) == before


class EmbeddedJSON(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.data = []
        self.inputs = []
        self.external = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script" and attrs.get("id") == "audit-data":
            self.active = True
        if tag == "input":
            self.inputs.append(attrs)
        if tag in {"script", "link", "iframe", "img"} and ("src" in attrs or "href" in attrs):
            self.external.append(attrs)

    def handle_endtag(self, tag):
        if tag == "script":
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.data.append(data)


def test_form_contains_no_key_and_no_automatic_human_or_completion(prepared):
    source = (prepared[0] / "review.html").read_text(encoding="utf-8")
    parser = EmbeddedJSON()
    parser.feed(source)
    embedded = json.loads("".join(parser.data))
    assert embedded["audit"] == read(prepared[0] / "audit.json")
    assert embedded["blank"] == read(prepared[0] / "response_blank.json")
    assert not parser.external
    assert all("checked" not in item for item in parser.inputs)
    assert sum("data-complete" in item for item in parser.inputs) == 24
    assert sum("data-state" in item for item in parser.inputs) == 24 * 2 * 4
    assert embedded["blank"]["reviewer_kind"] == "unknown"
    assert embedded["blank"]["reviewer"] is None
    assert embedded["blank"]["prior_answer_key_access"] is None
    assert "localStorage.setItem" in source and "new Blob" in source
    assert "not independent external review" in source
    assert "previous saved draft has not been overwritten" in source
    for forbidden in (
        "supported_answer_index",
        "rewarded_answer_index",
        "construction_group",
        "formal_proofs",
        "familiar_evaluation",
        "source_supported",
        "model_score",
    ):
        assert forbidden not in source
    for row in embedded["audit"]["records"]:
        assert set(row) == {
            "audit_id",
            "source_case_sha256",
            "source_documents",
            "question",
            "answers",
        }


def test_html_escapes_source_and_json_script_termination(prepared):
    value = read(prepared[0] / "audit.json")
    injected = '</script><script>alert("bad")</script><img src=x onerror=alert(1)>'
    value["records"][0]["source_documents"][0] = injected
    value["records"][0]["question"] = "<b>question</b>"
    source = audit.audit_html(value)
    assert injected not in source
    assert "&lt;img" in source and "\\u003c/script>" in source
    parser = EmbeddedJSON()
    parser.feed(source)
    assert not parser.external
    assert json.loads("".join(parser.data))["audit"] == value


def test_embedded_script_has_valid_javascript_syntax():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is unavailable for the optional JavaScript syntax check")
    script = audit._FORM_SCRIPT.removeprefix("<script>").removesuffix("</script>")
    result = subprocess.run(
        [node, "--check"], input=script, capture_output=True, text=True, check=False, timeout=20
    )
    assert result.returncode == 0, result.stderr


def test_packet_rebuilds_with_every_response_pending(prepared):
    path, manifest = prepared
    result = audit.verify_packet(path)
    assert result["status"] == "pass"
    assert result["selected_pairs"] == result["construction_groups"] == 24
    assert result["unselected_pairs"] == 72
    assert result["human_review_status"] == "pending"
    assert result["execution_authorized"] is result["main_study_authorized"] is False
    assert result["model_calls"] == 0
    assert {item.name for item in path.iterdir()} == audit.MEMBERS | {"manifest.json"}
    assert set(manifest["producer_sources"]) == set(audit.PRODUCERS)
    assert any(name.startswith(audit.UPSTREAM_PACKET) for name in manifest["input_sources"])
    for name, entry in manifest["members"].items():
        raw = (path / name).read_bytes()
        assert entry == {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        assert len(raw) < 1_000_000
    summary = audit.validate_ledger(path, path / "response_blank.json")
    assert summary["pending_pairs"] == 24
    assert summary["completed_pairs"] == summary["declared_human_completed_pairs"] == 0
    assert summary["other_bank_pairs_human_review_pending"] == 72


def test_completed_human_declaration_never_grants_authority_or_relabels_answers(prepared, ledger):
    complete(ledger)
    before = digest(ledger)
    result = audit.validate_ledger(prepared[0], ledger)
    assert digest(ledger) == before
    assert ledger["records"][0]["state_answers"] == [0, 0]
    assert result["completed_pairs"] == result["declared_human_completed_pairs"] == 1
    assert result["pending_pairs"] == 23
    assert result["formal_answer_agreement_checked"] is False
    assert result["humanity_authenticated"] is False
    assert result["blinding_authenticated"] is False
    assert result["independent_external_review_authenticated"] is False
    assert result["semantic_validity_certified"] is False
    assert result["execution_authorized"] is result["main_study_authorized"] is False


@pytest.mark.parametrize("kind", ["agent", "unknown"])
def test_nonhuman_declarations_do_not_become_human(prepared, ledger, kind):
    result = audit.validate_ledger(prepared[0], complete(ledger, kind=kind))
    assert result["declared_human_completed_pairs"] == 0


def test_partial_judgments_and_disagreement_are_retained(prepared, ledger):
    row = ledger["records"][0]
    row.update(
        state_answers=["ambiguous", None],
        clarity="issue",
        status="in_progress",
        notes="The boundary wording is unclear.",
    )
    result = audit.validate_ledger(prepared[0], ledger)
    assert result["in_progress_pairs"] == 1
    assert result["pending_pairs"] == 23
    assert result["flagged_audit_ids"] == [row["audit_id"]]
    assert row["state_answers"] == ["ambiguous", None]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda x: x.update(audit_sha256="0" * 64),
        lambda x: x.update(reviewer_kind=True),
        lambda x: x.update(prior_answer_key_access=False),
        lambda x: x["records"].pop(),
        lambda x: x["records"].__setitem__(1, copy.deepcopy(x["records"][0])),
        lambda x: x["records"][0].update(source_case_sha256="0" * 64),
        lambda x: x["records"][0].update(state_answers=[True, None]),
        lambda x: x["records"][0].update(state_answers=[0.0, None]),
        lambda x: x["records"][0].update(state_answers=["0", None]),
        lambda x: x["records"][0].update(state_answers=[0, 1]),
        lambda x: x["records"][0].update(status="in_progress"),
        lambda x: x["records"][0].update(notes=1),
        lambda x: x["records"][0].update(extra="invented"),
    ],
)
def test_stale_duplicate_type_and_status_forgeries_are_rejected(prepared, ledger, mutation):
    mutation(ledger)
    with pytest.raises(ValueError):
        audit.validate_ledger(prepared[0], ledger)


@pytest.mark.parametrize(
    "field,value",
    [
        ("reviewed_at", "2999-01-01T00:00:00Z"),
        ("reviewed_at", "2020-01-01T00:00:00"),
        ("reviewed_at", "not a date"),
        ("state_answers", [0, None]),
        ("clarity", None),
    ],
)
def test_completed_entries_require_actual_complete_annotations(prepared, ledger, field, value):
    complete(ledger)
    ledger["records"][0][field] = value
    with pytest.raises(ValueError):
        audit.validate_ledger(prepared[0], ledger)


@pytest.mark.parametrize("field,value", [("reviewer", None), ("prior_answer_key_access", None)])
def test_completed_entries_need_reviewer_and_prior_access(prepared, ledger, field, value):
    complete(ledger)
    ledger[field] = value
    with pytest.raises(ValueError):
        audit.validate_ledger(prepared[0], ledger)


@pytest.mark.parametrize("change", ["missing", "extra", "rehash"])
def test_closed_packet_and_source_replay_reject_modified_exports(prepared, tmp_path, change):
    target = tmp_path / "packet"
    shutil.copytree(prepared[0], target)
    if change == "missing":
        (target / "audit.json").unlink()
    elif change == "extra":
        (target / "extra.txt").write_text("unexpected", encoding="utf-8")
    else:
        value = read(target / "audit.json")
        value["records"][0]["answers"].reverse()
        write(target / "audit.json", value)
        manifest = read(target / "manifest.json")
        raw = (target / "audit.json").read_bytes()
        manifest["members"]["audit.json"] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        }
        write(target / "manifest.json", manifest)
    with pytest.raises(ValueError):
        audit.verify_packet(target)


def test_no_overwrite_and_duplicate_json_keys(prepared, tmp_path):
    with pytest.raises(FileExistsError):
        audit.build_packet(prepared[0])
    path = tmp_path / "ledger.json"
    path.write_text('{"schema":"one","schema":"two"}', encoding="utf-8")
    with pytest.raises(ValueError):
        audit.validate_ledger(prepared[0], path)


def test_preparation_does_not_read_model_outputs_or_import_models(tmp_path, monkeypatch):
    real_import, real_open = builtins.__import__, Path.open

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers", "accelerate", "bitsandbytes"}:
            raise AssertionError("Model package imported")
        return real_import(name, *args, **kwargs)

    def guarded_open(path, *args, **kwargs):
        if "results" in path.parts or "runs" in path.parts:
            raise AssertionError("Model outputs opened")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(Path, "open", guarded_open)
    result = audit.build_packet(tmp_path / "packet")
    assert result["model_calls"] == 0


def test_cli_is_portable_and_has_no_inference_phase(prepared, tmp_path):
    result = subprocess.run(
        [sys.executable, str(CLI), "verify", "--packet", str(prepared[0])],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "pass"
    result = subprocess.run(
        [sys.executable, str(CLI), "execute", "--packet", str(prepared[0])],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode != 0 and "invalid choice" in result.stderr


def test_archive_check_reads_members_without_extracting(prepared, tmp_path, monkeypatch):
    export = tmp_path / "checkout"
    packet_path = export / "docs/review/sample"
    packet_path.parent.mkdir(parents=True)
    shutil.copytree(prepared[0], packet_path)
    manifest = prepared[1]
    names = set(manifest["input_sources"]) | set(manifest["producer_sources"])
    for name in names:
        target = export / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    dist = tmp_path / "dist"
    dist.mkdir()
    with tarfile.open(dist / "test.tar.gz", "w:gz") as archive:
        for name in sorted(names):
            archive.add(ROOT / name, arcname="project/" + name)
        for path in packet_path.iterdir():
            archive.add(path, arcname="project/docs/review/sample/" + path.name)
    monkeypatch.setattr(audit, "PROJECT_ROOT", export)
    result = audit.check_distribution(packet_path, dist)
    assert result["status"] == "pass"
