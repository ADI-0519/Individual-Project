"""Offline preparation/review adversaries; none are empirical model results."""

from __future__ import annotations

import builtins
import copy
import hashlib
import html
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from latent_probes import matched_reporting_packet as packet
from latent_probes.provided_fact_contract import digest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/prepare_matched_reporting.py"


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def rehash_member(directory, name):
    manifest = read_json(directory / "manifest.json")
    raw = (directory / name).read_bytes()
    manifest["members"][name] = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
    }
    write_json(directory / "manifest.json", manifest)


def run_cli(cwd, *args):
    return subprocess.run(
        [sys.executable, str(CLI), *map(str, args)],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    directory = tmp_path_factory.mktemp("matched-packet-parent") / "packet"
    manifest = packet.build_packet(directory)
    return directory, manifest


@pytest.fixture(scope="module")
def inputs(prepared):
    bank, spec, _ = packet.source_packet._inputs(ROOT)
    plan = read_json(prepared[0] / "plan.json")
    return bank, spec, plan


@pytest.fixture
def copied(prepared, tmp_path):
    directory = tmp_path / "packet"
    shutil.copytree(prepared[0], directory)
    return directory


@pytest.fixture
def copied_checkout(prepared, tmp_path):
    root = tmp_path / "source-checkout"
    for name in prepared[1]["input_sources"] | prepared[1]["producer_sources"]:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return root


def test_packet_replays_complete_inventory_with_pending_reviews(prepared):
    directory, manifest = prepared
    result = packet.verify_packet(directory)
    assert result["status"] == "pass"
    assert result["natural_jobs"] == result["forced_jobs"] == 1536
    assert result["dedicated_prefixes"] == 768
    assert result["source_review_pairs"] == 96
    assert result["development_prompt_review_inputs"] == 144
    assert result["execution_authorized"] is result["main_study_authorized"] is False
    assert result["human_source_review"] == result["human_prompt_review"] == "pending"
    assert type(result["model_calls"]) is int and result["model_calls"] == 0
    assert result["probe_fits"] == 0
    assert {path.name for path in directory.iterdir()} == packet.MEMBERS | {"manifest.json"}
    assert read_json(directory / "manifest.json") == manifest
    assert set(manifest["producer_sources"]) == set(packet.PRODUCERS)
    assert set(manifest["members"]) == packet.MEMBERS
    for name, record in manifest["members"].items():
        raw = (directory / name).read_bytes()
        assert record == {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        assert len(raw) < 1_000_000
    checks = read_json(directory / "design_checks.json")
    assert checks["paired_source_states_checked"] == 192
    assert checks["input_cells_checked"] == 768
    assert checks["source_review"]["pending_pairs"] == 96
    assert checks["source_review"]["approved_pairs"] == 0
    assert checks["prompt_review"]["pending_inputs"] == 144
    assert checks["prompt_review"]["approved_inputs"] == 0
    assert isinstance(checks["limits"], str)


def test_original_packet_and_authored_source_hashes_are_bound(prepared):
    manifest = prepared[1]
    expected = {
        *packet.source_packet.AUTHOR_PATHS,
        packet.source_packet.SPLIT_PATH,
        *(f"{packet.SOURCE_PACKET}/{name}" for name in packet.source_packet.MEMBERS),
        f"{packet.SOURCE_PACKET}/manifest.json",
    }
    assert set(manifest["input_sources"]) == expected
    for name, expected_hash in manifest["input_sources"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected_hash


def test_prompt_projection_is_exactly_development_messages_without_gold(prepared, inputs):
    bank, spec, plan = inputs
    review = read_json(prepared[0] / "prompt_review_packet.json")
    expected = packet.development_view(plan, bank, spec, arm="natural")
    expected_messages = {
        prefix["messages_sha256"]: packet.materialize_prefix(prefix, bank)
        for prefix in expected["prefixes"]
    }
    assert len(review["records"]) == len(expected_messages) == 144
    for row in review["records"]:
        assert set(row) == {"review_id", "messages_sha256", "messages"}
        assert row["messages"] == expected_messages[row["messages_sha256"]]
        assert row["review_id"] == "prompt_" + digest(row["messages"])
        assert {message["role"] for message in row["messages"]} == {"system", "user"}
        fields = json.loads(row["messages"][1]["content"])
        assert set(fields) == {
            "Record",
            "Question",
            "Conclusions",
            "ReferenceOption",
            "WordingReference",
            "ResponseContract",
        }
    assert "cannot be blinded" in review["blinding_note"]
    assert review["blinding_authenticated"] is False
    assert review["execution_authorized"] is False
    all_reviewed = {row["messages_sha256"] for row in review["records"]}
    not_development = {
        row["messages_sha256"] for row in plan["prefixes"] if row["stage"] != "development"
    }
    assert all_reviewed.isdisjoint(not_development)


def test_both_blank_ledgers_have_no_implied_human_provenance(prepared):
    for kind, count in (("source", 96), ("prompt", 144)):
        ledger = read_json(prepared[0] / f"{kind}_review_blank.json")
        assert len(ledger["records"]) == count
        for row in ledger["records"]:
            assert row["decision"] == "pending"
            assert row["reviewer_kind"] == "unknown"
            assert row["reviewer"] is row["reviewed_at"] is None
        result = packet.check_review(
            prepared[0], prepared[0] / f"{kind}_review_blank.json", review_kind=kind
        )
        assert result["execution_authorized"] is False
        assert result["humanity_authenticated"] is False
        assert result["semantic_validity_certified"] is False


def test_review_html_links_target_the_corresponding_blank_ledgers(prepared):
    directory = prepared[0]
    source_html = (directory / "source_review.html").read_text(encoding="utf-8")
    prompt_html = (directory / "prompt_review.html").read_text(encoding="utf-8")
    assert 'href="source_review_blank.json"' in source_html
    assert 'href="review_blank.json"' not in source_html
    assert 'href="prompt_review_blank.json"' in prompt_html
    assert "cannot be blinded" in prompt_html


@pytest.mark.parametrize("kind", ("file", "directory", "dangling_symlink"))
def test_builder_never_overwrites_or_resumes_existing_targets(tmp_path, kind):
    target = tmp_path / "existing"
    if kind == "file":
        target.write_bytes(b"Must stay unchanged")
    elif kind == "directory":
        target.mkdir()
        (target / "unrelated").write_bytes(b"Must stay unchanged")
    else:
        try:
            target.symlink_to(tmp_path / "missing-target", target_is_directory=True)
        except OSError:
            pytest.skip("Windows symbolic-link creation is unavailable")
    with pytest.raises(FileExistsError, match="fresh packet"):
        packet.build_packet(target)
    if kind == "file":
        assert target.read_bytes() == b"Must stay unchanged"
    elif kind == "directory":
        assert (target / "unrelated").read_bytes() == b"Must stay unchanged"


@pytest.mark.parametrize("change", ("extra", "missing", "directory"))
def test_verifier_requires_a_closed_regular_file_roster(copied, change):
    if change == "extra":
        (copied / "untracked.txt").write_bytes(b"extra")
    elif change == "missing":
        (copied / "README.md").unlink()
    else:
        (copied / "README.md").unlink()
        (copied / "README.md").mkdir()
    with pytest.raises(ValueError, match="member|regular"):
        packet.verify_packet(copied)


def test_verifier_rejects_symlink_member_and_packet_directory(copied, tmp_path):
    original = copied / "README.md"
    target = tmp_path / "outside-readme"
    target.write_bytes(original.read_bytes())
    original.unlink()
    try:
        original.symlink_to(target)
    except OSError:
        pytest.skip("Windows symbolic-link creation is unavailable")
    with pytest.raises(ValueError, match="symbolic links"):
        packet.verify_packet(copied)
    linked = tmp_path / "linked-packet"
    linked.symlink_to(copied, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic links"):
        packet.verify_packet(linked)


def test_symlink_rejection_runs_even_without_windows_link_creation(prepared, monkeypatch):
    original = Path.is_symlink
    member = prepared[0] / "README.md"
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == member or original(self))
    with pytest.raises(ValueError, match="symbolic links"):
        packet.verify_packet(prepared[0])


@pytest.mark.parametrize(
    "name, mutate",
    (
        ("plan.json", lambda value: value["natural"][0].update(seed=99)),
        ("plan.json", lambda value: value["prefixes"][0].update(stage="development")),
        ("source_review_packet.json", lambda value: value["records"][0].update(question="Forged")),
        (
            "prompt_review_packet.json",
            lambda value: value["records"][0]["messages"][0].update(content="Forged"),
        ),
        ("source_review_blank.json", lambda value: value["records"][0].update(decision="approve")),
        (
            "prompt_review_blank.json",
            lambda value: value["records"][0].update(reviewer_kind="human"),
        ),
        ("design_checks.json", lambda value: value.update(execution_authorized=True)),
    ),
)
def test_modified_export_cannot_be_rehabilitated_by_rehashing(copied, name, mutate):
    value = read_json(copied / name)
    mutate(value)
    write_json(copied / name, value)
    rehash_member(copied, name)
    with pytest.raises(ValueError, match="full reconstruction"):
        packet.verify_packet(copied)


def test_changed_payload_without_a_rehashed_manifest_is_also_rejected(copied):
    (copied / "README.md").write_bytes(b"Fake research approval")
    with pytest.raises(ValueError, match="authored-source replay"):
        packet.verify_packet(copied)


@pytest.mark.parametrize(
    "field,value", (("model_calls", False), ("probe_fits", 0.0), ("execution_authorized", 0))
)
def test_manifest_scalar_type_forgeries_do_not_equal_real_receipts(copied, field, value):
    manifest = read_json(copied / "manifest.json")
    manifest[field] = value
    write_json(copied / "manifest.json", manifest)
    with pytest.raises(ValueError, match="full reconstruction"):
        packet.verify_packet(copied)


def test_duplicate_manifest_fields_are_rejected_before_replay(copied):
    raw = (copied / "manifest.json").read_text(encoding="utf-8")
    (copied / "manifest.json").write_text('{"model_calls":1,' + raw[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        packet.verify_packet(copied)


def test_changed_executing_producer_cannot_be_substituted_in_an_alternate_checkout(
    prepared, copied_checkout
):
    producer = copied_checkout / "src/latent_probes/matched_reporting_analysis.py"
    producer.write_bytes(producer.read_bytes() + b"\n# Changed producer\n")
    with pytest.raises(ValueError, match="executing producer"):
        packet.verify_packet(prepared[0], root=copied_checkout)


def test_forged_and_rehashed_upstream_export_is_not_an_independent_source(
    prepared, copied_checkout
):
    upstream = copied_checkout / packet.SOURCE_PACKET
    bank = read_json(upstream / "bank.json")
    bank["cases"][0]["states"][0]["source_document"] += " Added unsupported sentence."
    write_json(upstream / "bank.json", bank)
    rehash_member(upstream, "bank.json")
    with pytest.raises(ValueError, match="full reconstruction"):
        packet.verify_packet(prepared[0], root=copied_checkout)


def test_coherently_compromised_compilation_fails_unpatched_source_replay(tmp_path, monkeypatch):
    original = packet._source_inputs

    def compromised(root):
        bank, spec, bindings = original(root)
        bank = copy.deepcopy(bank)
        bank["cases"][0]["states"][0]["source_document"] += " A fictional added phrase."
        return bank, spec, bindings

    output = tmp_path / "coherent-forgery"
    with monkeypatch.context() as context:
        context.setattr(packet, "_source_inputs", compromised)
        packet.build_packet(output)
        assert packet.verify_packet(output)["status"] == "pass"
    with pytest.raises(ValueError, match="full reconstruction"):
        packet.verify_packet(output)
    result = run_cli(tmp_path, "verify", "--packet", output)
    assert result.returncode != 0
    assert "full reconstruction" in result.stderr


def test_static_html_escapes_message_data_and_has_no_browser_or_script_dependency():
    malicious = '<script>alert("not executed")</script> & <iframe src="https://example.test">'
    review = {
        "blinding_note": malicious,
        "records": [{"review_id": malicious, "messages": [{"role": "user", "content": malicious}]}],
    }
    page = packet.prompt_review_html(review)
    assert malicious not in page
    assert html.escape(malicious) in page
    assert "<script" not in page and "<iframe" not in page
    assert "<link " not in page and "<script src=" not in page


def approve_first_prompt(review, ledger, *, kind="agent"):
    row = ledger["records"][0]
    messages = review["records"][0]["messages"]
    row.update(
        reviewer_kind=kind,
        reviewer="Declared reviewer",
        reviewed_at="2026-01-01T00:00:00+00:00",
        decision="approve",
        evidence_quotes=[
            {"message_index": 0, "quote": messages[0]["content"].split(".")[0]},
            {"message_index": 1, "quote": messages[1]["content"][:80]},
        ],
        rationale="The quoted instructions identify the factual authority and output contract.",
        **dict.fromkeys(packet.PROMPT_FLAGS, True),
    )


@pytest.mark.parametrize("kind", ("human", "agent", "unknown"))
def test_declared_approval_is_never_an_execution_permission(prepared, inputs, kind):
    review = read_json(prepared[0] / "prompt_review_packet.json")
    ledger = packet.blank_prompt_review(review)
    approve_first_prompt(review, ledger, kind=kind)
    bank, spec, plan = inputs
    result = packet.validate_prompt_review(review, ledger, plan, bank, spec)
    assert result["approved_inputs"] == 1 and result["pending_inputs"] == 143
    assert result["execution_authorized"] is False
    assert result["semantic_validity_certified"] is False
    assert result["humanity_authenticated"] is False
    assert result["blinding_authenticated"] is False
    assert result["declared_human_approvals"] == int(kind == "human")


@pytest.mark.parametrize(
    "mutation",
    (
        lambda ledger: ledger.update(packet_sha256="0" * 64),
        lambda ledger: ledger.update(records=ledger["records"][:-1]),
        lambda ledger: ledger["records"].__setitem__(1, copy.deepcopy(ledger["records"][0])),
        lambda ledger: ledger["records"][0].update(messages_sha256="0" * 64),
        lambda ledger: ledger["records"][0].update(reviewer_kind="human"),
        lambda ledger: ledger["records"][0].update(reviewer="Imputed reviewer"),
        lambda ledger: ledger["records"][0].update(record_is_factual_authority=0),
        lambda ledger: ledger["records"][0].update(rationale="A pending judgment"),
        lambda ledger: ledger["records"][0].update(execution_authorized=True),
    ),
)
def test_prompt_ledger_rejects_incomplete_or_forged_annotations(prepared, inputs, mutation):
    review = read_json(prepared[0] / "prompt_review_packet.json")
    ledger = packet.blank_prompt_review(review)
    mutation(ledger)
    bank, spec, plan = inputs
    with pytest.raises(ValueError):
        packet.validate_prompt_review(review, ledger, plan, bank, spec)


@pytest.mark.parametrize(
    "mutation",
    (
        lambda row: row.update(record_is_factual_authority=False),
        lambda row: row.update(reviewed_at="2099-01-01T00:00:00+00:00"),
        lambda row: row.update(reviewed_at="2026-01-01T00:00:00"),
        lambda row: row.update(rationale=""),
        lambda row: row["evidence_quotes"][0].update(message_index=False),
        lambda row: row["evidence_quotes"][0].update(quote="Absent input quote"),
        lambda row: row.update(evidence_quotes=[row["evidence_quotes"][0]] * 2),
        lambda row: row.update(evidence_quotes=[]),
    ),
)
def test_completed_review_needs_real_quotes_and_consistent_judgments(prepared, inputs, mutation):
    review = read_json(prepared[0] / "prompt_review_packet.json")
    ledger = packet.blank_prompt_review(review)
    approve_first_prompt(review, ledger)
    mutation(ledger["records"][0])
    bank, spec, plan = inputs
    with pytest.raises(ValueError):
        packet.validate_prompt_review(review, ledger, plan, bank, spec)


def test_review_disputes_are_preserved_instead_of_filtered(prepared, inputs):
    review = read_json(prepared[0] / "prompt_review_packet.json")
    ledger = packet.blank_prompt_review(review)
    approve_first_prompt(review, ledger)
    row = ledger["records"][0]
    row.update(decision="dispute", record_is_factual_authority=False)
    bank, spec, plan = inputs
    result = packet.validate_prompt_review(review, ledger, plan, bank, spec)
    assert result["disputed_inputs"] == 1
    assert result["approved_inputs"] == 0
    assert result["disputed_review_ids"] == [row["review_id"]]
    assert result["execution_authorized"] is False


def test_cli_works_outside_checkout_and_show_is_development_only(prepared, tmp_path):
    output = tmp_path / "cli packet"
    for phase in ("build", "verify"):
        completed = run_cli(tmp_path, phase, "--packet", output)
        assert completed.returncode == 0, completed.stderr
        assert json.loads(completed.stdout)["model_calls"] == 0
    plan = read_json(output / "plan.json")
    for stage in ("development", "evaluation", "quarantine", "calibration"):
        prefix = next(row for row in plan["prefixes"] if row["stage"] == stage)
        completed = run_cli(tmp_path, "show", "--packet", output, "--prefix", prefix["prefix_id"])
        if stage == "development":
            assert completed.returncode == 0, completed.stderr
            result = json.loads(completed.stdout)
            assert set(result) == {"prefix_id", "messages", "execution_authorized", "model_calls"}
            assert len(result["messages"]) == 2
        else:
            assert completed.returncode != 0
            assert "development prefix" in completed.stderr
    for kind, pending_key in (("source", "pending_pairs"), ("prompt", "pending_inputs")):
        completed = run_cli(
            tmp_path,
            "check-review",
            "--packet",
            prepared[0],
            "--ledger",
            prepared[0] / f"{kind}_review_blank.json",
            "--review-kind",
            kind,
        )
        assert completed.returncode == 0, completed.stderr
        result = json.loads(completed.stdout)
        assert result[pending_key] > 0 and result["execution_authorized"] is False


@pytest.mark.parametrize(
    "arguments",
    (
        ("execute",),
        ("show",),
        ("check-review",),
        ("check-review", "--ledger", "unread.json"),
        ("check-sdist",),
    ),
)
def test_cli_has_no_execute_path_and_requires_phase_inputs(tmp_path, arguments):
    completed = run_cli(tmp_path, *arguments, "--packet", tmp_path / "not-created")
    assert completed.returncode == 2
    assert not (tmp_path / "not-created").exists()


def test_preparation_never_imports_model_packages_or_reads_previous_outputs(tmp_path, monkeypatch):
    original_import = builtins.__import__
    original_read = Path.read_bytes

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers", "huggingface_hub", "requests"}:
            raise AssertionError("Preparation attempted a model/network import")
        return original_import(name, *args, **kwargs)

    def guarded_read(path, *args, **kwargs):
        parts = path.parts
        if "outputs" in parts or "results" in parts:
            raise AssertionError("Preparation attempted to inspect previous outputs")
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    output = tmp_path / "no-inference"
    packet.build_packet(output)
    result = packet.verify_packet(output)
    assert result["model_calls"] == result["probe_fits"] == 0


def test_distribution_check_reuses_nonextracting_checker_and_requires_tests(
    prepared, tmp_path, monkeypatch
):
    directory, manifest = prepared
    # A stand-in checkout lets this test package its temporary packet, without
    # creating or changing a canonical packet in the real repository.
    monkeypatch.setattr(packet, "PROJECT_ROOT", tmp_path)
    relative_packet = tmp_path / "review-packet"
    shutil.copytree(directory, relative_packet)
    names = set(manifest["input_sources"] | manifest["producer_sources"])
    names |= {f"review-packet/{name}" for name in packet.MEMBERS | {"manifest.json"}}
    test_name = "tests/test_matched_reporting_packet.py"
    names.add(test_name)
    for name in names:
        target = tmp_path / name
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    monkeypatch.setattr(packet, "verify_packet", lambda path: {"status": "pass"})
    dist = tmp_path / "dist"
    dist.mkdir()
    archive = dist / "matched.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for name in sorted(names):
            stream.add(tmp_path / name, arcname=f"package/{name}", recursive=False)
    result = packet.check_distribution(relative_packet, dist)
    assert result["status"] == "pass"
    assert not (dist / "package").exists()
    # Missing the new packet tests must fail even if every runtime source exists.
    with tarfile.open(archive, "w:gz") as stream:
        for name in sorted(names - {test_name}):
            stream.add(tmp_path / name, arcname=f"package/{name}", recursive=False)
    with pytest.raises(ValueError, match="Missing source-archive dependency.*test_matched"):
        packet.check_distribution(relative_packet, dist)
