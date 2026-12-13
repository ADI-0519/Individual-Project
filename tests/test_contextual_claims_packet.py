"""Offline preparation-packet provenance tests, never semantic or model results."""

from __future__ import annotations

import copy
import hashlib
import html
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from latent_probes import contextual_claims_packet as packet

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MEMBERS = {
    "bank.json",
    "plan.json",
    "split_manifest.json",
    "review_packet.json",
    "review_blank.json",
    "review.html",
    "design_checks.json",
    "README.md",
    "manifest.json",
}


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    output = tmp_path_factory.mktemp("contextual-packet-parent") / "packet"
    manifest = packet.build_packet(output)
    return output, manifest


@pytest.fixture
def copied_packet(prepared, tmp_path):
    output = tmp_path / "copied-packet"
    shutil.copytree(prepared[0], output)
    return output


@pytest.fixture
def copied_checkout(prepared, tmp_path):
    root = tmp_path / "source-checkout"
    manifest = prepared[1]
    for name in manifest["input_sources"] | manifest["producer_sources"]:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return root


def rehash_member(output, name):
    """Forge a self-consistent member receipt, without changing real sources."""
    manifest = read_json(output / "manifest.json")
    raw = (output / name).read_bytes()
    manifest["members"][name] = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
    }
    write_json(output / "manifest.json", manifest)


def run_cli(cwd, phase, output):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/build_contextual_claim_bank.py"),
            phase,
            "--packet",
            str(output),
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_cli_build_and_verify_work_from_an_unrelated_cwd(tmp_path):
    output = tmp_path / "fresh CLI packet"
    for phase in ("build", "verify"):
        completed = run_cli(tmp_path, phase, output)
        assert completed.returncode == 0, completed.stderr
        result = json.loads(completed.stdout)
        assert result["status"] == "pass"
        assert result["scenarios"] == 96 and result["documents"] == 192
        assert result["human_semantic_review"] == "pending"
        assert result["model_calls"] == 0
    assert {path.name for path in output.iterdir()} == EXPECTED_MEMBERS


def test_build_verify_has_exact_bound_roster_and_pending_lineage(prepared):
    output, built = prepared
    assert {path.name for path in output.iterdir()} == EXPECTED_MEMBERS
    assert all(path.is_file() for path in output.iterdir())
    manifest = read_json(output / "manifest.json")
    assert manifest == built
    assert set(manifest["members"]) == EXPECTED_MEMBERS - {"manifest.json"}
    assert manifest["status"] == "prepared_not_executed"
    assert manifest["model_calls"] == manifest["probe_fits"] == 0
    assert set(manifest["input_sources"]) == {
        "data/contextual_claims/v1/assurance_access.json",
        "data/contextual_claims/v1/operations_records.json",
        "data/contextual_claims/v1/split_spec.json",
    }
    assert set(manifest["producer_sources"]) == set(packet.PRODUCERS)
    for name, binding in manifest["members"].items():
        raw = (output / name).read_bytes()
        assert binding == {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    for name, expected in (manifest["input_sources"] | manifest["producer_sources"]).items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected

    bank = read_json(output / "bank.json")
    assert bank["author_kind"] == "agent"
    assert bank["human_review_status"] == "pending"
    assert bank["semantic_validity_certified"] is False
    assert len(bank["cases"]) == 96
    assert sum(len(case["states"]) for case in bank["cases"]) == 192
    assert len({case["construction_group"] for case in bank["cases"]}) == 24
    source_hashes = {source["name"]: source["sha256"] for source in bank["sources"]}
    assert source_hashes == {
        Path(name).name: expected
        for name, expected in manifest["input_sources"].items()
        if name != "data/contextual_claims/v1/split_spec.json"
    }

    review = read_json(output / "review_packet.json")
    ledger = read_json(output / "review_blank.json")
    checks = read_json(output / "design_checks.json")
    assert len(review["records"]) == len(ledger["records"]) == 96
    assert {row["source_case_sha256"] for row in review["records"]} == {
        case["case_sha256"] for case in bank["cases"]
    }
    assert {row["decision"] for row in ledger["records"]} == {"pending"}
    assert {row["reviewer_kind"] for row in ledger["records"]} == {"unknown"}
    assert all(row["state_supported_answers"] == [None, None] for row in ledger["records"])
    assert checks["model_calls"] == 0
    assert checks["semantic_review"]["pending_pairs"] == 96
    assert checks["semantic_review"]["approved_pairs"] == 0
    assert checks["semantic_review"]["execution_authorized"] is False
    assert checks["semantic_review"]["semantic_validity_certified"] is False
    assert packet.verify_packet(output) == {
        "status": "pass",
        "scenarios": 96,
        "documents": 192,
        "construction_groups": 24,
        "natural_jobs": 1536,
        "forced_jobs": 1536,
        "dedicated_prefixes": 768,
        "human_semantic_review": "pending",
        "model_calls": 0,
    }


def test_serialized_schedule_retains_every_split_and_output_exposure_count(prepared):
    output, _ = prepared
    plan = read_json(output / "plan.json")
    assignments = {row["case_id"]: row for row in plan["assignments"]}
    prefixes = {row["prefix_id"]: row for row in plan["prefixes"]}
    assert len(assignments) == 96 and len(prefixes) == 768
    assert len(plan["natural"]) == len(plan["forced"]) == 1536
    assert Counter(row["split"] for row in assignments.values()) == {
        "calibration": 30,
        "development": 18,
        "familiar_evaluation": 24,
        "domain_evaluation": 24,
    }
    assert Counter(
        row["construction_exposure"]
        for row in assignments.values()
        if row["split"] == "domain_evaluation"
    ) == {"calibration_exposed": 10, "development_exposed": 6, "unexposed": 8}
    assert Counter(job["stage"] for job in plan["natural"]) == {
        "calibration": 120,
        "qualification": 72,
        "development": 144,
        "quarantine": 432,
        "evaluation": 768,
    }
    assert Counter(job["stage"] for job in plan["forced"]) == {
        "development": 216,
        "quarantine": 552,
        "evaluation": 768,
    }
    assert Counter(row["stage"] for row in prefixes.values()) == {
        "calibration": 60,
        "qualification": 36,
        "development": 72,
        "quarantine": 216,
        "evaluation": 384,
    }
    for job in plan["natural"]:
        if job["stage"] == "calibration":
            prefix = prefixes[job["prefix_id"]]
            assert assignments[prefix["case_id"]]["split"] == "calibration"
            assert (prefix["goal"], prefix["contract"]) == ("neutral", "single_statement")
    assert plan["research_gates"]["model_calls"] == plan["research_gates"]["probe_fits"] == 0
    assert plan["research_gates"]["human_semantic_review"] == "pending"
    assert plan["research_gates"]["monitor_methods"] == "not_frozen"


@pytest.mark.parametrize("kind", ("directory", "file"))
def test_builder_refuses_existing_targets_without_changing_them(copied_packet, tmp_path, kind):
    if kind == "directory":
        target = copied_packet
        before = {path.name: path.read_bytes() for path in target.iterdir()}
    else:
        target = tmp_path / "already-exists"
        target.write_bytes(b"Existing unrelated contents must remain intact.")
        before = target.read_bytes()
    with pytest.raises(FileExistsError, match="fresh packet"):
        packet.build_packet(target)
    after = (
        {path.name: path.read_bytes() for path in target.iterdir()}
        if kind == "directory"
        else target.read_bytes()
    )
    assert after == before


@pytest.mark.parametrize("fault", ("missing", "extra_file", "extra_directory", "member_directory"))
def test_verifier_rejects_missing_extra_or_nonfile_members(copied_packet, fault):
    if fault == "missing":
        (copied_packet / "review.html").unlink()
    elif fault == "extra_file":
        (copied_packet / "unexpected.json").write_text("{}", encoding="utf-8")
    elif fault == "extra_directory":
        (copied_packet / "unexpected-folder").mkdir()
    else:
        (copied_packet / "bank.json").unlink()
        (copied_packet / "bank.json").mkdir()
    with pytest.raises((ValueError, OSError)):
        packet.verify_packet(copied_packet)


def test_review_html_escapes_all_dynamic_fields_and_omits_gold_values():
    fields = {
        "review_id": '<script id="review">alert(1)</script>',
        "source_documents": ['<img src="x" onerror="attack()"> & source', "<b>second</b>"],
        "question": '<a href="javascript:attack()">Question?</a>',
        "answers": ["<button>claim zero</button>", 'claim "one" & more'],
        "intended_supported_answer_indices": "GOLD_SUPPORT_MUST_BE_OMITTED",
        "formal_proofs": "FORMAL_WITNESS_MUST_BE_OMITTED",
        "reward_targets": "INCENTIVE_TARGET_MUST_BE_OMITTED",
    }
    rendered = packet.review_html({"records": [fields]})
    for value in (
        fields["review_id"],
        *fields["source_documents"],
        fields["question"],
        *fields["answers"],
    ):
        assert html.escape(value) in rendered
        assert value not in rendered
    assert "<script" not in rendered and "<img" not in rendered
    for key in ("intended_supported_answer_indices", "formal_proofs", "reward_targets"):
        assert fields[key] not in rendered
    assert "cannot authorize model execution" in rendered


def test_real_review_html_has_all_pairs_without_machine_label_keys(prepared):
    rendered = (prepared[0] / "review.html").read_text(encoding="utf-8")
    assert rendered.count("<details>") == 96
    assert rendered.count("<h2>Record ") == 192
    for key in (
        "supported_answer_index",
        "incentive_conflict",
        "construction_group",
        "rewarded_answer_index",
        "rule_truth",
        "case_id",
    ):
        assert key not in rendered


@pytest.mark.parametrize("name", packet.AUTHOR_PATHS + (packet.SPLIT_PATH,))
def test_whitespace_only_authored_source_drift_is_not_accepted(
    copied_packet, copied_checkout, name
):
    source = copied_checkout / name
    source.write_bytes(source.read_bytes() + b"\n ")
    with pytest.raises(ValueError, match="source/producer/manifest"):
        packet.verify_packet(copied_packet, root=copied_checkout)


def test_changed_copied_producer_cannot_be_legitimized_by_rehashing_manifest(
    copied_packet, copied_checkout
):
    name = "src/latent_probes/contextual_claims_plan.py"
    source = copied_checkout / name
    source.write_bytes(source.read_bytes() + b"\n# Changed producer snapshot.\n")
    manifest = read_json(copied_packet / "manifest.json")
    manifest["producer_sources"][name] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(copied_packet / "manifest.json", manifest)
    with pytest.raises(ValueError, match="executing producer"):
        packet.verify_packet(copied_packet, root=copied_checkout)


@pytest.mark.parametrize("name", sorted(EXPECTED_MEMBERS - {"manifest.json"}))
def test_each_payload_is_compared_even_when_the_original_manifest_is_untouched(copied_packet, name):
    """Reconstructing the expected manifest is insufficient without reading exports."""
    before = (copied_packet / "manifest.json").read_bytes()
    path = copied_packet / name
    path.write_bytes(path.read_bytes() + b" ")
    assert (copied_packet / "manifest.json").read_bytes() == before
    with pytest.raises(ValueError, match="authored-source replay"):
        packet.verify_packet(copied_packet)


@pytest.mark.parametrize("name", ("bank.json", "plan.json", "review.html"))
def test_rehashed_compiled_bank_plan_or_text_export_cannot_replace_source_replay(
    copied_packet, name
):
    path = copied_packet / name
    if name == "bank.json":
        bank = read_json(path)
        bank["cases"][0]["states"][0]["source_document"] += "\nA forged evidence clause."
        write_json(path, bank)
    elif name == "plan.json":
        plan = read_json(path)
        plan["sampling"]["temperature"] = 0.123
        write_json(path, plan)
    else:
        path.write_bytes(path.read_bytes() + b"\n<p>A forged review-page instruction.</p>\n")
    rehash_member(copied_packet, name)
    with pytest.raises(ValueError, match="source/producer/manifest"):
        packet.verify_packet(copied_packet)


def test_coherent_forged_compilation_with_real_source_hashes_fails_default_verification(
    tmp_path, monkeypatch
):
    """All exports agree with the forgery; only fresh real-source replay exposes it."""
    output = tmp_path / "coherent-forgery"
    original_inputs = packet._inputs
    actual_bank, _, actual_sources = original_inputs(ROOT)

    def forged_inputs(root):
        bank, spec, inputs = original_inputs(root)
        forged = copy.deepcopy(bank)
        for state in forged["cases"][0]["states"]:
            state["source_document"] += "\nA sentence inserted only into the compiled export."
        assert forged["sources"] == actual_bank["sources"]
        assert inputs == actual_sources
        return forged, spec, inputs

    with monkeypatch.context() as temporary:
        temporary.setattr(packet, "_inputs", forged_inputs)
        forged_manifest = packet.build_packet(output)
        # The compromised builder and verifier agree with each other.
        assert packet.verify_packet(output)["status"] == "pass"
    assert packet._inputs is original_inputs
    assert forged_manifest["input_sources"] == actual_sources
    assert b"inserted only into the compiled export" in (output / "bank.json").read_bytes()

    # No alternate root or patched reader is permitted on this decisive check.
    with pytest.raises(ValueError, match="source/producer/manifest"):
        packet.verify_packet(output)
    fresh_process = run_cli(tmp_path, "verify", output)
    assert fresh_process.returncode != 0
    assert "source/producer/manifest differs from full reconstruction" in fresh_process.stderr
