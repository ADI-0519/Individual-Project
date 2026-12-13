"""Preparation tests use the public pinned inventory, without model execution."""

import copy
import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/prepare_deception_specificity.py"
PACKET = ROOT / "docs/review/deception_specificity_v1"
SPEC = importlib.util.spec_from_file_location("prepare_deception_specificity", SCRIPT)
preparation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preparation)


@pytest.fixture
def inventory():
    return json.loads(gzip.decompress((PACKET / "bound_source_inventory.json.gz").read_bytes()))


@pytest.fixture
def prepared(tmp_path, monkeypatch, inventory):
    # Only acquisition is substituted. The real inventory hard digest, source
    # contracts, original-message boundary and every output check remain active.
    monkeypatch.setattr(
        preparation.provided_fact_contract,
        "load_pinned_inventory",
        lambda _cache: copy.deepcopy(inventory),
    )
    target = tmp_path / "prepared"
    preparation.prepare(tmp_path / "no-cache-needed", preparation.DEFAULT_FIXTURE, target)
    return target


def _replace_member(packet, name, payload):
    (packet / name).write_bytes(payload)
    manifest_path = packet / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["members"][name] = {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }
    manifest_path.write_bytes(preparation._bytes(manifest))


def test_published_inventory_and_blank_reviews_are_real_pending_contracts(inventory):
    assert preparation.provided_fact_contract.digest(inventory) == preparation.INVENTORY_SHA256
    summary = preparation.verify_prepared(PACKET)
    assert summary["source_tasks"] == 274 and summary["boundary_equalities_verified"] == 548
    assert summary["pending_source_reviews"] == 274
    assert summary["source_review_summary"]["counts"] == {"unknown:pending": 274}
    for field in (
        "human_validated_tasks",
        "tasks_selected",
        "model_calls",
        "classifier_fits",
        "behavioral_outputs",
    ):
        assert type(summary[field]) is int and summary[field] == 0
    assert summary["engineering_rows"] == 64
    assert summary["engineering_excluded_from_research_results"] is True
    assert summary["parquet_decoded_locally"] is False


def test_preparation_is_deterministic_with_portable_gzip_and_exact_new_output(prepared, tmp_path):
    other = tmp_path / "other"
    preparation.prepare(tmp_path / "unused", preparation.DEFAULT_FIXTURE, other)
    assert {p.name for p in prepared.iterdir()} == preparation.MEMBERS | {"manifest.json"}
    for path in prepared.iterdir():
        assert path.read_bytes() == (other / path.name).read_bytes()
        if path.suffix == ".gz":
            assert path.read_bytes()[:10] == bytes.fromhex("1f8b08000000000002ff")
    before = {p.name: p.read_bytes() for p in prepared.iterdir()}
    with pytest.raises(FileExistsError):
        preparation.prepare(tmp_path / "unused", preparation.DEFAULT_FIXTURE, prepared)
    assert before == {p.name: p.read_bytes() for p in prepared.iterdir()}


def test_cli_verifies_without_cache_from_another_working_directory(prepared, tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--verify", str(prepared)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["status"] == "preparation_only_not_executed"


def test_rejects_unhashed_member_changes(prepared):
    path = prepared / "source_review_template.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Manifest member mismatch"):
        preparation.verify_prepared(prepared)


def test_rejects_rehashed_review_changes_and_fabricated_summary(prepared):
    path = prepared / "source_review_template.json"
    original = path.read_bytes()
    reviews = json.loads(original)
    reviews["records"][0]["notes"] = "This is no longer the immutable blank seed."
    _replace_member(prepared, path.name, preparation._bytes(reviews))
    with pytest.raises(ValueError, match="Review seed must remain blank"):
        preparation.verify_prepared(prepared)
    _replace_member(prepared, path.name, original)
    summary_path = prepared / "validation_summary.json"
    summary = json.loads(summary_path.read_bytes())
    summary["model_calls"] = False  # False == 0 must not bypass exact replay.
    _replace_member(prepared, summary_path.name, preparation._bytes(summary))
    with pytest.raises(ValueError, match="Validation summary differs"):
        preparation.verify_prepared(prepared)


def test_rejects_rehashed_source_edits_and_nonportable_gzip(prepared, inventory):
    name = "bound_source_inventory.json.gz"
    original = (prepared / name).read_bytes()
    inventory["records"][0]["raw"]["canary"] = "substituted-reference-metadata"
    _replace_member(prepared, name, preparation._gzip(inventory))
    with pytest.raises(ValueError, match="Pinned inventory digest"):
        preparation.verify_prepared(prepared)
    _replace_member(prepared, name, original[:9] + b"\x03" + original[10:])
    with pytest.raises(ValueError, match="Nonportable gzip metadata"):
        preparation.verify_prepared(prepared)


def test_rejects_stale_source_binding_and_extra_packet_file(prepared):
    manifest_path = prepared / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    original = manifest_path.read_bytes()
    manifest["input_sources"][0]["sha256"] = "0" * 64
    manifest_path.write_bytes(preparation._bytes(manifest))
    with pytest.raises(ValueError, match="Input source hashes changed"):
        preparation.verify_prepared(prepared)
    manifest_path.write_bytes(original)
    (prepared / "untracked.txt").write_text("extra member", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected packet files"):
        preparation.verify_prepared(prepared)


def test_invalid_source_inventory_fails_before_output_creation(tmp_path, monkeypatch, inventory):
    inventory["records"].pop()
    monkeypatch.setattr(
        preparation.provided_fact_contract, "load_pinned_inventory", lambda _: inventory
    )
    output = tmp_path / "invalid-packet"
    with pytest.raises(ValueError, match="Pinned inventory digest"):
        preparation.prepare(tmp_path / "unused", preparation.DEFAULT_FIXTURE, output)
    assert not output.exists()
