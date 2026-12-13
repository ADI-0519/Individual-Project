"""Release replay of the prospectively committed development plan, without models."""

import hashlib
import importlib.util
import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest

from latent_probes.provided_fact_contract import canonical_bytes

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_behavioral_specificity_sdist",
    ROOT / "scripts/check_behavioral_specificity_sdist.py",
)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


def test_published_plan_replays_with_all_frozen_source_bindings():
    expected = CHECK.verify_release(ROOT)
    assert len(expected) >= 30
    assert set(CHECK.SOURCES) <= set(expected)
    assert all(name in expected for name in CHECK.TESTS)
    assert CHECK.PROTOCOL in expected
    assert CHECK.PACKET + "/bound_source_inventory.json.gz" in expected
    for name in ("plan", "protocol", "preparation"):
        assert f"{CHECK.PLAN_DIRECTORY}/{name}.json" in expected


def test_frozen_plan_and_sources_match_head_and_index():
    if not (ROOT / ".git").exists():
        pytest.skip("Source archive has no Git checkout; worktree byte bindings still verified")
    CHECK.verify_release(ROOT, check_index=True)


@pytest.mark.parametrize(
    "mutation", ["producer", "protocol", "preparation", "job", "status", "extra"]
)
def test_release_rejects_rehashed_semantic_or_source_changes(tmp_path, mutation):
    for relative in CHECK.verify_release(ROOT):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    plan_path = tmp_path / CHECK.PLAN_DIRECTORY / "plan.json"
    preparation_path = plan_path.with_name("preparation.json")
    if mutation == "producer":
        path = tmp_path / CHECK.SOURCES[0]
        path.write_bytes(path.read_bytes() + b"\n")
    elif mutation == "protocol":
        path = tmp_path / CHECK.PROTOCOL
        protocol = json.loads(path.read_bytes())
        protocol["responses_per_prompt"] = 5
        path.write_bytes(canonical_bytes(protocol) + b"\n")
    elif mutation == "preparation":
        preparation = json.loads(preparation_path.read_bytes())
        preparation["expected_generations"] = 63
        preparation_path.write_bytes(canonical_bytes(preparation) + b"\n")
    else:
        plan = json.loads(plan_path.read_bytes())
        if mutation == "job":
            plan["jobs"][0]["seed"] += 1
        elif mutation == "status":
            plan["research_status"] = "human_validated_confirmatory"
        else:
            plan["invented_extra_field"] = "ignored"
        plan_path.write_bytes(canonical_bytes(plan) + b"\n")
        preparation = json.loads(preparation_path.read_bytes())
        preparation["plan_sha256"] = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        preparation_path.write_bytes(canonical_bytes(preparation) + b"\n")
    with pytest.raises(ValueError):
        CHECK.verify_release(tmp_path)


def _archive(tmp_path, *, mode="exact"):
    relative = "src/latent_probes/behavioral_specificity_plan.py"
    data = b"frozen-source\n"
    archive_path = tmp_path / "package.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        directory = tarfile.TarInfo("package")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        if mode != "missing":
            member = tarfile.TarInfo("package/" + relative)
            if mode == "symlink":
                member.type = tarfile.SYMTYPE
                member.linkname = "outside"
                archive.addfile(member)
            else:
                actual = data + b"changed" if mode == "changed" else data
                member.size = len(actual)
                archive.addfile(member, io.BytesIO(actual))
                if mode == "duplicate":
                    archive.addfile(member, io.BytesIO(actual))
        if mode == "traversal":
            member = tarfile.TarInfo("package/../outside")
            member.size = 1
            archive.addfile(member, io.BytesIO(b"x"))
        if mode == "roots":
            member = tarfile.TarInfo("second/file")
            member.size = 1
            archive.addfile(member, io.BytesIO(b"x"))
    return archive_path, {relative: hashlib.sha256(data).hexdigest()}


def test_exact_source_archive_member(tmp_path):
    assert CHECK.check_archive(*_archive(tmp_path))["source_plan_packet_test_members_checked"] == 1


@pytest.mark.parametrize(
    "mode,match",
    [
        ("missing", "Missing source-archive"),
        ("changed", "Changed source-archive"),
        ("symlink", "regular archive"),
        ("duplicate", "Duplicate archive"),
        ("traversal", "Unsafe release member"),
        ("roots", "Ambiguous archive root"),
    ],
)
def test_archive_rejects_incomplete_changed_or_unsafe_members(tmp_path, mode, match):
    with pytest.raises(ValueError, match=match):
        CHECK.check_archive(*_archive(tmp_path, mode=mode))


@pytest.mark.parametrize("relative", [".", "../escape", "/absolute", "C:/absolute", "a\\b", "a//b"])
def test_unsafe_expected_inventory(tmp_path, relative):
    archive, _expected = _archive(tmp_path)
    with pytest.raises(ValueError, match="Unsafe release member"):
        CHECK.check_archive(archive, {relative: "0" * 64})


def test_archive_count_is_unambiguous(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        CHECK.check(tmp_path)
    _archive(tmp_path)
    (tmp_path / "duplicate.tar.gz").write_bytes((tmp_path / "package.tar.gz").read_bytes())
    with pytest.raises(ValueError, match="exactly one"):
        CHECK.check(tmp_path)
