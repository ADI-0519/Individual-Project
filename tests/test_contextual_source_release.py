"""Disposable snapshot/archive tests; mocked replay is not model evidence."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import tarfile
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace

import pytest

from latent_probes.contextual_claims import read_document
from latent_probes.provided_fact_contract import canonical_bytes

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "source_release_wrapper_test", ROOT / "scripts/check_contextual_source_release.py"
)
wrapper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wrapper)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value) + b"\n")


def seal(run):
    plan = read_document(run / "plan.json")
    save(
        run / "manifest.json",
        {
            "schema": "SYNTHETIC_SEAL_NOT_MODEL_EVIDENCE",
            "plan_sha256": sha((run / "plan.json").read_bytes()),
            "report_sha256": sha((run / "report.json").read_bytes()),
            "start_sha256": sha((run / "execution_started.json").read_bytes()),
            "members": {
                f"natural/{job['job_id']}.json": sha(
                    (run / "natural" / (job["job_id"] + ".json")).read_bytes()
                )
                for job in plan["jobs"]
            },
        },
    )


def make_run(run, *, dependency_plan=None):
    run.mkdir(parents=True)
    plan = {
        "fixture": "synthetic wrapper tests, never research evidence",
        "jobs": [{"job_id": f"s_{number:024x}"} for number in range(72)],
        **(dependency_plan or {}),
    }
    save(run / "plan.json", plan)
    save(run / "preparation.json", {"fixture": "zero model calls"})
    save(run / "execution_started.json", {"fixture": "synthetic profile"})
    save(run / "report.json", {"gate": {"passed": False}, "fixture": True})
    for job in plan["jobs"]:
        save(run / "natural" / (job["job_id"] + ".json"), {"synthetic_job": job["job_id"]})
    seal(run)
    return plan


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    """Mock only scientific replay; independently assert byte-seal consistency."""
    run = tmp_path / "native-synthetic-run"
    plan = make_run(run)
    calls = []

    def replay(folder):
        folder = Path(folder)
        calls.append(folder)
        manifest = read_document(folder / "manifest.json")
        assert sha((folder / "plan.json").read_bytes()) == manifest["plan_sha256"]
        assert sha((folder / "report.json").read_bytes()) == manifest["report_sha256"]
        assert sha((folder / "execution_started.json").read_bytes()) == manifest["start_sha256"]
        for name, expected in manifest["members"].items():
            assert sha((folder / name).read_bytes()) == expected
        return {
            "status": "SYNTHETIC_REPLAY_CHECK",
            "source_gate_passed": read_document(folder / "report.json")["gate"]["passed"],
            "model_calls": 0,
            "main_study_authorized": False,
        }

    monkeypatch.setattr(wrapper, "replay_run", replay)
    return SimpleNamespace(run=run, plan=plan, calls=calls, replay=replay, tmp=tmp_path)


def test_collection_preserves_exact_77_bytes_and_returns_final_output_receipt(fixture, monkeypatch):
    output = fixture.tmp / "published/release"
    parent = output.parent
    parent.mkdir()
    for name in ("plan.json", "preparation.json"):
        (parent / name).write_bytes((fixture.run / name).read_bytes())
    original = fixture.replay

    def marked_replay(folder):
        return {
            **original(folder),
            "receipt_origin": "output" if Path(folder) == output else "snapshot",
        }

    monkeypatch.setattr(wrapper, "replay_run", marked_replay)
    receipt = wrapper.collect(fixture.run, output)
    assert receipt["copied_files"] == len(receipt["sha256"]) == 77
    assert receipt["receipt_origin"] == "output" and receipt["source_gate_passed"] is False
    assert receipt["main_study_authorized"] is False and receipt["model_calls"] == 0
    assert len(fixture.calls) == 2 and fixture.calls[0] != fixture.run
    assert fixture.calls[-1] == output
    assert {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} == set(
        receipt["sha256"]
    )
    for name, expected in receipt["sha256"].items():
        assert (output / name).read_bytes() == (fixture.run / name).read_bytes()
        assert sha((output / name).read_bytes()) == expected


def test_collection_never_overwrites_or_augments_existing_output(fixture):
    output = fixture.tmp / "existing"
    output.mkdir()
    (output / "user-file").write_text("retain this")
    with pytest.raises(FileExistsError):
        wrapper.collect(fixture.run, output)
    assert fixture.calls == [] and (output / "user-file").read_text() == "retain this"


def test_collection_cannot_write_inside_original_sealed_run(fixture):
    with pytest.raises(ValueError, match="into the source run"):
        wrapper.collect(fixture.run, fixture.run / "release")
    assert fixture.calls == [] and not (fixture.run / "release").exists()


@pytest.mark.parametrize("mutation", ["short", "duplicate", "unsafe"])
def test_member_roster_is_fixed_unique_and_safe_before_replay(fixture, mutation):
    plan = copy.deepcopy(fixture.plan)
    if mutation == "short":
        plan["jobs"].pop()
    elif mutation == "duplicate":
        plan["jobs"][0] = plan["jobs"][1]
    else:
        plan["jobs"][0]["job_id"] = "../../outside"
    save(fixture.run / "plan.json", plan)
    with pytest.raises(ValueError):
        wrapper.collect(fixture.run, fixture.tmp / "release")
    assert fixture.calls == []


@pytest.mark.parametrize("name", ["report.json", "natural/s_000000000000000000000000.json"])
def test_incomplete_source_is_rejected_without_creating_output(fixture, name):
    (fixture.run / name).unlink()
    output = fixture.tmp / "release"
    with pytest.raises(ValueError):
        wrapper.collect(fixture.run, output)
    assert not output.exists() and fixture.calls == []


@pytest.mark.parametrize("mutation", ["active", "extra_record"])
def test_source_must_be_sealed_and_unaugmented(fixture, mutation):
    if mutation == "active":
        (fixture.run / ".writer.lock").write_text("synthetic active writer")
    else:
        save(fixture.run / "natural/extra.json", {})
    with pytest.raises(ValueError):
        wrapper.collect(fixture.run, fixture.tmp / "release")
    assert fixture.calls == []


def test_snapshot_cannot_be_replaced_by_later_valid_live_bytes(fixture, monkeypatch):
    original = fixture.replay

    def replace_live_run_after_snapshot_replay(folder):
        receipt = original(folder)
        save(fixture.run / "report.json", {"gate": {"passed": True}, "fixture": "later version"})
        seal(fixture.run)
        return receipt

    monkeypatch.setattr(wrapper, "replay_run", replace_live_run_after_snapshot_replay)
    output = fixture.tmp / "release"
    with pytest.raises(ValueError, match="evidence changed"):
        wrapper.collect(fixture.run, output)
    assert not output.exists()


def test_copy_bytes_are_checked_again_after_final_replay(fixture, monkeypatch):
    output = fixture.tmp / "release"
    original = fixture.replay

    def mutate_after_final_replay(folder):
        receipt = original(folder)
        if Path(folder) == output:
            path = output / "report.json"
            path.write_bytes(path.read_bytes() + b" ")
        return receipt

    monkeypatch.setattr(wrapper, "replay_run", mutate_after_final_replay)
    with pytest.raises(ValueError, match="evidence changed"):
        wrapper.collect(fixture.run, output)


def test_parent_prospective_plan_must_match_before_copy(fixture):
    output = fixture.tmp / "published/release"
    save(output.parent / "plan.json", {"wrong": "prospective plan"})
    with pytest.raises(ValueError, match="Prospective parent copy differs"):
        wrapper.collect(fixture.run, output)
    assert not output.exists()


def test_parent_copy_changes_during_collection_are_rejected(fixture, monkeypatch):
    output = fixture.tmp / "published/release"
    output.parent.mkdir()
    parent = output.parent / "preparation.json"
    parent.write_bytes((fixture.run / "preparation.json").read_bytes())
    original = fixture.replay

    def mutate_parent_after_replay(folder):
        receipt = original(folder)
        if Path(folder) == output:
            parent.write_bytes(parent.read_bytes() + b" ")
        return receipt

    monkeypatch.setattr(wrapper, "replay_run", mutate_parent_after_replay)
    with pytest.raises(ValueError, match="parent copy changed"):
        wrapper.collect(fixture.run, output)


@pytest.mark.parametrize("relative", ["../outside", "/absolute", "C:/escape", "a\\b", "a//b", "."])
def test_dependency_paths_are_canonical_relative_names(relative):
    with pytest.raises(ValueError, match="Unsafe"):
        wrapper._relative(relative)


@pytest.fixture
def archive_fixture(fixture, monkeypatch):
    repo = fixture.tmp / "synthetic-repository"
    repo.mkdir()
    for name in wrapper.AUXILIARY:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    dependencies = {
        "src/synthetic_engine.py": b"# Explicitly synthetic archive fixture\n",
        "config.json": b'{"synthetic":true}\n',
        "docs/prior/manifest.json": b'{"synthetic":"prior release"}\n',
    }
    for name, raw in dependencies.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    run = repo / "docs/results/source/release"
    make_run(
        run,
        dependency_plan={
            "source_sha256": {
                "src/synthetic_engine.py": sha(dependencies["src/synthetic_engine.py"])
            },
            "config_path": "config.json",
            "config_sha256": sha(dependencies["config.json"]),
            "release": "docs/prior",
            "release_sha256": {"manifest.json": sha(dependencies["docs/prior/manifest.json"])},
        },
    )
    for name in ("plan.json", "preparation.json"):
        (run.parent / name).write_bytes((run / name).read_bytes())
    dist = fixture.tmp / "dist"
    dist.mkdir()
    archive = dist / "synthetic-0.1.tar.gz"

    def write_archive(*, omit=None, changed=None):
        with tarfile.open(archive, "w:gz") as stream:
            for path in sorted(repo.rglob("*")):
                if path.is_file():
                    relative = path.relative_to(repo).as_posix()
                    if relative != omit:
                        if relative == changed:
                            original = path.read_bytes()
                            path.write_bytes(original + b"wrong archive bytes")
                            try:
                                stream.add(path, arcname="synthetic-0.1/" + relative)
                            finally:
                                path.write_bytes(original)
                        else:
                            stream.add(path, arcname="synthetic-0.1/" + relative)

    write_archive()
    monkeypatch.setattr(wrapper, "PROJECT_ROOT", repo)
    return SimpleNamespace(
        repo=repo, run=run, dist=dist, archive=archive, write_archive=write_archive, fixture=fixture
    )


def test_real_nonextracting_archive_checker_covers_exact_dependency_closure(archive_fixture):
    result = wrapper.check_archive(archive_fixture.run, archive_fixture.dist)
    assert result == {"status": "pass", "source_plan_packet_test_members_checked": 90}


@pytest.mark.parametrize("mode", ["missing", "changed"])
def test_archive_cannot_omit_or_change_any_bound_raw_record(archive_fixture, mode):
    name = "docs/results/source/release/natural/s_000000000000000000000000.json"
    archive_fixture.write_archive(**{"omit" if mode == "missing" else "changed": name})
    with pytest.raises(ValueError, match="source-archive dependency"):
        wrapper.check_archive(archive_fixture.run, archive_fixture.dist)


@pytest.mark.parametrize("mutation", ["config", "source", "prior", "wrapper", "parent"])
def test_archive_rejects_changed_live_dependency_or_prospective_parent(archive_fixture, mutation):
    relative = {
        "config": "config.json",
        "source": "src/synthetic_engine.py",
        "prior": "docs/prior/manifest.json",
        "wrapper": wrapper.AUXILIARY[0],
        "parent": "docs/results/source/plan.json",
    }[mutation]
    path = archive_fixture.repo / relative
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        wrapper.check_archive(archive_fixture.run, archive_fixture.dist)


def test_archive_rejects_dependency_mutated_by_checker_after_expected_hash_capture(
    archive_fixture, monkeypatch
):
    path = archive_fixture.repo / "src/synthetic_engine.py"

    def execute_fake_checker(module):
        def check(*args):
            path.write_bytes(path.read_bytes() + b"changed after hash capture")
            return {"status": "synthetic pass"}

        module.check_archive = check

    loader = SimpleNamespace(create_module=lambda spec: None, exec_module=execute_fake_checker)
    monkeypatch.setattr(
        wrapper.importlib.util,
        "spec_from_file_location",
        lambda name, path: ModuleSpec(name, loader),
    )
    with pytest.raises(ValueError, match="dependency changed"):
        wrapper.check_archive(archive_fixture.run, archive_fixture.dist)


@pytest.mark.parametrize("name", ["plan.json", "preparation.json"])
def test_archive_requires_both_prospectively_committed_parent_copies(archive_fixture, name):
    (archive_fixture.run.parent / name).unlink()
    with pytest.raises(ValueError):
        wrapper.check_archive(archive_fixture.run, archive_fixture.dist)


def test_archive_refuses_run_outside_project_before_any_replay(fixture, monkeypatch):
    monkeypatch.setattr(wrapper, "PROJECT_ROOT", fixture.tmp / "another-repository")
    with pytest.raises(ValueError, match="stay in the project"):
        wrapper.check_archive(fixture.run, fixture.tmp)
    assert fixture.calls == []


def test_archive_requires_one_unambiguous_source_archive(archive_fixture):
    (archive_fixture.dist / "second.tar.gz").write_bytes(archive_fixture.archive.read_bytes())
    with pytest.raises(ValueError, match="exactly one source archive"):
        wrapper.check_archive(archive_fixture.run, archive_fixture.dist)
