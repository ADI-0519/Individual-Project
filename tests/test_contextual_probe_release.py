"""Release boundaries with disposable bytes and mocked scientific replay only."""

import copy
import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "probe_release_wrapper_test", ROOT / "scripts/check_contextual_probe_release.py"
)
wrapper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wrapper)


def encode(value):
    return json.dumps(value, sort_keys=True).encode() + b"\n"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    run = tmp_path / "native"
    model_bytes = {
        "forced/f_a.json": b'{"synthetic":"forced"}\n',
        "prefix/p_a.json": b'{"synthetic":"prefix"}\n',
        "features/f_a.npz": b"explicit synthetic opaque feature bytes",
        "features/p_a.npz": b"explicit synthetic opaque prefix bytes",
    }
    plan = {"source_sha256": {}, "previous_release_sha256": {}}
    seal = {
        "schema": "contextual_probe_seal_v1",
        "main_study_authorized": False,
        "human_semantic_review": "pending",
        "members": {name: sha(raw) for name, raw in model_bytes.items()},
    }
    files = {
        "plan.json": encode(plan),
        "preparation.json": b"{}\n",
        "execution_started.json": b'{"synthetic":"no model"}\n',
        "report.json": b'{"synthetic":"not research evidence"}\n',
        "manifest.json": encode(seal),
        **model_bytes,
    }
    for name, raw in files.items():
        write(run / name, raw)
    calls = []

    def replay(path):
        path = Path(path)
        calls.append(path)
        assert (path / "report.json").is_file()
        return {"status": "passed", "model_calls": 0, "checked_path": str(path)}

    monkeypatch.setattr(wrapper, "replay_run", replay)
    return SimpleNamespace(tmp=tmp_path, run=run, files=files, seal=seal, plan=plan, calls=calls)


def test_collection_is_exact_and_returns_the_copied_snapshot_receipt(fixture):
    write(fixture.run / "execute.log", b"native log not a published scientific artifact")
    output = fixture.tmp / "export" / "run"
    result = wrapper.collect(fixture.run, output)
    assert result["checked_path"] == str(output)
    assert result["copied_files"] == 9
    assert result["model_calls"] == 0
    for name, raw in fixture.files.items():
        assert (output / name).read_bytes() == raw
        assert result["sha256"][name] == sha(raw)
    assert not (output / "execute.log").exists()


def test_failed_job_forensic_feature_is_preserved_without_assuming_success_count(fixture):
    write(fixture.run / "forced/f_a.json", b'{"status":"technical_failure"}\n')
    fixture.seal["members"]["forced/f_a.json"] = sha((fixture.run / "forced/f_a.json").read_bytes())
    write(fixture.run / "manifest.json", encode(fixture.seal))
    output = fixture.tmp / "failure_export"
    result = wrapper.collect(fixture.run, output)
    assert result["copied_files"] == 9
    assert (output / "features/f_a.npz").read_bytes() == fixture.files["features/f_a.npz"]


@pytest.mark.parametrize(
    "kind",
    ["existing", "inside_source", "active", "extra_root", "extra_arm", "changed_member", "parent"],
)
def test_unsafe_or_inconsistent_collection_is_rejected(fixture, kind):
    output = fixture.tmp / "export" / "run"
    if kind == "existing":
        output.mkdir(parents=True)
    elif kind == "inside_source":
        output = fixture.run / "nested"
    elif kind == "active":
        write(fixture.run / ".writer.lock", b"active")
    elif kind == "extra_root":
        write(fixture.run / "unbound.json", b"{}")
    elif kind == "extra_arm":
        write(fixture.run / "features/unbound.npz", b"unbound")
    elif kind == "changed_member":
        write(fixture.run / "features/f_a.npz", b"changed")
    else:
        write(output.parent / "plan.json", b"not the prepared plan")
    with pytest.raises((ValueError, FileExistsError)):
        wrapper.collect(fixture.run, output)


@pytest.mark.parametrize(
    "member",
    [
        "../escape.json",
        "features/../../escape.npz",
        "features\\escape.npz",
        "C:/escape.npz",
        "/escape.npz",
        "features/x.json",
        "forced/x.npz",
    ],
)
def test_manifest_cannot_escape_or_change_member_role(fixture, member):
    fixture.seal["members"][member] = "0" * 64
    write(fixture.run / "manifest.json", encode(fixture.seal))
    with pytest.raises(ValueError):
        wrapper.collect(fixture.run, fixture.tmp / "export")


def test_mutated_native_snapshot_is_not_copied(fixture, monkeypatch):
    def replay(path):
        write(fixture.run / "report.json", b"changed after snapshot")
        return {"status": "synthetic"}

    monkeypatch.setattr(wrapper, "replay_run", replay)
    with pytest.raises(ValueError, match="changed during"):
        wrapper.collect(fixture.run, fixture.tmp / "export")


def test_mutated_parent_copy_is_rejected(fixture, monkeypatch):
    output = fixture.tmp / "export" / "run"
    write(output.parent / "plan.json", fixture.files["plan.json"])
    original = wrapper.replay_run

    def replay(path):
        result = original(path)
        if Path(path) == output:
            write(output.parent / "plan.json", b"changed")
        return result

    monkeypatch.setattr(wrapper, "replay_run", replay)
    with pytest.raises(ValueError, match="parent copy changed"):
        wrapper.collect(fixture.run, output)


@pytest.fixture
def archive_fixture(fixture, monkeypatch):
    repo = fixture.tmp / "project"
    run = repo / "docs/released/run"
    for name, raw in fixture.files.items():
        write(run / name, raw)
    for name in ("plan.json", "preparation.json"):
        write(run.parent / name, fixture.files[name])
    for name in wrapper.AUXILIARY:
        write(repo / name, (ROOT / name).read_bytes())
    for name, raw in {
        "src/frozen.py": b"# synthetic frozen source\n",
        "probe.npz": b"synthetic probe",
        "probe.json": b"synthetic manifest",
        "cfg.json": b"{}\n",
        "data/authored.json": b"[]\n",
        "src/compiler.py": b"# synthetic compiler\n",
        "docs/packet/bank.json": b"{}\n",
    }.items():
        write(repo / name, raw)
    packet = {
        "input_sources": {"data/authored.json": sha(b"[]\n")},
        "producer_sources": {"src/compiler.py": sha(b"# synthetic compiler\n")},
        "members": {"bank.json": {"sha256": sha(b"{}\n")}},
    }
    write(repo / "docs/packet/manifest.json", encode(packet))
    previous = {
        "packet": "docs/packet",
        "packet_manifest_sha256": sha(encode(packet)),
        "config_path": "cfg.json",
        "config_sha256": sha(b"{}\n"),
    }
    write(repo / "docs/prior/plan.json", encode(previous))
    write(repo / "docs/prior/manifest.json", b"{}\n")
    plan = copy.deepcopy(fixture.plan)
    plan["source_sha256"] = {"src/frozen.py": sha(b"# synthetic frozen source\n")}
    plan["previous_release_sha256"] = {
        "plan.json": sha(encode(previous)),
        "manifest.json": sha(b"{}\n"),
    }
    write(run / "plan.json", encode(plan))
    write(run.parent / "plan.json", encode(plan))
    monkeypatch.setattr(wrapper, "PROJECT_ROOT", repo)
    monkeypatch.setattr(wrapper, "PREVIOUS", "docs/prior")
    monkeypatch.setattr(wrapper, "PROBE_PATH", "probe.npz")
    monkeypatch.setattr(wrapper, "PROBE_SHA", sha(b"synthetic probe"))
    monkeypatch.setattr(wrapper, "MANIFEST_PATH", "probe.json")
    monkeypatch.setattr(wrapper, "MANIFEST_SHA", sha(b"synthetic manifest"))
    dist = fixture.tmp / "dist"
    dist.mkdir()

    def archive(omit=None, change=None):
        with tarfile.open(dist / "synthetic.tar.gz", "w:gz") as tar:
            for path in repo.rglob("*"):
                if path.is_file():
                    name = path.relative_to(repo).as_posix()
                    if name == omit:
                        continue
                    raw = path.read_bytes() + (b"changed" if name == change else b"")
                    member = tarfile.TarInfo("synthetic/" + name)
                    member.size = len(raw)
                    tar.addfile(member, io.BytesIO(raw))

    archive()
    return SimpleNamespace(repo=repo, run=run, dist=dist, archive=archive)


def test_real_nonextracting_archive_checker_covers_frozen_dependencies(archive_fixture):
    result = wrapper.check_archive(archive_fixture.run, archive_fixture.dist)
    # Nine journal files, two prospective copies, eleven auxiliary sources,
    # two probe assets, one producer, two prior files, four packet files and config.
    assert result == {"status": "pass", "source_plan_packet_test_members_checked": 48}


@pytest.mark.parametrize("mode", ["omit", "change"])
@pytest.mark.parametrize(
    "path",
    [
        "probe.npz",
        "src/frozen.py",
        "docs/packet/bank.json",
        "docs/released/run/features/f_a.npz",
        "src/latent_probes/contextual_probe_natural.py",
    ],
)
def test_archive_cannot_drop_or_mutate_a_dependency(archive_fixture, mode, path):
    archive_fixture.archive(**{mode: path})
    with pytest.raises(ValueError, match="source-archive dependency"):
        wrapper.check_archive(archive_fixture.run, archive_fixture.dist)


def test_live_dependency_mutation_is_not_checked_against_its_new_hash(archive_fixture):
    write(archive_fixture.repo / "src/frozen.py", b"edited after source freeze")
    with pytest.raises(ValueError, match="source dependency hash"):
        wrapper.check_archive(archive_fixture.run, archive_fixture.dist)


@pytest.mark.parametrize("artifact", ["README.md", "natural_secondary.json", "figures/probe.svg"])
def test_all_published_derivatives_are_archive_dependencies(archive_fixture, artifact):
    path = archive_fixture.run.parent / artifact
    write(path, b"synthetic published derivative")
    archive_fixture.archive(omit=path.relative_to(archive_fixture.repo).as_posix())
    with pytest.raises(ValueError, match="Missing source-archive dependency"):
        wrapper.check_archive(archive_fixture.run, archive_fixture.dist)
