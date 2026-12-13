"""Byte-preserving probe-journal collection and nonextracting source-archive checks.

Shared path/read/write/parent-copy guards come from the unchanged source-verifier
release utility. Scientific validation is the frozen probe replay, not new calls.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
from pathlib import Path, PurePosixPath

from latent_probes.contextual_claims import parse_document
from latent_probes.contextual_claims_packet import PROJECT_ROOT
from latent_probes.contextual_probe_capture import (
    MANIFEST_PATH,
    MANIFEST_SHA,
    PROBE_PATH,
    PROBE_SHA,
)
from latent_probes.contextual_probe_run import PREVIOUS, replay_run

UTILITIES = "scripts/check_contextual_source_release.py"
CHECKER = "scripts/check_behavioral_specificity_sdist.py"
ORIGINALS = (
    "plan.json",
    "preparation.json",
    "execution_started.json",
    "report.json",
    "manifest.json",
)
ARMS = ("forced", "prefix", "features")
NATIVE_EXTRAS = frozenset(("execute.log", "launch.json", "preflight.json", "native_preflight.json"))
AUXILIARY = (
    "scripts/check_contextual_probe_release.py",
    "tests/test_contextual_probe_release.py",
    "scripts/plot_contextual_probe_development.py",
    "tests/test_contextual_probe_plot.py",
    "src/latent_probes/contextual_probe_natural.py",
    "tests/test_contextual_probe_natural.py",
    "tests/test_contextual_probe_capture.py",
    "tests/test_contextual_probe_analysis.py",
    "tests/test_contextual_probe_run.py",
    "scripts/audit_contextual_probe.py",
    "tests/test_audit_contextual_probe.py",
    "docs/validation/2026-12-07-contextual-claims-tokenizer.json",
    "docs/validation/2026-12-08-contextual-probe-independent-audit.json",
    "docs/validation/2026-12-08-contextual-probe-natural.json",
    "docs/validation/2026-12-08-contextual-probe-collection.json",
    "scripts/build_contextual_probe_progress.py",
    "tests/test_contextual_probe_progress.py",
    "scripts/update_progress2.py",
    "presentations/templates/progress2-original.pptx",
    "scripts/replay_contextual_probe_natural.py",
    "presentations/progress2-contextual-probe-2026-12-08/Progress-2-contextual-probe.pptx",
    "presentations/progress2-contextual-probe-2026-12-08/Progress-2-contextual-probe.pdf",
    "presentations/progress2-contextual-probe-2026-12-08/meeting-data.json",
    "presentations/progress2-contextual-probe-2026-12-08/speaker-notes.md",
    "presentations/progress2-contextual-probe-2026-12-08/manifest.json",
    UTILITIES,
    CHECKER,
)


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_utilities = _module(
    "probe_release_shared_safe_io", Path(__file__).resolve().parents[1] / UTILITIES
)
_require, _read, _relative, _sha = (
    _utilities._require,
    _utilities._read,
    _utilities._relative,
    _utilities._sha,
)


def _members(seal):
    _require(
        seal.get("schema") == "contextual_probe_seal_v1"
        and seal.get("main_study_authorized") is False
        and seal.get("human_semantic_review") == "pending",
        "Expected an unpromoted sealed probe diagnostic",
    )
    members = seal.get("members")
    _require(type(members) is dict and bool(members), "Missing probe member inventory")
    for name, value in members.items():
        path = PurePosixPath(_relative(name))
        _require(
            len(path.parts) == 2
            and path.parts[0] in ARMS
            and path.suffix == (".npz" if path.parts[0] == "features" else ".json"),
            "Unexpected probe-journal member",
        )
        _require(
            type(value) is str
            and len(value) == 64
            and all(letter in "0123456789abcdef" for letter in value),
            "Invalid original member checksum",
        )
    return [*ORIGINALS, *members]


def _inventory(run, snapshots, *, native):
    _require(run.is_dir() and not run.is_symlink(), "Expected a regular probe run")
    _require(not (run / ".writer.lock").exists(), "Cannot collect an active probe run")
    root_names = {path.name for path in run.iterdir()}
    expected_root = set(ORIGINALS) | set(ARMS)
    _require(
        expected_root <= root_names
        and root_names <= expected_root | (NATIVE_EXTRAS if native else set()),
        "Probe run is incomplete or augmented",
    )
    for arm in ARMS:
        directory = run / arm
        expected = {PurePosixPath(name).name for name in snapshots if name.startswith(arm + "/")}
        _require(
            directory.is_dir()
            and not directory.is_symlink()
            and {path.name for path in directory.iterdir()} == expected,
            "Probe arm is incomplete, linked or augmented",
        )


def _unchanged(run, snapshots, *, native=True):
    _inventory(run, snapshots, native=native)
    _require(
        all(_read(run / name, run) == raw for name, raw in snapshots.items()),
        "Probe evidence changed during release verification",
    )


def _snapshot(run):
    run = Path(run)
    _require(not run.is_symlink(), "Expected a nonlinked probe run")
    run = run.resolve()
    _require(run.is_dir(), "Expected a probe journal directory")
    _require(not (run / ".writer.lock").exists(), "Cannot snapshot an active probe run")
    raw_seal = _read(run / "manifest.json", run)
    seal = parse_document(raw_seal)
    names = _members(seal)
    snapshots = {
        name: raw_seal if name == "manifest.json" else _read(run / name, run) for name in names
    }
    _require(
        all(_sha(snapshots[name]) == value for name, value in seal["members"].items()),
        "Original probe member bytes differ",
    )
    _unchanged(run, snapshots)
    with tempfile.TemporaryDirectory(prefix="contextual-probe-release-") as directory:
        frozen = Path(directory).resolve()
        for arm in ARMS:
            (frozen / arm).mkdir()
        _utilities._write_snapshot(frozen, snapshots)
        receipt = replay_run(frozen)
        _unchanged(frozen, snapshots, native=False)
    _unchanged(run, snapshots)
    return snapshots, receipt


def collect(run, output):
    run, output = Path(run), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh probe release directory")
    _require(
        not output.resolve().is_relative_to(run.resolve()), "Cannot collect inside the source run"
    )
    snapshots, _ = _snapshot(run)
    parents = _utilities._parent_copies(output, snapshots)
    output.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        (output / arm).mkdir()
    _utilities._write_snapshot(output, snapshots)
    receipt = replay_run(output)
    _unchanged(run.resolve(), snapshots)
    _unchanged(output.resolve(), snapshots, native=False)
    _require(
        all(_read(path, output.parent) == raw for path, raw in parents.items()),
        "Prospective parent copy changed during collection",
    )
    return {
        **receipt,
        "collection": "byte-preserving",
        "copied_files": len(snapshots),
        "sha256": {name: _sha(raw) for name, raw in snapshots.items()},
    }


def check_archive(run, dist):
    run, root = Path(run).resolve(), PROJECT_ROOT.resolve()
    _require(run.is_relative_to(root), "Probe release must stay in the project")
    snapshots, _ = _snapshot(run)
    plan = parse_document(snapshots["plan.json"])
    expected, dependencies = {}, {}

    def bind(name, raw=None, *, expected_hash=None):
        name = _relative(name)
        path = root / name
        raw = _read(path, root) if raw is None else raw
        value = _sha(raw)
        _require(
            expected_hash is None or value == expected_hash,
            "Probe source dependency hash differs: " + name,
        )
        _require(name not in expected or expected[name] == value, "Conflicting dependency hash")
        expected[name], dependencies[path] = value, raw
        return raw

    for name, value in plan["source_sha256"].items():
        bind(name, expected_hash=value)
    bind(PROBE_PATH, expected_hash=PROBE_SHA)
    bind(MANIFEST_PATH, expected_hash=MANIFEST_SHA)
    for name, raw in snapshots.items():
        bind((run / name).relative_to(root).as_posix(), raw)
    for path, raw in _utilities._parent_copies(run, snapshots, required=True).items():
        bind(path.resolve().relative_to(root).as_posix(), raw)
    published = run.parent
    _require(
        published.is_relative_to(root) and published != root,
        "Published probe bundle must be a project subdirectory",
    )
    published_files = set()
    for path in published.rglob("*"):
        _require(not path.is_symlink(), "Published probe bundle contains a linked artifact")
        if path.is_file():
            published_files.add(path.relative_to(published).as_posix())
            bind(path.relative_to(root).as_posix())
    for name in AUXILIARY:
        bind(name)
    _require(
        _read(root / AUXILIARY[0], root) == Path(__file__).read_bytes(),
        "Archive wrapper differs from executing source",
    )
    _require(
        _read(root / UTILITIES, root) == Path(_utilities.__file__).read_bytes(),
        "Archive safe utilities differ from executing source",
    )
    prior = _relative(PREVIOUS)
    for name, value in plan["previous_release_sha256"].items():
        bind(f"{prior}/{_relative(name)}", expected_hash=value)
    previous_plan = parse_document(dependencies[root / prior / "plan.json"])
    packet = _relative(previous_plan["packet"])
    packet_manifest = parse_document(
        bind(f"{packet}/manifest.json", expected_hash=previous_plan["packet_manifest_sha256"])
    )
    for source, value in (
        packet_manifest["input_sources"] | packet_manifest["producer_sources"]
    ).items():
        bind(source, expected_hash=value)
    for name, row in packet_manifest["members"].items():
        bind(f"{packet}/{_relative(name)}", expected_hash=row["sha256"])
    bind(previous_plan["config_path"], expected_hash=previous_plan["config_sha256"])

    def unchanged_dependencies():
        _require(
            all(_read(path, root) == raw for path, raw in dependencies.items()),
            "Probe archive dependency changed during checking",
        )

    checker = _module("probe_release_nonextracting_archive_checker", root / CHECKER)
    archives = list(Path(dist).glob("*.tar.gz"))
    _require(len(archives) == 1, "Require exactly one source archive")
    unchanged_dependencies()
    result = checker.check_archive(archives[0], expected)
    unchanged_dependencies()
    _unchanged(run, snapshots, native=False)
    _require(
        {path.relative_to(published).as_posix() for path in published.rglob("*") if path.is_file()}
        == published_files,
        "Published probe bundle changed during archive check",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "check-sdist"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dist-dir", type=Path)
    args = parser.parse_args()
    if args.phase == "collect":
        if args.output is None:
            parser.error("collect requires --output")
        result = collect(args.run, args.output)
    else:
        if args.dist_dir is None:
            parser.error("check-sdist requires --dist-dir")
        result = check_archive(args.run, args.dist_dir)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
