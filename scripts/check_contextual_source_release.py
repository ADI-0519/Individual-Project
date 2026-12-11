"""Collect or byte-check the bounded source-first journal; never rescore a model."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import tempfile
from pathlib import Path, PurePosixPath

from latent_probes.contextual_claims import parse_document
from latent_probes.contextual_claims_packet import PROJECT_ROOT
from latent_probes.contextual_source_run import replay_run

ORIGINALS = (
    "plan.json",
    "preparation.json",
    "execution_started.json",
    "report.json",
    "manifest.json",
)
JOB_ID = re.compile(r"s_[0-9a-f]{24}\Z")
CHECKER = "scripts/check_behavioral_specificity_sdist.py"
AUXILIARY = (
    "scripts/check_contextual_source_release.py",
    "tests/test_contextual_source_release.py",
    "tests/test_contextual_source_run.py",
    "tests/test_contextual_source_verifier.py",
    "scripts/audit_contextual_source.py",
    "tests/test_audit_contextual_source.py",
    "docs/validation/2026-12-07-contextual-source-independent-audit.json",
    CHECKER,
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _relative(name):
    _require(
        type(name) is str
        and name
        and name != "."
        and "\\" not in name
        and ":" not in name
        and not PurePosixPath(name).is_absolute()
        and ".." not in PurePosixPath(name).parts
        and PurePosixPath(name).as_posix() == name,
        "Unsafe source-release path: " + str(name),
    )
    return name


def _read(path, root):
    path, root = Path(path), Path(root)
    _require(
        path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),
        "Expected a regular nonescaping source-release file: " + str(path),
    )
    return path.read_bytes()


def _members(plan):
    jobs = plan.get("jobs")
    _require(type(jobs) is list and len(jobs) == 72, "Expected exactly 72 source jobs")
    identifiers = [job.get("job_id") if type(job) is dict else None for job in jobs]
    _require(
        all(type(name) is str and JOB_ID.fullmatch(name) for name in identifiers)
        and len(set(identifiers)) == 72,
        "Unsafe or duplicate source job identity",
    )
    return [*ORIGINALS, *(f"natural/{name}.json" for name in identifiers)]


def members(run):
    run = Path(run)
    return _members(parse_document(_read(run / "plan.json", run)))


def _unchanged(root, snapshots):
    _require(
        all(_read(root / name, root) == raw for name, raw in snapshots.items()),
        "Source-release evidence changed during verification",
    )
    natural = root / "natural"
    expected = {Path(name).name for name in snapshots if name.startswith("natural/")}
    _require(
        natural.is_dir()
        and not natural.is_symlink()
        and {path.name for path in natural.iterdir()} == expected,
        "Source journal roster is incomplete or augmented",
    )


def _snapshot(run):
    run = Path(run)
    _require(run.is_dir() and not run.is_symlink(), "Expected a regular source-run directory")
    _require(not (run / ".writer.lock").exists(), "Cannot collect an active source run")
    plan_raw = _read(run / "plan.json", run)
    names = _members(parse_document(plan_raw))
    snapshots = {
        name: plan_raw if name == "plan.json" else _read(run / name, run) for name in names
    }
    _unchanged(run, snapshots)
    # Replaying a captured copy prevents live-path replacement between the
    # validation call and the bytes whose hashes will be returned or packaged.
    with tempfile.TemporaryDirectory(prefix="contextual-source-release-") as directory:
        frozen = Path(directory)
        _write_snapshot(frozen, snapshots)
        receipt = replay_run(frozen)
        _unchanged(frozen, snapshots)
    _unchanged(run, snapshots)
    return snapshots, receipt


def _write_snapshot(output, snapshots):
    for name, raw in snapshots.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)


def _parent_copies(output, snapshots, *, required=False):
    captured = {}
    for name in ("plan.json", "preparation.json"):
        path = output.parent / name
        if required or path.exists() or path.is_symlink():
            raw = _read(path, output.parent)
            _require(raw == snapshots[name], "Prospective parent copy differs: " + name)
            captured[path] = raw
    return captured


def _dependencies_unchanged(snapshots):
    _require(
        all(_read(path, PROJECT_ROOT) == raw for path, raw in snapshots.items()),
        "Source-release dependency changed during verification",
    )


def collect(run, output):
    run, output = Path(run), Path(output)
    if output.exists():
        raise FileExistsError("Choose a new release directory")
    _require(
        not output.resolve().is_relative_to(run.resolve()), "Cannot collect into the source run"
    )
    snapshots, _ = _snapshot(run)
    parents = _parent_copies(output, snapshots)
    output.mkdir(parents=True, exist_ok=False)
    _write_snapshot(output, snapshots)
    receipt = replay_run(output)
    _unchanged(output, snapshots)
    _unchanged(run, snapshots)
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
    run, root = Path(run), PROJECT_ROOT.resolve()
    _require(run.resolve().is_relative_to(root), "Source release must stay in the project")
    snapshots, _ = _snapshot(run)
    plan = parse_document(snapshots["plan.json"])
    expected, dependencies = {}, {}

    def bind(name, raw=None, expected_hash=None):
        name = _relative(name)
        path = root / name
        raw = _read(path, root) if raw is None else raw
        value = _sha(raw)
        _require(
            expected_hash is None or value == expected_hash,
            "Source dependency hash differs: " + name,
        )
        _require(
            name not in expected or expected[name] == value, "Conflicting source dependency binding"
        )
        expected[name], dependencies[path] = value, raw

    for name, value in plan["source_sha256"].items():
        bind(name, expected_hash=value)
    bind(plan["config_path"], expected_hash=plan["config_sha256"])
    for name, raw in snapshots.items():
        bind((run.resolve() / name).relative_to(root).as_posix(), raw)
    for path, raw in _parent_copies(run, snapshots, required=True).items():
        bind(path.resolve().relative_to(root).as_posix(), raw)
    for name in AUXILIARY:
        bind(name)
    release = _relative(plan["release"])
    for name, value in plan["release_sha256"].items():
        bind(f"{release}/{_relative(name)}", expected_hash=value)
    _require(
        _read(root / AUXILIARY[0], root) == Path(__file__).read_bytes(),
        "Archive wrapper checkout differs from executing source",
    )
    helper = root / CHECKER
    spec = importlib.util.spec_from_file_location("source_archive_byte_checker", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archives = list(Path(dist).glob("*.tar.gz"))
    _require(len(archives) == 1, "Require exactly one source archive")
    _dependencies_unchanged(dependencies)
    result = module.check_archive(archives[0], expected)
    _dependencies_unchanged(dependencies)
    _unchanged(run, snapshots)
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
