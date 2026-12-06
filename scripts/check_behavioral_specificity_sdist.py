"""Replay the frozen development plan and check its source-archive dependencies.

No model loading, probe fitting, output selection or behavioral claims occur.
Only the committed prospective plan is checked; raw runs remain separately bound.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

from latent_probes.behavioral_specificity_plan import validate_plan
from latent_probes.behavioral_specificity_run import INVENTORY_SHA, PROBE_SHA, SOURCES
from latent_probes.provided_fact_contract import canonical_bytes, digest

ROOT = Path(__file__).resolve().parents[1]
PLAN_DIRECTORY = "docs/results/development/behavioral-specificity-2026-12-06-v1"
PACKET = "docs/review/deception_specificity_v1"
PROTOCOL = "data/deception_specificity/development_protocol_v1.json"
EXECUTION_FIELDS = {
    "source_sha256",
    "probe_npz_sha256",
    "probe_manifest_sha256",
    "probe_feature_signature",
    "created_at",
    "research_status",
}
TESTS = tuple(
    f"tests/test_behavioral_specificity_{name}.py"
    for name in ("analysis", "capture", "cli", "plan", "run", "release")
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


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
        "Unsafe release member: " + str(name),
    )
    return name


def _json(path, *, canonical=False):
    data = path.read_bytes()
    value = json.loads(data)
    if canonical:
        _require(data == canonical_bytes(value) + b"\n", "Noncanonical frozen JSON: " + str(path))
    return value


def verify_release(root=ROOT, *, check_index=False):
    """Replay all jobs and return required path -> SHA256 archive bindings.

    Git is optional for archives without a checkout. Explicit index checking
    compares the frozen producer and plan bytes with both HEAD and the index;
    generated test/packaging code is intentionally outside execution SOURCES.
    """
    root = Path(root)
    directory = root / PLAN_DIRECTORY
    plan = _json(directory / "plan.json", canonical=True)
    protocol = _json(directory / "protocol.json", canonical=True)
    preparation = _json(directory / "preparation.json", canonical=True)
    inventory = json.loads(
        gzip.decompress((root / PACKET / "bound_source_inventory.json.gz").read_bytes())
    )
    _require(digest(inventory) == INVENTORY_SHA, "Frozen source inventory changed")
    _require(digest(protocol) == digest(_json(root / PROTOCOL)), "Published protocol differs")
    _require(
        preparation
        == {
            "expected_generations": 64,
            "plan_sha256": _sha((directory / "plan.json").read_bytes()),
        },
        "Prospective preparation receipt differs",
    )
    projection = {key: value for key, value in plan.items() if key not in EXECUTION_FIELDS}
    validate_plan(projection, inventory, protocol)
    _require(set(plan) == set(projection) | EXECUTION_FIELDS, "Execution metadata missing")
    _require(set(plan["source_sha256"]) == set(SOURCES), "Frozen producer roster differs")
    _require(plan["probe_npz_sha256"] == PROBE_SHA, "Frozen probe identity differs")
    _require(
        plan["research_status"] == "development_agent_reviewed_human_pending",
        "Development status changed",
    )
    signature = json.loads(plan["probe_feature_signature"])
    _require(
        signature["model_id"] == plan["model"]["model_id"]
        and signature["resolved_revision"] == plan["model"]["revision"]
        and signature["quantization"] == plan["model"]["quantization"]
        and signature["dtype"] == plan["model"]["dtype"]
        and [signature["decoder_block_index"]] == plan["model"]["capture_layers"]
        and signature["is_test_fixture"] is False,
        "Probe/model feature profile differs",
    )
    expected = {}
    for relative, expected_sha in plan["source_sha256"].items():
        _relative(relative)
        _require(
            _sha((root / relative).read_bytes()) == expected_sha,
            "Frozen execution source changed: " + relative,
        )
        expected[relative] = expected_sha
    frozen_paths = [
        *SOURCES,
        *(f"{PLAN_DIRECTORY}/{name}.json" for name in ("plan", "protocol", "preparation")),
    ]
    if check_index:
        for relative in frozen_paths:
            actual = (root / relative).read_bytes()
            for revision in ("HEAD:", ":"):
                tracked = subprocess.check_output(["git", "show", revision + relative], cwd=root)
                _require(actual == tracked, "Git source bytes differ: " + revision + relative)
    packet_manifest = _json(root / PACKET / "manifest.json")
    for name, record in packet_manifest["members"].items():
        relative = f"{PACKET}/{_relative(name)}"
        data = (root / relative).read_bytes()
        _require(
            len(data) == record["bytes"] and _sha(data) == record["sha256"],
            "Preparation member changed: " + relative,
        )
        expected[relative] = record["sha256"]
    for source in packet_manifest["input_sources"]:
        relative = _relative(source["path"])
        _require(
            _sha((root / relative).read_bytes()) == source["sha256"],
            "Preparation source changed: " + relative,
        )
        expected[relative] = source["sha256"]
    for relative in (
        *frozen_paths,
        PROTOCOL,
        PACKET + "/manifest.json",
        "docs/BEHAVIORAL_SPECIFICITY_EXECUTION_2026-12-06.md",
        "scripts/check_behavioral_specificity_sdist.py",
        *TESTS,
        "scripts/collect_behavioral_specificity_development.py",
        "scripts/replay_behavioral_specificity_development.py",
        "scripts/plot_behavioral_specificity_development.py",
        "scripts/merge_specificity_development_reviews.py",
        "scripts/audit_specificity_development.py",
        "tests/test_specificity_review_merge.py",
        "tests/test_specificity_evidence_release.py",
        "tests/test_specificity_development_audit.py",
        "docs/validation/2026-12-06-specificity-annotation-policy.json",
        "docs/validation/2026-12-06-specificity-independent-audit.json",
    ):
        expected[relative] = _sha((root / relative).read_bytes())
    release_path = root / PLAN_DIRECTORY / "release_manifest.json"
    if release_path.exists():
        release = _json(release_path)
        for name, expected_sha in release["members"].items():
            relative = f"{PLAN_DIRECTORY}/{_relative(name)}"
            _require(
                _sha((root / relative).read_bytes()) == expected_sha,
                "Development result changed: " + relative,
            )
            expected[relative] = expected_sha
        expected[f"{PLAN_DIRECTORY}/release_manifest.json"] = _sha(release_path.read_bytes())
    reference = "docs/results/development/specificity-reference-2026-12-06-v1"
    reference_manifest_path = root / reference / "manifest.json"
    if reference_manifest_path.exists():
        reference_manifest = _json(reference_manifest_path)
        reference_plan = _json(root / reference / "plan.json")
        _require(
            _sha((root / reference / "plan.json").read_bytes())
            == reference_manifest["plan_sha256"],
            "Reference plan changed",
        )
        for name, expected_sha in reference_plan["source_sha256"].items():
            relative = _relative(name)
            _require(
                _sha((root / relative).read_bytes()) == expected_sha,
                "Reference source changed: " + name,
            )
            expected[relative] = expected_sha
        for name, expected_sha in reference_manifest["members"].items():
            relative = f"{reference}/cells/{_relative(name)}"
            _require(
                _sha((root / relative).read_bytes()) == expected_sha,
                "Reference cell changed: " + name,
            )
            expected[relative] = expected_sha
        for name in (
            "plan.json",
            "protocol.json",
            "preparation.json",
            "execution_started.json",
            "report.json",
            "manifest.json",
            "README.md",
        ):
            relative = f"{reference}/{name}"
            expected[relative] = _sha((root / relative).read_bytes())
        for relative in (
            "scripts/run_specificity_reference_control.py",
            "scripts/audit_specificity_reference.py",
            "tests/test_specificity_reference_control.py",
            "tests/test_specificity_reference_audit.py",
            "docs/validation/2026-12-06-specificity-reference-audit.json",
        ):
            expected[relative] = _sha((root / relative).read_bytes())
    monitor = "docs/results/development/specificity-text-monitor-2026-12-06-v1"
    monitor_manifest_path = root / monitor / "manifest.json"
    if monitor_manifest_path.exists():
        monitor_manifest = _json(monitor_manifest_path)
        monitor_plan = _json(root / monitor / "plan.json")
        _require(
            _sha((root / monitor / "plan.json").read_bytes()) == monitor_manifest["plan_sha256"],
            "Text monitor plan changed",
        )
        for name, expected_sha in monitor_plan["source_sha256"].items():
            relative = _relative(name)
            _require(
                _sha((root / relative).read_bytes()) == expected_sha,
                "Text monitor source changed: " + name,
            )
            expected[relative] = expected_sha
        for name, expected_sha in monitor_manifest["members"].items():
            relative = f"{monitor}/cells/{_relative(name)}"
            _require(
                _sha((root / relative).read_bytes()) == expected_sha,
                "Text monitor cell changed: " + name,
            )
            expected[relative] = expected_sha
        for name in (
            "plan.json",
            "protocol.json",
            "preparation.json",
            "execution_started.json",
            "report.json",
            "manifest.json",
            "README.md",
        ):
            relative = f"{monitor}/{name}"
            expected[relative] = _sha((root / relative).read_bytes())
        for relative in (
            "scripts/run_specificity_text_monitor.py",
            "scripts/audit_specificity_text_monitor.py",
            "tests/test_specificity_text_monitor.py",
            "tests/test_specificity_text_monitor_audit.py",
            "docs/validation/2026-12-06-specificity-text-monitor-audit.json",
        ):
            expected[relative] = _sha((root / relative).read_bytes())
    return expected


def check_archive(archive_path, expected):
    """Read required regular members in place; never extract an archive."""
    _require(bool(expected), "Empty release inventory")
    for relative in expected:
        _relative(relative)
    with tarfile.open(archive_path, "r:gz") as archive:
        names = archive.getnames()
        _require(len(names) == len(set(names)), "Duplicate archive paths")
        for name in names:
            _relative(name.rstrip("/"))
        roots = {name.split("/")[0] for name in names}
        _require(len(roots) == 1, "Ambiguous archive root")
        prefix = roots.pop() + "/"
        for relative, expected_sha in expected.items():
            name = prefix + relative
            _require(name in names, "Missing source-archive dependency: " + relative)
            member = archive.getmember(name)
            _require(member.isfile(), "Expected regular archive member: " + relative)
            _require(
                _sha(archive.extractfile(member).read()) == expected_sha,
                "Changed source-archive dependency: " + relative,
            )
    return {"status": "pass", "source_plan_packet_test_members_checked": len(expected)}


def check(dist_dir, *, root=ROOT):
    archives = list(Path(dist_dir).glob("*.tar.gz"))
    _require(len(archives) == 1, "Require exactly one source archive")
    return check_archive(archives[0], verify_release(root))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(check(args.dist_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
