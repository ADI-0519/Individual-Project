"""Verify the collected matched-development evidence and source archive closure."""

import argparse
import hashlib
import json
from pathlib import Path

from audit_matched_development import audit, load, same
from check_behavioral_specificity_sdist import check_archive

from latent_probes.archived_matched_replay import replay_archive as replay_run
from latent_probes.matched_reporting_behaviour import replay
from latent_probes.sampled_source_audit import verify_packet

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = "docs/results/development/matched-reporting-2026-12-11-v1"
AUDIT = "docs/validation/2026-12-11-matched-development-independent-audit.json"
ROSTER = "docs/validation/2026-12-11-matched-development-roster.json"
SAMPLE = "docs/review/sampled_source_audit_v1"
DECK = "presentations/progress2-matched-reporting-2026-12-11"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    bundle = ROOT / BUNDLE
    replay(bundle / "behaviour")
    replay_run(bundle / "capture")
    same(load(ROOT / AUDIT), audit(bundle / "behaviour", bundle / "capture"), "independent audit")
    verify_packet(ROOT / SAMPLE)
    collection = load(bundle / "collection.json")
    if collection["roster_sha256"] != sha(ROOT / ROSTER):
        raise ValueError("Prospective collection roster differs")
    actual = {
        p.relative_to(bundle).as_posix()
        for arm in ("behaviour", "capture")
        for p in (bundle / arm).rglob("*")
        if p.is_file()
    }
    if set(collection["members"]) != actual:
        raise ValueError("Collected raw member roster differs")
    expected = {}
    for name, record in collection["members"].items():
        path = bundle / name
        if (
            path.is_symlink()
            or sha(path) != record["sha256"]
            or path.stat().st_size != record["bytes"]
        ):
            raise ValueError("Collected evidence bytes differ: " + name)
        expected[f"{BUNDLE}/{name}"] = record["sha256"]
    for arm in ("behaviour", "capture"):
        for name, checksum in load(bundle / arm / "plan.json")["source_sha256"].items():
            if sha(ROOT / name) != checksum:
                raise ValueError("Bound producer changed: " + name)
            expected[name] = checksum
    for folder in (bundle / "figure", ROOT / SAMPLE, ROOT / DECK):
        for path in folder.iterdir():
            if path.is_file():
                expected[path.relative_to(ROOT).as_posix()] = sha(path)
    for name in (
        AUDIT,
        ROSTER,
        f"{BUNDLE}/collection.json",
        f"{BUNDLE}/README.md",
        "scripts/audit_matched_development.py",
        "scripts/check_matched_development_release.py",
        "scripts/check_behavioral_specificity_sdist.py",
        "scripts/plot_matched_development.py",
        "scripts/build_matched_development_progress.py",
        "docs/SOURCE_VALIDATION_AND_HUMAN_AUDIT_2026-12-11.md",
    ):
        expected[name] = sha(ROOT / name)
    for pattern in (
        "test_matched*.py",
        "test_sampled_source_audit.py",
        "test_audit_matched_development.py",
    ):
        for path in (ROOT / "tests").glob(pattern):
            expected[path.relative_to(ROOT).as_posix()] = sha(path)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", "check-sdist"))
    parser.add_argument("--dist-dir", type=Path)
    args = parser.parse_args()
    if args.phase == "check-sdist" and args.dist_dir is None:
        parser.error("check-sdist requires --dist-dir")
    expected = verify()
    if args.phase == "check-sdist":
        archives = list(args.dist_dir.glob("*.tar.gz"))
        if len(archives) != 1:
            raise ValueError("Require exactly one source archive")
        result = check_archive(archives[0], expected)
    else:
        result = {
            "status": "pass",
            "raw_files": len(load(ROOT / BUNDLE / "collection.json")["members"]),
            "model_calls": 0,
        }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
