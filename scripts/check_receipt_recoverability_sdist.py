"""Check that the new feasibility evidence and its raw dependencies survive packaging."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

DIAGNOSTIC = "docs/results/exploratory/receipt-recoverability-2026-12-01-v1"
FIGURE = "docs/results/exploratory/receipt-recoverability-2026-12-01-figure-v1"
BUNDLE = "docs/results/transport-2026-11-29/replay"
AUDIT = "docs/validation/2026-12-01-receipt-recoverability-independent-audit-v1.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(dist_dir):
    root = Path(__file__).resolve().parents[1]
    diagnostic = json.loads((root / DIAGNOSTIC / "manifest.json").read_bytes())
    figure = json.loads((root / FIGURE / "source_receipt.json").read_bytes())
    audit = json.loads((root / AUDIT).read_bytes())
    expected = {
        str(Path(DIAGNOSTIC, name).as_posix()): record["sha256"]
        for name, record in diagnostic["outputs"].items()
    }
    expected.update(
        {
            str(Path(FIGURE, name).as_posix()): record["sha256"]
            for name, record in figure["outputs"].items()
        }
    )
    expected.update(
        {
            str(Path(BUNDLE, name).as_posix()): digest
            for name, digest in diagnostic["inputs_sha256"].items()
        }
    )
    expected.update(
        {
            "scripts/diagnose_receipt_recoverability_v1.py": diagnostic["source_sha256"],
            "scripts/diagnose_transport_receipt_sensitivity_v1.py": diagnostic[
                "reused_validation_helper"
            ]["sha256"],
            "scripts/audit_receipt_recoverability_v1.py": audit["auditor_sha256"],
            "scripts/plot_receipt_recoverability_v1.py": figure["plot_source_sha256"],
        }
    )
    for relative in (
        DIAGNOSTIC + "/manifest.json",
        FIGURE + "/source_receipt.json",
        AUDIT,
        "docs/HANQI_RESEARCH_UPDATE_2026-12-01.md",
        "scripts/check_receipt_recoverability_sdist.py",
    ):
        expected[relative] = sha((root / relative).read_bytes())
    archives = list(Path(dist_dir).glob("*.tar.gz"))
    if len(archives) != 1:
        raise ValueError("Require exactly one source archive")
    with tarfile.open(archives[0], "r:gz") as archive:
        names = archive.getnames()
        roots = {name.split("/")[0] for name in names}
        if len(names) != len(set(names)) or len(roots) != 1:
            raise ValueError("Ambiguous archive inventory")
        prefix = roots.pop() + "/"
        for relative, digest in expected.items():
            if sha((root / relative).read_bytes()) != digest:
                raise ValueError("Current evidence binding changed: " + relative)
            member = archive.getmember(prefix + relative)
            if not member.isfile() or sha(archive.extractfile(member).read()) != digest:
                raise ValueError("Missing or changed source-archive evidence: " + relative)
    return {"status": "pass", "evidence_and_dependency_members_checked": len(expected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, required=True)
    print(json.dumps(check(parser.parse_args().dist_dir)))


if __name__ == "__main__":
    main()
