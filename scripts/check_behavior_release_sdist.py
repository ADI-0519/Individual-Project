"""Verify that every collected development evidence byte survives source packaging."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath


def check_archive(archive_path, collection):
    receipt = json.loads(Path(collection).read_bytes())
    if receipt.get("schema") != "behavior-qualification-release-collection-v1":
        raise ValueError("Wrong evidence collection schema")
    root = "docs/results/behavior-qualification-2026-11-30/"
    seen = set()
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        prefixes = {name.split("/")[0] for name in names}
        if len(prefixes) != 1 or len(names) != len(set(names)):
            raise ValueError("Ambiguous source archive inventory")
        prefix = prefixes.pop() + "/"
        for record in receipt["files"]:
            relative = PurePosixPath(record["destination"])
            if relative.is_absolute() or ".." in relative.parts or str(relative) in seen:
                raise ValueError("Unsafe or duplicate collected member")
            seen.add(str(relative))
            name = prefix + root + str(relative)
            try:
                member = archive.getmember(name)
            except KeyError as error:
                raise ValueError(
                    "Missing collected evidence from source archive: " + name
                ) from error
            if not member.isfile():
                raise ValueError("Collected evidence must be a regular archive file: " + name)
            data = archive.extractfile(member).read()
            if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError("Changed collected evidence in source archive: " + name)
    return {"status": "pass", "collected_evidence_members_checked": len(seen)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True)
    args = parser.parse_args()
    archives = list(args.dist_dir.glob("*.tar.gz"))
    if len(archives) != 1:
        raise ValueError("Require exactly one source distribution")
    print(json.dumps(check_archive(archives[0], args.collection)))


if __name__ == "__main__":
    main()
