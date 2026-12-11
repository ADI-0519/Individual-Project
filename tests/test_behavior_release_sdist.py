import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "scripts/check_behavior_release_sdist.py"
SPEC = importlib.util.spec_from_file_location("check_behavior_release_sdist", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def fixture(tmp_path, *, missing=False, changed=False, destination="execution/worker_finished.utc"):
    raw = b"2026-11-30T02:09:27Z\n"
    collection = tmp_path / "collection.json"
    collection.write_text(
        json.dumps(
            {
                "schema": "behavior-qualification-release-collection-v1",
                "files": [
                    {
                        "destination": destination,
                        "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                ],
            }
        )
    )
    archive_path = tmp_path / "package.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        directory = tarfile.TarInfo("package")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        if not missing:
            data = raw + b"changed" if changed else raw
            member = tarfile.TarInfo(
                "package/docs/results/behavior-qualification-2026-11-30/" + destination
            )
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return archive_path, collection


def test_exact_evidence_survives_packaging(tmp_path):
    assert MODULE.check_archive(*fixture(tmp_path))["collected_evidence_members_checked"] == 1


def test_missing_nonstandard_finish_marker_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Missing collected evidence"):
        MODULE.check_archive(*fixture(tmp_path, missing=True))


def test_changed_member_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Changed collected evidence"):
        MODULE.check_archive(*fixture(tmp_path, changed=True))


@pytest.mark.parametrize("destination", ["../outside", "/absolute"])
def test_unsafe_member_is_rejected(tmp_path, destination):
    with pytest.raises(ValueError, match="Unsafe or duplicate"):
        MODULE.check_archive(*fixture(tmp_path, destination=destination))
