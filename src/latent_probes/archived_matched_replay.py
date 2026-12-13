"""Portable reader for the byte-frozen Python 3.11 matched-reporting archive.

The original producer and reports remain unchanged. Its validator runs first,
including source bindings, native-token receipts and feature projections. Only
the known late report-identity failure may use the narrow numeric comparison
below. Registered archive hashes prevent a rehashed report from becoming a new
reference merely because the change is small.
"""

from __future__ import annotations

import hashlib
import math
import platform
from pathlib import Path

from . import matched_reporting_run as legacy

LATE_REPORT_ERROR = "Matched metrics do not replay"
MAX_MEAN_ULPS = 8
# (plan, recorded report, capture seal), all raw SHA256 identities.
TRUSTED_ARCHIVES = frozenset(
    {
        (
            "e3f8e033c393227a1d28f8e70346e0b83a74579d81ed75a4e01597fefd43a49b",
            "2755bedce49a29635458af4d4077df7599bba28bbc18308ee7f51b31686f666e",
            "596d75527174a50909649cae72d6abc017ebbbf3a0c79ccd3fc1b154ad86770f",
        )
    }
)


def _snapshot(directory):
    paths = list(directory.rglob("*"))
    if directory.is_symlink() or any(path.is_symlink() for path in paths):
        raise ValueError("Archived replay does not follow symbolic links")
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
        if path.is_file()
    }


def _unchanged(directory, before):
    if _snapshot(directory) != before:
        raise ValueError("Archived evidence changed during replay")


def _identity(snapshot):
    return tuple(snapshot[name] for name in ("plan.json", "report.json", "manifest.json"))


def compare_reports(actual, recorded):
    """Require exact structure/types and permit at most eight ULP in means.

    All other finite floats are bit-identical, including signed zero. Counts,
    booleans, strings, lists and dictionary membership are never approximated.
    No absolute-tolerance floor conceals a sign or near-zero change.
    """
    differences = []

    def visit(left, right, path, key=None):
        if type(left) is not type(right):
            raise ValueError(f"Archived metric type differs: {path}")
        if type(right) is dict:
            if left.keys() != right.keys():
                raise ValueError(f"Archived metric dictionary differs: {path}")
            for name in right:
                visit(left[name], right[name], f"{path}.{name}", name)
        elif type(right) is list:
            if len(left) != len(right):
                raise ValueError(f"Archived metric list differs: {path}")
            for index, (first, second) in enumerate(zip(left, right, strict=True)):
                visit(first, second, f"{path}[{index}]")
        elif type(right) is float:
            if not math.isfinite(left) or not math.isfinite(right):
                raise ValueError(f"Nonfinite archived metric: {path}")
            if left.hex() == right.hex():
                return
            if math.copysign(1.0, left) != math.copysign(1.0, right):
                raise ValueError(f"Archived metric sign differs: {path}")
            unit = max(math.ulp(left), math.ulp(right))
            error = abs(left - right)
            if key != "mean_difference" or error > MAX_MEAN_ULPS * unit:
                raise ValueError(f"Archived numeric metric differs: {path}")
            differences.append(
                {
                    "path": path,
                    "recomputed": left,
                    "recorded": right,
                    "absolute_difference": error,
                    "ulps": error / unit,
                }
            )
        elif type(right) in (int, bool, str, type(None)):
            if left != right:
                raise ValueError(f"Archived metric value differs: {path}")
        else:
            raise ValueError(f"Unsupported archived metric type: {path}")

    visit(actual, recorded, "$")
    return differences


def _recomputed_report(directory, plan):
    bank, _, _ = legacy.inputs()
    forced = [
        legacy.read_document(directory / "forced" / (job["job_id"] + ".json"))
        for job in plan["forced"]
    ]
    prefixes = [
        legacy.read_document(directory / "prefix" / (prefix["prefix_id"] + ".json"))
        for prefix in plan["prefixes"]
    ]
    return legacy.analyse(plan, bank, forced, prefixes)


def replay_archive(output, *, tokenizer=None, context_limit=131072):
    """Validate an archive without fitting, inference, mutation or global patches."""
    directory = Path(output)
    before = _snapshot(directory)
    identity = _identity(before)
    if (
        any(entry[0] == identity[0] for entry in TRUSTED_ARCHIVES)
        and identity not in TRUSTED_ARCHIVES
    ):
        raise ValueError("Registered archived report or seal bytes differ")
    differences = []
    mode = "exact_original_validator"
    try:
        result = legacy.replay_run(directory, tokenizer=tokenizer, context_limit=context_limit)
    except ValueError as error:
        if str(error) != LATE_REPORT_ERROR:
            raise
        # The frozen validator reaches this exception only after validating all
        # source, record, mask and vector evidence. Do not accept changed bytes
        # while reconstructing the late numeric report comparison.
        _unchanged(directory, before)
        if identity not in TRUSTED_ARCHIVES:
            raise ValueError("Numeric compatibility requires a registered archive") from error
        plan = legacy.verify(directory)
        differences = compare_reports(
            _recomputed_report(directory, plan),
            legacy.read_document(directory / "report.json"),
        )
        legacy.verify(directory)
        result = {
            "status": "passed",
            "forced_records": len(plan["forced"]),
            "prefix_records": len(plan["prefixes"]),
            "model_calls": 0,
            "native_tokenizer_checked": tokenizer is not None,
            "main_study_authorized": False,
        }
        mode = "ulp_compatible_numeric_replay"
    _unchanged(directory, before)
    return {
        **result,
        "schema": "archived_matched_replay_receipt_v1",
        "mode": mode,
        "python": platform.python_version(),
        "artifact_hashes_exact": True,
        "archive_identity": dict(
            zip(("plan_sha256", "report_sha256", "seal_sha256"), identity, strict=True)
        ),
        "numeric_policy": {
            "field": "mean_difference",
            "maximum_ulps": MAX_MEAN_ULPS,
            "all_other_fields_exact": True,
        },
        "differing_float_leaves": differences,
        "limits": "Runtime-portable reader only. Original producer, recorded report and artifacts are unchanged. No semantic labels, metric counts or qualification gates are altered.",
    }
