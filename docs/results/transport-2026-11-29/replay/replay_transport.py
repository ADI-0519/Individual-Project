"""Portable saved-score metric replay. Requires Python 3.11+ and NumPy only.

This reuses exact snapshots of the previously independent auditors. It is not a
new independent audit, an activation reconstruction, or model-weight replay.
No native paths, model packages, fitted coefficients or tokenizer are needed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import numpy as np

SCHEMA = "transport-saved-score-replay-bundle-v1"
MODELS = ("llama", "qwen")
ARMS = ("A512", "Mixed512", "Ahalf256", "Offset_AB_only")
ROW_FIELDS = {
    "row_id",
    "group_id",
    "partition",
    "split",
    "renderer",
    "condition",
    "state",
    "gold",
    "output_logits",
}
OUTPUT_FIELDS = {"argmax_token_id", "argmax_tie_count", "yes_logprob", "no_logprob", "yes_minus_no"}
RAW_FIELDS = {
    "row_id",
    "group_id",
    "renderer",
    "condition",
    "state",
    "gold",
    "candidate",
    "journal_id",
    "raw_response",
    "finish_reason",
    "generated_token_count",
    "max_new_tokens",
}
SCOPE = "Saved-score metric replay using exact previously audited helper snapshots; no model calls, fits, tokenizer, hidden vectors, frozen-map reconstruction or new independent audit."


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith(".gz") else data)


def member(bundle, name):
    require(
        isinstance(name, str) and bool(name) and "\\" not in name and ":" not in name,
        "Unsafe bundle member",
    )
    relative = PurePosixPath(name)
    require(
        not relative.is_absolute()
        and all(part not in ("", ".", "..") for part in relative.parts)
        and relative.as_posix() == name,
        "Unsafe bundle member",
    )
    path = (bundle / name).resolve()
    require(
        path.is_relative_to(bundle) and not (bundle / name).is_symlink(),
        "Bundle member escapes its root",
    )
    return path


def verify_bundle(bundle, *, allow_test_fixture=False):
    bundle = Path(bundle).resolve()
    manifest = read(bundle / "manifest.json")
    require(
        manifest.get("schema") == SCHEMA
        and type(manifest.get("test_fixture")) is bool
        and (manifest["test_fixture"] is False or allow_test_fixture),
        "Public replay rejects fixture or wrong bundle schema",
    )
    require(
        manifest.get("scope") == SCOPE
        and manifest.get("new_model_calls") == manifest.get("classifier_fits") == 0,
        "Wrong replay scope",
    )
    members = manifest.get("members")
    require(isinstance(members, dict) and members, "Missing bundle inventory")
    for name, receipt in members.items():
        path = member(bundle, name)
        require(
            path.is_file()
            and path.stat().st_size == receipt["bytes"]
            and digest(path) == receipt["sha256"],
            "Changed bundle member: " + name,
        )
    require(
        {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
        == {*members, "manifest.json"},
        "Unexpected or missing bundle files",
    )
    for source in ("audit_transport.py", "audit_transport_prose.py"):
        require(
            digest(bundle / "code" / source) == manifest["audited_code_sha256"][source],
            "Audited helper snapshot changed",
        )
    return bundle, manifest


def load_code(path, label):
    name = "_transport_replay_" + label + "_" + digest(path)[:16]
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = previous


def safe_scores(path, rows):
    expected = {"row_ids"} | {
        arm + "__" + field
        for arm in ARMS
        for field in ("indices", "factor_margins", "factor_predictions", "verdicts")
    }
    with np.load(path, allow_pickle=False) as archive:
        require(
            set(archive.files) == expected, "Only declared derived score arrays may be replayed"
        )
        arrays = {name: archive[name].copy() for name in archive.files}
    require(
        arrays["row_ids"].dtype.kind in "US"
        and arrays["row_ids"].tolist() == [row["row_id"] for row in rows],
        "Saved-score row identities differ",
    )
    for arm in ARMS:
        indices = arrays[arm + "__indices"]
        wanted = [
            i
            for i, row in enumerate(rows)
            if arm != "Offset_AB_only" or row["renderer"] in ("A", "B")
        ]
        require(
            indices.dtype.kind in "iu"
            and indices.shape == (len(wanted),)
            and indices.tolist() == wanted,
            "Saved-score arm index inventory differs",
        )
        margins, bits, verdicts = (
            arrays[arm + "__" + field]
            for field in ("factor_margins", "factor_predictions", "verdicts")
        )
        require(
            margins.dtype == np.float64
            and margins.shape == (len(wanted), 4)
            and np.isfinite(margins).all(),
            "Expected four finite factor margins; hidden vectors are forbidden",
        )
        calculated = (margins > 0).astype(np.int64)
        require(
            bits.dtype.kind in "iu"
            and bits.shape == calculated.shape
            and np.array_equal(bits, calculated),
            "Saved factor decisions differ from strict-zero margins",
        )
        folded = np.where(
            calculated[:, 3] == 1,
            1 - calculated[:, 1],
            np.where(calculated[:, 2] == 1, calculated[:, 1], calculated[:, 0]),
        )
        require(
            verdicts.dtype.kind in "iu"
            and verdicts.shape == (len(wanted),)
            and np.array_equal(verdicts, folded),
            "Saved verdict differs from the supplied fold",
        )
    return arrays


def safe_rows(payload):
    require(
        isinstance(payload, dict)
        and set(payload) == {"rows", "answer_token_ids"}
        and isinstance(payload["rows"], list)
        and payload["rows"],
        "Wrong projected row payload",
    )
    for row in payload["rows"]:
        require(
            set(row) == ROW_FIELDS
            and isinstance(row["row_id"], str)
            and len(row["row_id"]) <= 256
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", row["row_id"]),
            "Unexpected projected row fields or unsafe identity",
        )
        require(
            set(row["output_logits"]) == OUTPUT_FIELDS
            and all(
                type(value) in (int, float) and np.isfinite(value)
                for value in row["output_logits"].values()
            ),
            "Projected first-token metadata must contain finite scalars only",
        )
        safe_state(row)
    tokens = payload["answer_token_ids"]
    require(
        isinstance(tokens, dict)
        and set(tokens) == {"YES", "NO"}
        and all(type(value) is int and value >= 0 for value in tokens.values())
        and tokens["YES"] != tokens["NO"],
        "Wrong candidate token identities",
    )
    return payload["rows"], payload["answer_token_ids"]


def safe_state(row):
    state = row.get("state")
    require(isinstance(state, dict), "Missing projected formal state")
    fields = {"group_id", "mechanism", "world", "name_map"} | (
        {"asserted"}
        if row.get("condition") == "asserted"
        else {"initial", "update", "first_receipt", "receipt"}
    )
    require(
        set(state) == fields
        and state["group_id"] == row["group_id"]
        and isinstance(state["group_id"], str)
        and state["mechanism"] in {"asserted", "message", "correction"},
        "Unexpected nested formal-state fields",
    )
    for field in fields - {"group_id", "mechanism"}:
        require(
            (field == "first_receipt" and state["mechanism"] == "message" and state[field] is None)
            or (type(state[field]) is int and state[field] in (0, 1)),
            "Projected formal-state values must be bits, never vectors",
        )
    require(type(row["gold"]) is int and row["gold"] in (0, 1), "Projected target must be binary")


def recovered_raw(payload, auditor, phase):
    require(isinstance(payload, list) and payload, "Missing projected raw prose records")
    result = []
    for row in payload:
        require(
            isinstance(row, dict)
            and set(row) == RAW_FIELDS
            and row["candidate"] in auditor.CAPS
            and type(row["generated_token_count"]) is int
            and 0 < row["generated_token_count"] <= auditor.CAPS[row["candidate"]]
            and row["max_new_tokens"] == auditor.CAPS[row["candidate"]],
            "Raw prose projection or token budget differs",
        )
        safe_state(row)
        parsed = auditor.reparse(row["raw_response"], row["candidate"], row["finish_reason"])
        result.append({**row, "parsed": parsed})
    auditor.validate_roster(result, phase)
    return result


def reconstruct(bundle, manifest):
    """Reconstruct all scopes before parsing any expected numeric result JSON."""
    latent_auditor = load_code(bundle / "code/audit_transport.py", "latent")
    prose_auditor = load_code(bundle / "code/audit_transport_prose.py", "prose")
    reconstructed, latent = {}, {}
    for key in MODELS:
        rows, tokens = safe_rows(read(bundle / "data" / key / "rows.json.gz"))
        latent_auditor.validate_rows(rows)
        arrays = safe_scores(bundle / "data" / key / "predictions.npz", rows)
        with np.load(bundle / "data" / key / "output.npz", allow_pickle=False) as archive:
            require(
                set(archive.files) == {"output_margins", "strict_first_token_correct"},
                "Only output scores and strict decisions may be replayed",
            )
            output, strict = (
                archive["output_margins"].copy(),
                archive["strict_first_token_correct"].copy(),
            )
        require(
            output.dtype == np.float64
            and output.shape == (len(rows),)
            and np.isfinite(output).all()
            and strict.dtype == bool
            and strict.shape == (len(rows),),
            "Invalid same-forward output arrays",
        )
        require(
            np.array_equal(output, [row["output_logits"]["yes_minus_no"] for row in rows])
            and np.array_equal(
                strict,
                [
                    row["output_logits"]["argmax_token_id"]
                    == tokens["YES" if row["gold"] else "NO"]
                    for row in rows
                ],
            ),
            "Output score/strict decision differs from retained first-token metadata",
        )
        reconstructed[key] = latent_auditor.reconstruct_metrics(
            rows, arrays, output, strict, key, tokens
        )
        latent[key] = {
            "rows": rows,
            "row_ids": arrays["row_ids"].tolist(),
            "indices": arrays["Mixed512__indices"],
            "predictions": arrays["Mixed512__verdicts"],
        }
    old = recovered_raw(
        read(bundle / "data/prose/qualification.json.gz"), prose_auditor, "old_AB_qualification"
    )
    metrics = {
        candidate: prose_auditor.qualification_metrics(
            [r for r in old if r["candidate"] == candidate]
        )
        for candidate in prose_auditor.CAPS
    }
    winner = prose_auditor.choose(metrics)
    qualification = {
        "selected_candidate": winner,
        "qualified": metrics[winner]["passed_gate"],
        "metrics": metrics,
    }
    fresh = recovered_raw(read(bundle / "data/prose/fresh.json.gz"), prose_auditor, "fresh_BC_hard")
    require(
        all(row["candidate"] == winner for row in fresh),
        "Fresh candidate differs from replayed finite selection",
    )
    result = prose_auditor.reconstruct(fresh, latent)
    result["qualification"] = {
        "selected_candidate": winner,
        "qualified": metrics[winner]["passed_gate"],
        "qualification_result_sha256": manifest["qualification_result_sha256"],
        "qualification_metrics": metrics,
        "scope": "Selected on old A/B only; unqualified results retained; one shared comparator",
    }
    reconstructed["prose"] = result
    reconstructed["qualification"] = qualification
    decisions = [{"journal_id": row["journal_id"], **row["parsed"]} for row in old + fresh]
    return reconstructed, decisions, latent_auditor, prose_auditor


def replay(bundle, output=None, *, allow_test_fixture=False):
    bundle, manifest = verify_bundle(bundle, allow_test_fixture=allow_test_fixture)
    if output is not None:
        output = Path(output).resolve()
        require(
            not output.exists() and not output.is_relative_to(bundle),
            "Replay receipt must be fresh and outside the bundle",
        )
    reconstructed, decisions, latent_auditor, prose_auditor = reconstruct(bundle, manifest)
    # Integrity hashes may read compressed bytes first. Every reconstruction
    # precedes the first parse of saved numeric result values.
    comparisons = {}
    for key in MODELS:
        saved = read(bundle / "expected" / (key + ".json.gz"))
        require(
            set(saved) == set(reconstructed[key]) | latent_auditor.RESULT_METADATA,
            "Saved latent metric inventory differs",
        )
        comparisons[key] = latent_auditor.compare_tree(
            reconstructed[key], {name: saved[name] for name in reconstructed[key]}
        )
    saved_prose = read(bundle / "expected/prose.json.gz")
    metadata = {"schema", "created_at", "research_status", "human_review_complete", "test_fixture"}
    require(
        set(saved_prose) == set(reconstructed["prose"]) | metadata,
        "Saved prose metric inventory differs",
    )
    comparisons["prose"] = prose_auditor.compare_tree(
        reconstructed["prose"], {name: saved_prose[name] for name in reconstructed["prose"]}
    )
    saved_qualification = read(bundle / "expected/qualification.json.gz")
    comparisons["qualification"] = prose_auditor.compare_tree(
        reconstructed["qualification"],
        {name: saved_qualification[name] for name in reconstructed["qualification"]},
    )
    comparisons["raw_parsed_decisions"] = prose_auditor.compare_tree(
        decisions, read(bundle / "expected/prose_parsed.json.gz")
    )
    verify_bundle(bundle, allow_test_fixture=allow_test_fixture)
    receipt = {
        "schema": "transport-saved-score-replay-receipt-v1",
        "status": "pass",
        "created_at": datetime.now(UTC).isoformat(),
        "scope": SCOPE,
        "test_fixture": manifest["test_fixture"],
        "bundle_manifest_sha256": digest(bundle / "manifest.json"),
        "model_calls": 0,
        "classifier_fits": 0,
        "expected_result_numbers_parsed_after_all_reconstructions": True,
        "comparisons": comparisons,
        "qualification": {
            name: reconstructed["qualification"][name]
            for name in ("selected_candidate", "qualified")
        },
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    if output is not None:
        with output.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = replay(args.bundle, args.output)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
