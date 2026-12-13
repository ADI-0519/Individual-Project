"""Export a portable metric-replay bundle after both native development audits.

Does not run models or the native auditor. Only completed, audited report
exports are packaged. Hidden features and native journals remain external.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def _replay_module():
    path = Path(__file__).with_name("replay_behavior_qualification.py")
    spec = importlib.util.spec_from_file_location("_behavior_replay_export_support", path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module, path


def _source_snapshot(relative, expected, protocols):
    snapshots = []
    for path in protocols:
        snapshot = (
            path.parent / "source_snapshots" / (expected + "_" + Path(relative).name + ".txt")
        )
        if snapshot.is_file():
            require(digest(snapshot) == expected, "Changed prepared source snapshot: " + relative)
            snapshots.append(snapshot.read_bytes())
    if snapshots:
        require(all(data == snapshots[0] for data in snapshots), "Both source snapshots differ")
        return snapshots[0]
    current = ROOT / relative
    require(
        current.is_file() and digest(current) == expected,
        "Frozen source unavailable or changed: " + relative,
    )
    return current.read_bytes()


def export(report, campaign, seal, output, *, allow_test_fixture=False):
    """Create a new exact-byte bundle; never inspect an incomplete run's results."""
    report, campaign, seal, output = (Path(p).resolve() for p in (report, campaign, seal, output))
    require(
        not output.exists()
        and all(
            not output.is_relative_to(p) and not p.is_relative_to(output)
            for p in (report, campaign)
        ),
        "Use a fresh export directory outside campaign and report",
    )
    replay, entrypoint = _replay_module()
    runs = {}
    # All completion gates precede any report output or raw generation reads.
    for model in replay.MODELS:
        path = campaign / model / "manifest.json"
        run = read_json(path)
        require(
            run.get("schema") == "behavior-qualification-run-manifest-v2"
            and run.get("status") == "complete"
            and run.get("model_key") == model
            and run.get("development_only") is True
            and type(run.get("test_fixture")) is bool
            and (not run["test_fixture"] or allow_test_fixture),
            "Both complete real development runs are required",
        )
        require(
            run.get("completed_rows")
            == run.get("planned_rows")
            == run.get("cohort_prefills")
            == run.get("cohort_generations")
            == 512
            and run.get("classifier_fits") == 0
            and run.get("excluded_engineering_prefills") == 1,
            "Both complete finite call inventories are required",
        )
        runs[model] = run
    require(
        runs["llama"]["test_fixture"] is runs["qwen"]["test_fixture"],
        "Both run fixture identities must match",
    )
    sealed = read_json(seal)
    require(
        sealed.get("schema") == "behavior-qualification-execution-seal-v2"
        and sealed.get("development_only") is True
        and sealed.get("human_review_complete") is False
        and set(sealed.get("models", {})) == set(replay.MODELS),
        "A both-model native execution seal is required",
    )
    protocol_paths, protocols = [], {}
    for model, run in runs.items():
        protocol_path = Path(run["protocol_path"])
        require(
            protocol_path.is_absolute()
            and digest(protocol_path)
            == run.get("protocol_sha256")
            == sealed["models"][model].get("protocol_sha256")
            and digest(seal) == run.get("seal_sha256"),
            "Changed native protocol or execution seal",
        )
        protocol = read_json(protocol_path)
        require(
            protocol.get("model_key") == model
            and protocol.get("development_only") is True
            and protocol.get("test_fixture") is run["test_fixture"]
            and protocol.get("source_sha256")
            == run.get("source_sha256")
            == sealed.get("source_sha256"),
            "Native source/model bindings differ",
        )
        protocol_paths.append(protocol_path)
        protocols[model] = protocol
    audit_path = report / "audit_receipt.json"
    audit = read_json(audit_path)
    require(
        audit.get("schema") == "behavior-qualification-independent-core-audit-v2"
        and audit.get("status") == "pass"
        and audit.get("development_only") is True
        and audit.get("human_review_complete") is False
        and audit.get("core_metric_fields_compared") == 496,
        "A passing complete native report audit is required",
    )
    require(
        isinstance(audit.get("models"), list)
        and len(audit["models"]) == 2
        and {m.get("model_key") for m in audit["models"]} == set(replay.MODELS),
        "Native report audit must cover both models",
    )
    output_names = {"summary.json", "llama_raw_rows.json.gz", "qwen_raw_rows.json.gz"}
    require(
        set(audit.get("outputs_sha256", {})) == output_names, "Wrong native report output inventory"
    )
    for name, sha in audit["outputs_sha256"].items():
        require(digest(report / name) == sha, "Changed audited report output: " + name)
    by_model = {m["model_key"]: m for m in audit["models"]}
    for model, run in runs.items():
        checked = by_model[model]
        require(
            checked.get("manifest_sha256") == digest(campaign / model / "manifest.json")
            and checked.get("rows_sha256") == run.get("rows_sha256")
            and checked.get("raw_generations_checked") == 512
            and checked.get("margin_values_checked") == 8192,
            "Native audit covers another completed run",
        )
    freeze_path = campaign / "source_commit.txt"
    freeze = freeze_path.read_text(encoding="utf-8").strip()
    require(re.fullmatch(r"[0-9a-f]{40}", freeze) is not None, "Missing exact frozen source commit")
    code = {}
    code_hashes = {}
    for filename, relative in replay.CODE_PATHS.items():
        expected = sealed.get("source_sha256", {}).get(relative)
        require(
            isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
            "Frozen replay helper absent from source closure",
        )
        require(
            all(p["source_sha256"].get(relative) == expected for p in protocols.values()),
            "Model source snapshots differ",
        )
        code[filename] = _source_snapshot(relative, expected, protocol_paths)
        code_hashes[filename] = expected
    output.mkdir(parents=True, exist_ok=False)
    try:
        payloads = {
            "replay_behavior_qualification.py": entrypoint.read_bytes(),
            "data/llama_raw_rows.json.gz": (report / "llama_raw_rows.json.gz").read_bytes(),
            "data/qwen_raw_rows.json.gz": (report / "qwen_raw_rows.json.gz").read_bytes(),
            "expected/summary.json": (report / "summary.json").read_bytes(),
            "evidence/native_audit_receipt.json": audit_path.read_bytes(),
            "evidence/execution_seal.json": seal.read_bytes(),
            "evidence/llama_manifest.json": (campaign / "llama/manifest.json").read_bytes(),
            "evidence/qwen_manifest.json": (campaign / "qwen/manifest.json").read_bytes(),
            "evidence/source_commit.txt": freeze_path.read_bytes(),
            **{"code/" + name: data for name, data in code.items()},
        }
        readme = (
            "# Portable behavior development metric replay\n\n"
            "Requires Python 3.11+ and its standard library only. From any working directory:\n\n"
            "```text\npython replay_behavior_qualification.py --bundle . --output ../new-replay-receipt.json\n```\n\n"
            + replay.SCOPE
            + "\n\n"
            "Both exact raw-row exports contain all 1,024 retained generations, stored token IDs, "
            "finish reasons, elapsed costs and four-arm factor scores. Their complete metrics "
            "and selection are reconstructed before expected summary numbers are parsed. "
            "The native audit required original complete journals and fitted instruments; this "
            "bundle retains its receipt and does not repeat that native feature-map audit. "
            "Native absolute paths are provenance strings, never replay inputs. No model weights, "
            "hidden features or fitted coefficients are included. A development failure stays a "
            "failure; even success does not authorize a fresh main study.\n"
        )
        payloads["README.md"] = readme.encode("utf-8")
        require(set(payloads) == replay.MEMBERS, "Internal export member inventory differs")
        for name, data in payloads.items():
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
        manifest = {
            "schema": replay.SCHEMA,
            "created_at": datetime.now(UTC).isoformat(),
            "scope": replay.SCOPE,
            "development_only": True,
            "test_fixture": runs["llama"]["test_fixture"],
            "freeze_commit": freeze,
            "new_model_calls": 0,
            "classifier_fits": 0,
            "inventory": replay.INVENTORY,
            "audited_code_sha256": code_hashes,
            "members": {
                name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                for name, data in sorted(payloads.items())
            },
        }
        with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        replay.verify_bundle(output, allow_test_fixture=allow_test_fixture)
    except BaseException as error:
        with (output / "export_failure.json").open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "status": "failed_preserved",
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
                stream,
                indent=2,
                allow_nan=False,
            )
        raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "campaign", "seal", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    manifest = export(args.report, args.campaign, args.seal, args.output)
    print(
        json.dumps(
            {"status": "complete", "bundle": str(args.output), "members": len(manifest["members"])}
        )
    )


if __name__ == "__main__":
    main()
