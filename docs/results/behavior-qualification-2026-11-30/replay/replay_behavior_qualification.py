"""Portable saved-row/score replay of finite behavior development qualification.

Standard-library only. Reuses exact frozen policy and independent core-helper
snapshots. Never follows recorded native paths, loads model packages, reads
activation vectors or reconstructs frozen-map margins from hidden features.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import importlib.util
import json
import math
import platform
import re
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

SCHEMA = "behavior-qualification-saved-score-replay-bundle-v2"
MODELS = ("llama", "qwen")
ARMS = ("A512", "Mixed512", "Ahalf256", "Offset")
HELPERS = {"check", "answer", "fold", "metric", "verify_metrics"}
CODE_PATHS = {
    "behavior_qualification.py": "src/latent_probes/behavior_qualification.py",
    "report_behavior_qualification.py": "scripts/report_behavior_qualification.py",
}
MEMBERS = {
    "replay_behavior_qualification.py",
    "README.md",
    "code/behavior_qualification.py",
    "code/report_behavior_qualification.py",
    "data/llama_raw_rows.json.gz",
    "data/qwen_raw_rows.json.gz",
    "expected/summary.json",
    "evidence/native_audit_receipt.json",
    "evidence/execution_seal.json",
    "evidence/llama_manifest.json",
    "evidence/qwen_manifest.json",
    "evidence/source_commit.txt",
}
SCOPE = (
    "Saved-row/score metric replay using exact frozen policy and independently "
    "authored native core-audit helper snapshots; not a new independent audit, "
    "native journal verification, tokenizer replay, hidden-feature reconstruction "
    "or model inference. Exposed old A/B development only."
)
INVENTORY = {
    "models": ["llama", "qwen"],
    "candidates": ["T0", "T1"],
    "rows": 1024,
    "rows_per_model": 512,
    "rows_per_model_candidate": 256,
    "rows_per_model_candidate_renderer": 128,
    "rows_per_model_candidate_renderer_stratum": 64,
    "saved_factor_margins": 16384,
    "saved_factor_verdicts": 4096,
    "independent_core_metric_fields": 496,
}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def canonical(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def read_json(path):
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
        and relative.as_posix() == name
        and all(part not in ("", ".", "..") for part in relative.parts),
        "Unsafe bundle member",
    )
    path = bundle / name
    for parent in (path, *path.parents):
        if parent == bundle.parent:
            break
        require(not parent.is_symlink(), "Symlink bundle members are not allowed")
    resolved = path.resolve()
    require(resolved.is_relative_to(bundle), "Bundle member escapes its root")
    return resolved


def _native_evidence(bundle, manifest):
    """Check retained receipts without dereferencing any native metadata path."""
    audit = read_json(bundle / "evidence/native_audit_receipt.json")
    seal = read_json(bundle / "evidence/execution_seal.json")
    require(
        audit.get("schema") == "behavior-qualification-independent-core-audit-v2"
        and audit.get("status") == "pass"
        and audit.get("development_only") is True
        and audit.get("human_review_complete") is False
        and audit.get("core_metric_fields_compared") == 496,
        "A passing complete native core audit is required",
    )
    require(
        seal.get("schema") == "behavior-qualification-execution-seal-v2"
        and seal.get("development_only") is True
        and seal.get("human_review_complete") is False
        and set(seal.get("models", {})) == set(MODELS),
        "Wrong both-model execution seal",
    )
    expected_outputs = {
        "summary.json": digest(bundle / "expected/summary.json"),
        **{
            m + "_raw_rows.json.gz": digest(bundle / "data" / (m + "_raw_rows.json.gz"))
            for m in MODELS
        },
    }
    require(audit.get("outputs_sha256") == expected_outputs, "Native report output bindings differ")
    require(
        isinstance(audit.get("models"), list)
        and len(audit["models"]) == 2
        and {m.get("model_key") for m in audit["models"]} == set(MODELS),
        "Native audit must cover both checkpoints exactly once",
    )
    audits = {entry["model_key"]: entry for entry in audit["models"]}
    for model in MODELS:
        path = bundle / "evidence" / (model + "_manifest.json")
        run = read_json(path)
        require(
            run.get("schema") == "behavior-qualification-run-manifest-v2"
            and run.get("status") == "complete"
            and run.get("model_key") == model
            and run.get("development_only") is True
            and type(run.get("test_fixture")) is bool
            and run["test_fixture"] is manifest["test_fixture"],
            "Wrong completed native run identity",
        )
        require(
            run.get("completed_rows")
            == run.get("planned_rows")
            == run.get("cohort_prefills")
            == run.get("cohort_generations")
            == 512
            and run.get("classifier_fits") == 0
            and run.get("excluded_engineering_prefills") == 1,
            "Wrong complete native call inventory",
        )
        entry = audits[model]
        require(
            entry.get("manifest_sha256") == digest(path)
            and entry.get("rows_sha256") == run.get("rows_sha256")
            and entry.get("raw_generations_checked") == 512
            and entry.get("margin_values_checked") == 8192
            and type(entry.get("maximum_margin_difference")) in (int, float)
            and math.isfinite(entry["maximum_margin_difference"])
            and 0 <= entry["maximum_margin_difference"] <= 1e-10,
            "Native margin/journal audit binding differs",
        )
        require(
            run.get("seal_sha256") == digest(bundle / "evidence/execution_seal.json")
            and run.get("protocol_sha256") == seal["models"][model].get("protocol_sha256")
            and run.get("source_sha256") == seal.get("source_sha256"),
            "Native prepared source/seal binding differs",
        )
    for filename, relative in CODE_PATHS.items():
        expected = manifest["audited_code_sha256"].get(filename)
        require(
            expected
            == seal.get("source_sha256", {}).get(relative)
            == digest(bundle / "code" / filename),
            "Frozen helper snapshot differs from execution seal",
        )
    freeze = (bundle / "evidence/source_commit.txt").read_text(encoding="utf-8").strip()
    require(
        re.fullmatch(r"[0-9a-f]{40}", freeze) is not None
        and freeze == manifest.get("freeze_commit"),
        "Wrong frozen source commit identity",
    )


def verify_bundle(bundle, *, allow_test_fixture=False):
    bundle = Path(bundle).resolve()
    manifest = read_json(bundle / "manifest.json")
    require(
        manifest.get("schema") == SCHEMA
        and manifest.get("scope") == SCOPE
        and manifest.get("development_only") is True
        and type(manifest.get("test_fixture")) is bool
        and (not manifest["test_fixture"] or allow_test_fixture),
        "Public replay rejects fixture or wrong bundle role/schema",
    )
    require(
        manifest.get("new_model_calls") == manifest.get("classifier_fits") == 0
        and manifest.get("inventory") == INVENTORY,
        "Wrong replay scope or finite inventory",
    )
    require(
        set(manifest.get("audited_code_sha256", {})) == set(CODE_PATHS),
        "Wrong frozen helper inventory",
    )
    require(
        isinstance(manifest.get("members"), dict) and set(manifest["members"]) == MEMBERS,
        "Missing or unknown bundle member inventory",
    )
    for name, receipt in manifest["members"].items():
        path = member(bundle, name)
        require(
            isinstance(receipt, dict)
            and set(receipt) == {"bytes", "sha256"}
            and type(receipt["bytes"]) is int
            and receipt["bytes"] >= 0
            and path.is_file()
            and path.stat().st_size == receipt["bytes"]
            and digest(path) == receipt["sha256"],
            "Changed bundle member: " + name,
        )
    actual_files = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    require(actual_files == MEMBERS | {"manifest.json"}, "Unexpected or missing bundle files")
    require(
        not any(p.is_symlink() for p in bundle.rglob("*")),
        "Symlinks are not allowed in a replay bundle",
    )
    _native_evidence(bundle, manifest)
    return bundle, manifest


def load_policy(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    allowed = {"__future__", "copy", "math", "re", "collections", "itertools"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            require(
                all(alias.name.split(".")[0] in allowed for alias in node.names),
                "Frozen policy has a nonportable import",
            )
        elif isinstance(node, ast.ImportFrom):
            require(
                node.level == 0 and node.module and node.module.split(".")[0] in allowed,
                "Frozen policy has a nonportable import",
            )
    name = "_behavior_policy_replay_" + digest(path)[:16]
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = previous


def load_independent_helpers(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    definitions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in HELPERS
    ]
    require(
        len(definitions) == len(HELPERS)
        and {node.name for node in definitions} == HELPERS
        and all(not node.decorator_list for node in definitions),
        "Frozen independent helper inventory differs",
    )
    arms = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "ARMS" for target in node.targets)
    ]
    require(
        len(arms) == 1 and ast.literal_eval(arms[0].value) == ARMS, "Frozen arm declaration differs"
    )
    # No native-loader imports or top-level statements are executed.
    namespace = {"re": re, "defaultdict": defaultdict, "ARMS": ARMS}
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return {name: namespace[name] for name in HELPERS}


def load_rows(bundle, model, helpers):
    payload = read_json(bundle / "data" / (model + "_raw_rows.json.gz"))
    require(
        isinstance(payload, dict)
        and set(payload) == {"development_only", "model_key", "rows"}
        and payload["development_only"] is True
        and payload["model_key"] == model
        and isinstance(payload["rows"], list)
        and len(payload["rows"]) == 512,
        "Wrong exported raw-row identity",
    )
    rows, attempts = payload["rows"], set()
    for row in rows:
        require(
            row.get("model_key") == model
            and row.get("candidate") in ("T0", "T1")
            and isinstance(row.get("row_id"), str)
            and row["row_id"],
            "Wrong exported candidate/model identity",
        )
        attempt = row.get("attempt_id")
        require(
            attempt == row["candidate"] + "__" + row["row_id"] and attempt not in attempts,
            "Wrong or repeated exported attempt identity",
        )
        attempts.add(attempt)
        require(
            not {"features", "activations", "coefficients"}.intersection(row),
            "Hidden features or coefficients are not portable score records",
        )
        generation = row.get("generation", {})
        generated, eos = generation.get("generated_token_ids"), row.get("eos_token_ids")
        require(
            isinstance(generated, list)
            and 0 < len(generated) <= 512
            and all(type(v) is int and v >= 0 for v in generated)
            and isinstance(eos, list)
            and eos
            and all(type(v) is int and v >= 0 for v in eos),
            "Wrong exported generation budget/EOS inventory",
        )
        reason = "eos" if generated[-1] in eos else "length"
        require(
            generation.get("finish_reason") == reason,
            "Exported terminal token and finish reason differ",
        )
        require(
            generation.get("text") == row.get("raw_response")
            and generation.get("prompt_token_ids") == row.get("prompt_token_ids")
            and isinstance(row.get("prompt_token_ids"), list)
            and row["prompt_token_ids"]
            and all(type(v) is int and v >= 0 for v in row["prompt_token_ids"]),
            "Exported raw text or measured/generation prefix differs",
        )
        require(
            row.get("prompt_token_ids_sha256") == canonical(row["prompt_token_ids"]),
            "Exported prefix token hash differs",
        )
        predicted = helpers["answer"](row["raw_response"], reason)
        parsed = row.get("parsed")
        require(
            isinstance(parsed, dict)
            and set(parsed) == {"valid", "verdict", "invalid_reason"}
            and type(parsed["valid"]) is bool
            and parsed["valid"] == (predicted is not None)
            and type(parsed["verdict"]) is type(predicted)
            and parsed["verdict"] == predicted,
            "Independent raw answer reparse differs",
        )
        latent = row.get("latent")
        require(
            isinstance(latent, dict) and set(latent) == set(ARMS),
            "Wrong exported frozen arm inventory",
        )
        for arm in ARMS:
            saved = latent[arm]
            values, bits = saved.get("factor_margins"), saved.get("factor_predictions")
            require(
                isinstance(values, list)
                and len(values) == 4
                and all(type(v) in (int, float) and math.isfinite(v) for v in values)
                and isinstance(bits, list)
                and len(bits) == 4
                and all(
                    type(b) is int and b in (0, 1) and b == int(v > 0)
                    for b, v in zip(bits, values, strict=True)
                ),
                "Saved factor margins and strict-zero bits differ",
            )
            require(
                type(saved.get("verdict")) is int and saved["verdict"] == helpers["fold"](bits),
                "Saved factor fold differs",
            )
    require(
        Counter(row["candidate"] for row in rows) == {"T0": 256, "T1": 256},
        "Incomplete candidate census",
    )
    return rows


def compare_tree(expected, actual, path="summary", counts=None):
    counts = (
        counts
        if counts is not None
        else {"exact": 0, "numeric": 0, "maximum_absolute_difference": 0.0}
    )
    if isinstance(expected, dict):
        require(
            isinstance(actual, dict) and set(expected) == set(actual),
            "Summary key inventory differs at " + path,
        )
        for key, value in expected.items():
            compare_tree(value, actual[key], path + "/" + key, counts)
    elif isinstance(expected, list):
        require(
            isinstance(actual, list) and len(expected) == len(actual),
            "Summary list differs at " + path,
        )
        for index, value in enumerate(expected):
            compare_tree(value, actual[index], path + "/" + str(index), counts)
    elif type(expected) is float:
        require(
            type(actual) in (int, float)
            and math.isfinite(actual)
            and abs(expected - actual) <= 1e-9,
            "Summary numeric value differs at " + path,
        )
        counts["numeric"] += 1
        counts["maximum_absolute_difference"] = max(
            counts["maximum_absolute_difference"], abs(expected - actual)
        )
    else:
        require(
            type(actual) is type(expected) and actual == expected,
            "Summary exact value differs at " + path,
        )
        counts["exact"] += 1
    return counts


def replay(bundle, output, *, allow_test_fixture=False):
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    require(
        not output.exists() and not output.is_relative_to(bundle),
        "Use a fresh replay receipt outside the immutable bundle",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "behavior-qualification-saved-score-replay-receipt-v2",
        "status": "reconstructing",
        "created_at": datetime.now(UTC).isoformat(),
        "scope": SCOPE,
        "new_model_calls": 0,
        "classifier_fits": 0,
        "native_feature_map_reconstructed": False,
        "native_journals_reverified": False,
        "tokenizer_used": False,
        "expected_summary_parsed_after_all_reconstructions": False,
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        try:
            bundle, manifest = verify_bundle(bundle, allow_test_fixture=allow_test_fixture)
            policy = load_policy(bundle / "code/behavior_qualification.py")
            helpers = load_independent_helpers(bundle / "code/report_behavior_qualification.py")
            rows = []
            for model in MODELS:
                rows.extend(load_rows(bundle, model, helpers))
            reconstructed = policy.summarize(rows)
            fields = helpers["verify_metrics"](rows, reconstructed)
            require(fields == 496, "Wrong independent core/global comparison census")
            reconstructed_sha = canonical(reconstructed)
            # Expected scientific result numbers are first parsed here, after
            # every raw row, source score and global candidate is reconstructed.
            expected = read_json(bundle / "expected/summary.json")
            comparisons = compare_tree(reconstructed, expected)
            verify_bundle(bundle, allow_test_fixture=allow_test_fixture)
            receipt.update(
                status="pass",
                finished_at=datetime.now(UTC).isoformat(),
                test_fixture=manifest["test_fixture"],
                development_only=True,
                bundle_manifest_sha256=digest(bundle / "manifest.json"),
                freeze_commit=manifest["freeze_commit"],
                rows_reparsed=len(rows),
                saved_factor_margin_sign_decisions_checked=16384,
                saved_factor_verdicts_checked=4096,
                independent_core_metric_fields_compared=fields,
                summary_comparisons=comparisons,
                reconstructed_summary_sha256=reconstructed_sha,
                expected_summary_parsed_after_all_reconstructions=True,
                selected_candidate=reconstructed["selected_candidate"],
                development_qualified=reconstructed["development_qualified"],
                eligible_to_prepare_fresh_qualification=reconstructed[
                    "eligible_to_prepare_fresh_qualification"
                ],
                fresh_main_permitted=False,
                fresh_main_results_available=False,
                python=platform.python_version(),
            )
        except BaseException as error:
            receipt.update(
                status="failed_preserved", error_type=type(error).__name__, error=str(error)
            )
            json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            raise
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.bundle, args.output)
    print(json.dumps({"status": result["status"], "receipt": str(args.output)}))


if __name__ == "__main__":
    main()
