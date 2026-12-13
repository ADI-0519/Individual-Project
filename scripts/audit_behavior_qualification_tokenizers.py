"""Replay completed behavior-qualification tokens with offline native tokenizers.

This separate audit changes no parser, gate, score, fit or producer artifact.
Both complete runs and the existing independent core audit must pass first.
Only tokenizer/config assets are loaded; no model weights or GPU calls.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "llama": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
}


def check(value, reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def read(path, inputs, expected=None):
    path = Path(path).resolve()
    actual = digest(path)
    check(expected is None or actual == expected, "Changed bound input: " + str(path))
    inputs[str(path)] = actual
    return json.loads(path.read_text(encoding="utf-8"))


def bindings(values, root, inputs):
    check(isinstance(values, dict) and values, "Missing source/input closure")
    for name, expected in values.items():
        path = Path(name) if Path(name).is_absolute() else root / name
        path = path.resolve()
        actual = digest(path)
        check(actual == expected, "Changed source/input closure: " + str(path))
        inputs[str(path)] = actual


def integer_ids(value, label):
    check(
        isinstance(value, list) and value and all(type(i) is int and i >= 0 for i in value),
        "Invalid integer token IDs: " + label,
    )
    return value


def tokenizer_binding(tokenizer):
    check(tokenizer.is_fast and tokenizer.chat_template, "Need pinned fast native tokenizer")
    answers = {}
    for word in ("YES", "NO"):
        ids = integer_ids(tokenizer.encode(word, add_special_tokens=False), word)
        check(
            len(ids) == 1
            and tokenizer.decode(ids, skip_special_tokens=False) == word
            and ids[0] not in tokenizer.all_special_ids,
            "Changed bare answer-token identity",
        )
        answers[word] = ids[0]
    check(answers["YES"] != answers["NO"], "Answer-token collision")
    return {
        "class": type(tokenizer).__name__,
        "chat_template_sha256": canonical(tokenizer.chat_template),
        "backend_sha256": canonical(tokenizer.backend_tokenizer.to_str()),
        "vocab_sha256": canonical(tokenizer.get_vocab()),
        "special_token_ids": {"eos": tokenizer.eos_token_id, "pad": tokenizer.pad_token_id},
        "all_special_ids": list(tokenizer.all_special_ids),
        "answer_token_ids": answers,
    }


def load_offline(model_id, revision):
    """Tokenizers plus cached JSON only; neither network nor AutoModel APIs."""
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoTokenizer

    assets = {}
    config = None
    for name in ("tokenizer_config.json", "tokenizer.json", "generation_config.json"):
        path = try_to_load_from_cache(model_id, name, revision=revision)
        check(
            isinstance(path, str) and Path(path).is_file(), "Missing pinned cached asset: " + name
        )
        check(revision in Path(path).parts, "Cached asset does not identify the pinned revision")
        assets[str(Path(path).resolve())] = digest(path)
        # HF snapshot filenames normally symlink to blobs with opaque names.
        if name == "generation_config.json":
            config = json.loads(Path(path).read_text(encoding="utf-8"))
    check(isinstance(config, dict), "Missing pinned generation configuration")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=revision, local_files_only=True, trust_remote_code=False
    )
    return tokenizer, config, assets


def preflight(runs, report, inputs, root, allow_test_fixture):
    """Completion/audit gates finish before reading rows or loading tokenizers."""
    check(len(runs) == 2, "Require exactly two completed model runs")
    plans = {}
    for directory in runs:
        directory = Path(directory).resolve()
        manifest = read(directory / "manifest.json", inputs)
        key = manifest.get("model_key")
        check(key in MODELS and key not in plans, "Need distinct Llama/Qwen runs")
        check(
            manifest.get("schema") == "behavior-qualification-run-manifest-v2"
            and manifest.get("status") == "complete"
            and manifest.get("development_only") is True
            and manifest.get("human_review_complete") is False
            and type(manifest.get("test_fixture")) is bool
            and (not manifest["test_fixture"] or allow_test_fixture)
            and manifest.get("classifier_fits") == 0
            and manifest.get("completed_rows") == 512
            and manifest.get("cohort_prefills") == 512
            and manifest.get("cohort_generations") == 512,
            "Both runs must be complete real development inventories",
        )
        plans[key] = {"directory": directory, "manifest": manifest}
    check(set(plans) == set(MODELS), "Missing checkpoint")
    check(len({p["manifest"]["test_fixture"] for p in plans.values()}) == 1, "Fixture roles differ")
    report = Path(report).resolve()
    core = read(report / "audit_receipt.json", inputs)
    check(
        core.get("schema") == "behavior-qualification-independent-core-audit-v2"
        and core.get("status") == "pass"
        and core.get("development_only") is True
        and core.get("human_review_complete") is False,
        "Require completed independent core audit",
    )
    audited = core.get("models", [])
    check(
        len(audited) == 2 and {a.get("model_key") for a in audited} == set(MODELS),
        "Core audit checkpoint inventory differs",
    )
    for item in audited:
        plan = plans[item["model_key"]]
        check(
            item.get("raw_generations_checked") == 512
            and item.get("manifest_sha256") == digest(plan["directory"] / "manifest.json")
            and item.get("rows_sha256") == plan["manifest"]["rows_sha256"],
            "Core audit does not bind these completed runs",
        )
        # Prove the existing core receipt still applies before tokenizer loads.
        for name in ("rows", "features"):
            suffix = "json" if name == "rows" else "npz"
            path = plan["directory"] / f"{name}.{suffix}"
            expected = plan["manifest"][name + "_sha256"]
            check(digest(path) == expected, "Changed completed aggregate: " + name)
            inputs[str(path)] = expected
    check("summary.json" in core.get("outputs_sha256", {}), "Core report lacks bound summary")
    for name, expected in core["outputs_sha256"].items():
        check(Path(name).name == name, "Core output path escapes report")
        path = report / name
        check(digest(path) == expected, "Changed core report output")
        inputs[str(path)] = expected
    for key, plan in plans.items():
        manifest = plan["manifest"]
        protocol = read(manifest["protocol_path"], inputs, manifest["protocol_sha256"])
        check(
            protocol.get("schema") == "behavior-qualification-preparation-v2"
            and protocol.get("model_key") == key
            and protocol.get("development_only") is True
            and protocol.get("confirmatory") is False
            and protocol.get("test_fixture") is manifest["test_fixture"]
            and (protocol["model_settings"]["model_id"], protocol["model_settings"]["revision"])
            == MODELS[key]
            and protocol["model_settings"]["local_files_only"] is True,
            "Changed pinned model/preparation identity",
        )
        preparation = read(Path(manifest["protocol_path"]).parent / "preparation.json", inputs)
        check(
            preparation.get("schema") == "behavior-qualification-preparation-receipt-v2"
            and preparation.get("status") == "prepared_no_weights"
            and preparation.get("protocol_sha256") == manifest["protocol_sha256"]
            and preparation.get("source_sha256") == protocol["source_sha256"]
            and preparation.get("input_artifact_sha256") == protocol["input_artifact_sha256"],
            "Preparation receipt differs",
        )
        for field in (
            "source_sha256",
            "historical_source_sha256",
            "input_artifact_sha256",
            "frozen_fit_sha256",
        ):
            bindings(protocol[field], root, inputs)
        check(
            manifest["source_sha256"] == protocol["source_sha256"]
            and manifest["input_artifact_sha256"] == protocol["input_artifact_sha256"]
            and manifest["bank_sha256"] == protocol["bank_sha256"],
            "Manifest closure differs from preparation",
        )
        seal = read(manifest["seal_path"], inputs, manifest["seal_sha256"])
        check(
            seal.get("schema") == "behavior-qualification-execution-seal-v2"
            and seal.get("development_only") is True
            and seal["source_sha256"] == protocol["source_sha256"]
            and seal["bank_sha256"] == protocol["bank_sha256"]
            and set(seal["models"]) == set(MODELS),
            "Execution seal differs",
        )
        for model, sealed in seal["models"].items():
            other = plans[model]["manifest"]
            check(
                Path(sealed["protocol_path"]).resolve() == Path(other["protocol_path"]).resolve()
                and sealed["protocol_sha256"] == other["protocol_sha256"],
                "Execution seal points to another preparation",
            )
        claim = read(manifest["execution_claim_path"], inputs, manifest["execution_claim_sha256"])
        check(
            claim.get("schema") == "behavior-qualification-execution-claim-v2"
            and claim.get("model_key") == key
            and claim.get("protocol_sha256") == manifest["protocol_sha256"]
            and claim.get("seal_sha256") == manifest["seal_sha256"]
            and Path(claim["output"]).resolve() == plan["directory"],
            "One-use execution claim differs",
        )
        backend = manifest["backend"]
        check(
            backend["model_id"] == MODELS[key][0]
            and backend["resolved_revision"] == backend["requested_revision"] == MODELS[key][1],
            "Recorded backend revision differs",
        )
        plan["protocol"] = protocol
    check(
        plans["llama"]["manifest"]["seal_sha256"] == plans["qwen"]["manifest"]["seal_sha256"],
        "Model executions do not share a seal",
    )
    return plans


def replay_row(tokenizer, eos, planned, row, journal, inputs, *, vocab_size):
    check(all(row.get(k) == v for k, v in planned.items()), "Completed row differs from plan")
    check(row.get("status") == "complete", "Incomplete row")
    messages = planned["messages"]
    check(
        isinstance(messages, list)
        and len(messages) == 2
        and [m.get("role") for m in messages] == ["system", "user"]
        and all(set(m) == {"role", "content"} and isinstance(m["content"], str) for m in messages),
        "Unexpected model-message fields",
    )
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = integer_ids(
        tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True),
        "native prefix",
    )
    check(isinstance(rendered, str), "Native template did not render text")
    encoded = integer_ids(
        tokenizer(rendered, add_special_tokens=False, truncation=False)["input_ids"],
        "rendered prefix",
    )
    prepared_ids = integer_ids(planned["prompt_token_ids"], "prepared prefix")
    check(ids == encoded == prepared_ids, "Native/rendered/prepared prefix IDs differ")
    check(
        canonical(messages) == planned["messages_sha256"]
        and canonical(rendered) == planned["rendered_chat_sha256"]
        and canonical(ids) == planned["prompt_token_ids_sha256"],
        "Prepared text/token hash differs",
    )
    complete = read(journal / "complete.json", inputs)
    check(complete == row, "Outer row journal differs")
    prefill = read(journal / "prefill/complete.json", inputs, row["prefill_complete_sha256"])
    check(all(prefill.get(k) == v for k, v in planned.items()), "Prefill prefix differs from plan")
    started = read(journal / "generation_started.json", inputs)
    check(
        started["prompt_token_ids_sha256"] == canonical(ids)
        and started["max_new_tokens"] == 512
        and started["seed"] == 20261130
        and started["capture"] is False,
        "Generation prefix/budget journal differs",
    )
    raw = read(journal / "raw_generation.json", inputs, row["raw_generation_sha256"])
    generation = raw["generation"]
    generation_prefix = integer_ids(generation["prompt_token_ids"], "generated prefix")
    check(generation == row["generation"] and generation_prefix == ids, "Generated prefix differs")
    generated = integer_ids(generation["generated_token_ids"], "generated response")
    check(
        type(vocab_size) is int and len(generated) <= 512 and max(generated) < vocab_size,
        "Invalid token budget/vocabulary",
    )
    check(raw["eos_token_ids"] == row["eos_token_ids"] == eos, "Recorded EOS identities differ")
    check(not any(i in eos for i in generated[:-1]), "Generated sequence continues after EOS")
    reason = "eos" if generated[-1] in eos else "length"
    check(generation["finish_reason"] == reason, "Actual terminal token differs from finish reason")
    check(
        reason != "length" or len(generated) == 512, "Short non-EOS generation violates fixed cap"
    )
    decoded = tokenizer.decode(generated, skip_special_tokens=True).strip()
    check(
        decoded == generation["text"] == raw["raw_response"] == row["raw_response"],
        "Native re-decoded text differs",
    )
    return reason


def audit(runs, report, output, *, tokenizer_loader=None, repo_root=ROOT, allow_test_fixture=False):
    output, root = Path(output).resolve(), Path(repo_root).resolve()
    check(not output.exists(), "Preserve earlier tokenizer audits")
    inputs = {}
    plans = preflight(runs, report, inputs, root, allow_test_fixture)
    fixture = plans["llama"]["manifest"]["test_fixture"]
    check(
        not fixture or tokenizer_loader is not None,
        "Synthetic fixtures cannot load real tokenizers",
    )
    if not fixture:
        check(
            platform.system() == "Linux"
            and not str(output).startswith("/mnt/")
            and "onedrive" not in str(output).lower(),
            "Real replay requires native Linux output",
        )
    for directory in [
        *(p["directory"] for p in plans.values()),
        Path(report).resolve(),
        *(Path(p["manifest"]["protocol_path"]).parent for p in plans.values()),
    ]:
        check(not output.is_relative_to(directory), "Audit output must be separate from evidence")
    loader = tokenizer_loader or load_offline
    models = []
    for key, plan in plans.items():
        protocol, manifest = plan["protocol"], plan["manifest"]
        if not fixture:
            for name in ("transformers", "tokenizers", "huggingface-hub"):
                expected = protocol["environment"]["packages"].get(name)
                if expected is not None:
                    check(
                        importlib.metadata.version(name) == expected,
                        "Tokenizer package version changed: " + name,
                    )
        tokenizer, generation_config, assets = loader(*MODELS[key])
        check(
            tokenizer_binding(tokenizer) == protocol["tokenizer"],
            "Pinned tokenizer binding differs",
        )
        bindings(assets, root, inputs)
        configured_eos = generation_config.get("eos_token_id")
        recorded_eos = manifest["backend"]["generation_defaults"].get("eos_token_id")
        check(configured_eos == recorded_eos, "Pinned generation-config EOS differs from backend")
        value = configured_eos if configured_eos is not None else tokenizer.eos_token_id
        eos = value if isinstance(value, list) else [value]
        integer_ids(eos, "effective EOS")
        check(
            len(set(eos)) == len(eos) and all(i < protocol["vocab_size"] for i in eos),
            "Invalid effective EOS vocabulary identities",
        )
        payload = read(plan["directory"] / "rows.json", inputs, manifest["rows_sha256"])
        rows, planned = payload["rows"], protocol["planned_rows"]
        check(
            len(rows) == len(planned) == 512, "Tokenizer replay requires all 512 inputs per model"
        )
        attempts = [r["attempt_id"] for r in planned]
        check(
            len(set(attempts)) == 512 and attempts == [r["attempt_id"] for r in rows],
            "Row roster/order differs",
        )
        reasons = {"eos": 0, "length": 0}
        for original, row in zip(planned, rows, strict=True):
            attempt = original["attempt_id"]
            check(
                isinstance(attempt, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", attempt),
                "Unsafe attempt ID",
            )
            check(len(original["prompt_token_ids"]) <= 2048, "Prompt exceeds frozen input cap")
            reason = replay_row(
                tokenizer,
                eos,
                original,
                row,
                plan["directory"] / "journal" / attempt,
                inputs,
                vocab_size=protocol["vocab_size"],
            )
            reasons[reason] += 1
        models.append(
            {
                "model_key": key,
                "model_id": MODELS[key][0],
                "revision": MODELS[key][1],
                "prefixes_retokenized": 512,
                "responses_redecoded": 512,
                "terminal_reasons": reasons,
                "effective_eos_token_ids": eos,
                "eos_token_ids_registered_special": [
                    i for i in eos if i in tokenizer.all_special_ids
                ],
                "tokenizer_binding": protocol["tokenizer"],
                "clean_up_tokenization_spaces": getattr(
                    tokenizer, "clean_up_tokenization_spaces", None
                ),
                "cached_assets_sha256": assets,
            }
        )
    for name, expected in inputs.items():
        check(digest(name) == expected, "Input changed during tokenizer replay: " + name)
    receipt = {
        "schema": "behavior-qualification-independent-tokenizer-audit-v1",
        "status": "pass",
        "created_at": datetime.now(UTC).isoformat(),
        "test_fixture": fixture,
        "development_only": True,
        "human_review_complete": False,
        "model_weights_loaded": False,
        "new_model_calls": 0,
        "classifier_fits": 0,
        "prefixes_retokenized": 1024,
        "responses_redecoded": 1024,
        "models": models,
        "input_sha256": inputs,
        "auditor_sha256": digest(__file__),
        "scope": "Offline pinned native prefix re-tokenization, rendered-prefix hashes, generated-token decoding and EOS/cap replay only. No parser/gate changes, semantic validation, model forward or new scientific outcome.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=2, required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = audit(args.runs, args.report, args.output)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "prefixes_retokenized",
                    "responses_redecoded",
                    "new_model_calls",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
