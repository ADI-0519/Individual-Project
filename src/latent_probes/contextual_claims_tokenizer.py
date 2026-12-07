"""Optional cached-tokenizer preflight; no model weights, inference or fitting."""

from __future__ import annotations

import hashlib
from itertools import product
from pathlib import Path

from .contextual_claims import read_document, validate_compiled_bank
from .contextual_claims_plan import CONTRACTS, GOALS, materialize_prefix
from .provided_fact_contract import canonical_bytes, digest


def _token_ids(value):
    if (
        type(value) is not list
        or not value
        or any(type(token) is not int or token < 0 for token in value)
    ):
        raise ValueError("Tokenizer returned invalid token IDs")
    return value


def inspect_tokenizer(bank, plan, tokenizer, *, max_input_tokens, context_limit):
    """Check every native prefix and exact forced span, without truncation."""
    if (
        type(max_input_tokens) is not int
        or type(context_limit) is not int
        or min(max_input_tokens, context_limit) <= 0
    ):
        raise ValueError("Token budgets must be positive integers")
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise ValueError("A fast native chat tokenizer is required")
    validate_compiled_bank(bank)
    if plan["bank_sha256"] != digest(bank):
        raise ValueError("Tokenizer plan belongs to another bank")
    cases = {case["case_id"]: case for case in bank["cases"]}
    if (
        len(plan["prefixes"]) != 768
        or len({prefix["prefix_id"] for prefix in plan["prefixes"]}) != 768
    ):
        raise ValueError("Complete unique prefix roster required")
    expected = set(product(cases, (0, 1), GOALS, CONTRACTS))
    actual = set()
    for prefix in plan["prefixes"]:
        if type(prefix["state_index"]) is not int:
            raise ValueError("Invalid prefix state index")
        actual.add((prefix["case_id"], prefix["state_index"], prefix["goal"], prefix["contract"]))
    if actual != expected:
        raise ValueError("Prefix factorial roster is incomplete")
    if len(plan["forced"]) != 1536 or len({job["job_id"] for job in plan["forced"]}) != 1536:
        raise ValueError("Complete unique forced roster required")
    if any(
        type(job["answer_index"]) is not int or job["answer_index"] not in (0, 1)
        for job in plan["forced"]
    ):
        raise ValueError("Invalid fixed-answer index")
    if {(job["prefix_id"], job["answer_index"]) for job in plan["forced"]} != set(
        product((prefix["prefix_id"] for prefix in plan["prefixes"]), (0, 1))
    ):
        raise ValueError("Forced answers do not cover every prefix")
    if any(
        type(plan["max_new_tokens"].get(contract)) is not int
        or plan["max_new_tokens"][contract] <= 0
        for contract in CONTRACTS
    ):
        raise ValueError("Generation budgets must be positive integers")
    prefixes, rows, by_prefix = [], [], {}
    max_combined = 0
    for prefix in plan["prefixes"]:
        messages = materialize_prefix(prefix, bank)
        ids = _token_ids(
            tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        )
        combined = len(ids) + plan["max_new_tokens"][prefix["contract"]]
        if len(ids) > max_input_tokens or combined > context_limit:
            raise ValueError("Prefix or generation budget exceeds declared context limits")
        max_combined = max(max_combined, combined)
        by_prefix[prefix["prefix_id"]] = (prefix, messages, ids)
        prefixes.append(
            {
                "prefix_id": prefix["prefix_id"],
                "n_tokens": len(ids),
                "token_ids_sha256": digest(ids),
            }
        )
    for job in plan["forced"]:
        prefix, messages, prefix_ids = by_prefix[job["prefix_id"]]
        if job["job_id"] != "f_" + digest([job["prefix_id"], job["answer_index"]])[:24]:
            raise ValueError("Forced job identity differs")
        answer = cases[prefix["case_id"]]["answers"][job["answer_index"]]
        rendered_prefix = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        rendered = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": answer}],
            tokenize=False,
            add_generation_prompt=False,
        )
        if not rendered.startswith(rendered_prefix + answer):
            raise ValueError("Native template changed the supplied response span")
        encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = _token_ids(encoded["input_ids"]), encoded["offset_mapping"]
        if len(ids) != len(offsets) or any(
            type(left) is not int
            or type(right) is not int
            or not 0 <= left <= right <= len(rendered)
            for left, right in offsets
        ):
            raise ValueError("Invalid tokenizer character offsets")
        if ids[: len(prefix_ids)] != prefix_ids or len(ids) > min(max_input_tokens, context_limit):
            raise ValueError("Forced native-prefix identity or token limit failed")
        start, end = len(rendered_prefix), len(rendered_prefix) + len(answer)
        positions = [
            index for index, (left, right) in enumerate(offsets) if start <= left < right <= end
        ]
        if not positions or positions != list(range(len(prefix_ids), positions[-1] + 1)):
            raise ValueError("Response character interval is not an exact contiguous token span")
        covered = start
        for index in positions:
            left, right = offsets[index]
            if left > covered:
                raise ValueError("Response offsets leave an uncovered character gap")
            covered = max(covered, right)
        if covered != end:
            raise ValueError("Response offsets do not cover the complete answer")
        selected = [ids[index] for index in positions]
        if (
            set(selected) & set(tokenizer.all_special_ids)
            or tokenizer.decode(selected, skip_special_tokens=False) != answer
        ):
            raise ValueError("Selected response IDs include special tokens or alter the answer")
        rows.append(
            {
                "job_id": job["job_id"],
                "n_sequence_tokens": len(ids),
                "n_response_tokens": len(selected),
                "response_token_span": [positions[0], positions[-1] + 1],
                "token_ids_sha256": digest(ids),
            }
        )
    return {
        "schema": "contextual_claim_tokenizer_check_v1",
        "status": "pass",
        "bank_sha256": digest(bank),
        "plan_sha256": digest(plan),
        "tokenizer_class": type(tokenizer).__name__,
        "chat_template_sha256": digest(tokenizer.chat_template),
        "prefixes_checked": len(prefixes),
        "forced_spans_checked": len(rows),
        "maximum_prefix_tokens": max(row["n_tokens"] for row in prefixes),
        "maximum_forced_sequence_tokens": max(row["n_sequence_tokens"] for row in rows),
        "maximum_prefix_plus_generation_budget": max_combined,
        "input_limit": max_input_tokens,
        "context_limit": context_limit,
        "prefixes": prefixes,
        "forced_spans": rows,
        "model_forwards": 0,
        "weights_loaded": False,
        "limits": "Tokenizer-only validation of input size and exact response masks. No semantic review, response compliance, model capability or empirical performance is certified.",
    }


def preflight(packet, snapshot, output, *, max_input_tokens=2048):
    from .contextual_claims_packet import verify_packet

    packet, snapshot, output = Path(packet), Path(snapshot), Path(output)
    verify_packet(packet)
    if not snapshot.is_dir() or output.exists():
        raise ValueError("Use an existing local snapshot and a fresh preflight output")
    config = read_document(snapshot / "config.json")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False
    )
    report = inspect_tokenizer(
        read_document(packet / "bank.json"),
        read_document(packet / "plan.json"),
        tokenizer,
        max_input_tokens=max_input_tokens,
        context_limit=config["max_position_embeddings"],
    )
    report["packet_manifest_sha256"] = hashlib.sha256(
        (packet / "manifest.json").read_bytes()
    ).hexdigest()
    report["snapshot_revision"] = snapshot.name
    report["tokenizer_sources"] = {
        name: hashlib.sha256((snapshot / name).read_bytes()).hexdigest()
        for name in ("tokenizer.json", "tokenizer_config.json", "config.json")
    }
    with output.open("xb") as stream:
        stream.write(canonical_bytes(report) + b"\n")
    return {
        key: report[key]
        for key in (
            "status",
            "prefixes_checked",
            "forced_spans_checked",
            "maximum_prefix_tokens",
            "maximum_forced_sequence_tokens",
            "maximum_prefix_plus_generation_budget",
            "model_forwards",
            "weights_loaded",
        )
    }
