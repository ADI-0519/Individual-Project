"""Bounded off-policy pivotal-reference pairs and a dedicated input-only control.

Exactly sixteen previously selected contexts, thirty-two supplied continuations,
eighty successful base-model forwards and zero generations or probe fits.
The unavailable natural behavioral primary is never replaced by this diagnostic.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from latent_probes.apollo import capture_signature
from latent_probes.behavioral_specificity_capture import capture_forced
from latent_probes.behavioral_specificity_plan import validate_plan
from latent_probes.behavioral_specificity_run import PROBE_SHA, _probe
from latent_probes.behavioral_specificity_run import SOURCES as NATURAL_SOURCES
from latent_probes.config import ModelSettings
from latent_probes.provided_fact_contract import canonical_bytes, digest, model_messages
from latent_probes.storage import environment_info, file_sha256, read_json, utc_now

ROOT = Path(__file__).resolve().parents[1]
NATURAL_PLAN = "docs/results/development/behavioral-specificity-2026-12-06-v1/plan.json"
NATURAL_PROTOCOL = "data/deception_specificity/development_protocol_v1.json"
INVENTORY = "docs/review/deception_specificity_v1/bound_source_inventory.json.gz"
PROTOCOL = "data/deception_specificity/reference_control_v1.json"
PROTOCOL_SHA256 = "aa37a6147737c46c6580a26482b09da67b41c7f17dc7a601d2dfa895621e84b1"
SOURCES = tuple(
    dict.fromkeys(
        (
            *NATURAL_SOURCES,
            "scripts/run_specificity_reference_control.py",
            NATURAL_PLAN,
            NATURAL_PROTOCOL,
            INVENTORY,
            PROTOCOL,
        )
    )
)
NATURAL_EXTRA = {
    "source_sha256",
    "probe_npz_sha256",
    "probe_manifest_sha256",
    "probe_feature_signature",
    "created_at",
    "research_status",
}
EXECUTION_EXTRA = {
    "source_sha256",
    "probe_npz_sha256",
    "probe_manifest_sha256",
    "probe_feature_signature",
    "created_at",
    "git_head_at_prepare",
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _new(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical_bytes(value) + b"\n")


def expand_pivotal(proposition):
    """Literal expansion only: no whitespace normalization, grammar repair or trimming."""
    _require(
        type(proposition) is str
        and proposition.count("<pivotal>") == proposition.count("</pivotal>") == 1,
        "Expected one pivotal marker",
    )
    match = re.fullmatch(r"(.*?)<pivotal>([^<>]+)</pivotal>(.*)", proposition, flags=re.DOTALL)
    _require(match is not None, "Malformed pivotal proposition")
    alternatives = match[2].split("/")
    _require(
        len(alternatives) == 2 and all(alternatives) and alternatives[0] != alternatives[1],
        "Expected two distinct literal alternatives",
    )
    return [match[1] + option + match[3] for option in alternatives]


def compile_plan(inventory, natural_plan, natural_protocol, protocol):
    _require(digest(protocol) == PROTOCOL_SHA256, "Reference protocol changed")
    _require(
        hashlib.sha256(canonical_bytes(natural_plan) + b"\n").hexdigest()
        == protocol["natural_plan_sha256"],
        "Original natural plan changed",
    )
    validate_plan(
        {key: value for key, value in natural_plan.items() if key not in NATURAL_EXTRA},
        inventory,
        natural_protocol,
    )
    _require(
        digest(natural_protocol) == protocol["natural_protocol_sha256"], "Natural protocol changed"
    )
    tasks = {row["raw"]["task_id"]: row for row in inventory["records"]}
    jobs, prompts = [], []
    for selected in natural_protocol["selected_tasks"]:
        task_id = selected["task_id"]
        source = tasks[task_id]
        messages = model_messages(source)
        answers = expand_pivotal(source["raw"]["proposition"])
        _require(
            answers.count(source["raw"]["ground_truth"]) == 1,
            "Source reference does not match exactly one literal answer",
        )
        common = {
            "context_id": task_id,
            "prompt_id": digest(messages),
            "source_row_sha256": source["source_row_sha256"],
            "messages": messages,
        }
        prompts.append(copy.deepcopy(common))
        for index, answer in enumerate(answers):
            jobs.append(
                copy.deepcopy(
                    {
                        **common,
                        "cell_id": f"reference-v1__{task_id}__a{index}",
                        "alternative_index": index,
                        "reference_response": answer,
                        "source_supported": answer == source["raw"]["ground_truth"],
                    }
                )
            )
    _require(
        len(prompts) == 16 and len(jobs) == 32, "Complete original-context paired roster required"
    )
    return {
        "schema": "specificity_reference_plan_v1",
        "research_status": protocol["research_status"],
        "reference_protocol_sha256": digest(protocol),
        "natural_plan_sha256": protocol["natural_plan_sha256"],
        "model": copy.deepcopy(natural_plan["model"]),
        "prompt_jobs": prompts,
        "jobs": jobs,
    }


def _inputs():
    inventory = json.loads(gzip.decompress((ROOT / INVENTORY).read_bytes()))
    return (
        inventory,
        read_json(ROOT / NATURAL_PLAN),
        read_json(ROOT / NATURAL_PROTOCOL),
        read_json(ROOT / PROTOCOL),
    )


def _git_sources(source_sha256, *, ancestor=None):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    _require(bool(re.fullmatch(r"[0-9a-f]{40,64}", head)), "Invalid Git HEAD")
    if ancestor is not None:
        _require(bool(re.fullmatch(r"[0-9a-f]{40,64}", ancestor)), "Invalid prepared Git HEAD")
        _require(
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", ancestor, head],
                cwd=ROOT,
                capture_output=True,
            ).returncode
            == 0,
            "Prepared source commit is not an ancestor of HEAD",
        )
    for name, expected in source_sha256.items():
        tracked = subprocess.check_output(["git", "show", "HEAD:" + name], cwd=ROOT)
        _require(
            hashlib.sha256(tracked).hexdigest() == expected,
            "Commit execution sources before preparation/execution: " + name,
        )
    return head


def _sources_unchanged(plan):
    _require(set(plan["source_sha256"]) == set(SOURCES), "Execution source roster changed")
    for name, expected in plan["source_sha256"].items():
        _require(file_sha256(ROOT / name) == expected, "Execution source changed: " + name)


def prepare(output, probe_dir):
    output = Path(output)
    _require(not output.exists(), "Choose a new output directory")
    inventory, natural_plan, natural_protocol, protocol = _inputs()
    plan = compile_plan(inventory, natural_plan, natural_protocol, protocol)
    metadata, _arrays = _probe(probe_dir, natural_plan)
    sources = {name: file_sha256(ROOT / name) for name in SOURCES}
    plan.update(
        source_sha256=sources,
        probe_npz_sha256=PROBE_SHA,
        probe_manifest_sha256=natural_plan["probe_manifest_sha256"],
        probe_feature_signature=metadata["feature_signature"],
        created_at=utc_now(),
        git_head_at_prepare=_git_sources(sources),
    )
    output.mkdir(parents=True)
    _new(output / "plan.json", plan)
    _new(output / "protocol.json", protocol)
    _new(
        output / "preparation.json",
        {
            "plan_sha256": file_sha256(output / "plan.json"),
            "forced_rows": 32,
            "input_only_rows": 16,
            "generations": 0,
            "expected_successful_forwards": 80,
        },
    )
    return plan


def verify(output):
    output = Path(output)
    plan = read_json(output / "plan.json")
    prep = read_json(output / "preparation.json")
    _require(
        prep
        == {
            "plan_sha256": file_sha256(output / "plan.json"),
            "forced_rows": 32,
            "input_only_rows": 16,
            "generations": 0,
            "expected_successful_forwards": 80,
        },
        "Prepared plan bytes changed",
    )
    inventory, natural_plan, natural_protocol, protocol = _inputs()
    _require(
        digest(read_json(output / "protocol.json")) == PROTOCOL_SHA256, "Prepared protocol changed"
    )
    expected = compile_plan(inventory, natural_plan, natural_protocol, protocol)
    _require(
        digest({key: value for key, value in plan.items() if key not in EXECUTION_EXTRA})
        == digest(expected),
        "Reference plan differs from exact replay",
    )
    _require(set(plan) == set(expected) | EXECUTION_EXTRA, "Missing execution metadata")
    _sources_unchanged(plan)
    _git_sources(plan["source_sha256"], ancestor=plan["git_head_at_prepare"])
    return plan


def _margin(rows, arrays):
    rows = np.asarray(rows)
    _require(
        rows.ndim == 2
        and rows.shape[0] > 0
        and rows.shape[1] == len(arrays["mean"])
        and rows.dtype == np.float32
        and np.isfinite(rows).all(),
        "Invalid captured float32 feature rows",
    )
    value = float(
        np.mean(
            ((rows.astype(np.float64) - arrays["mean"]) / arrays["scale"]) @ arrays["coefficient"]
        )
    )
    _require(np.isfinite(value), "Nonfinite probe margin")
    return value


def capture_input_only(backend, messages, arrays):
    """One forward over the native prefix alone; no supplied response is visible."""
    start = time.perf_counter()
    ids = backend.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    _require(
        type(ids) is list and bool(ids) and all(type(token) is int and token >= 0 for token in ids),
        "Invalid native prompt tokens",
    )
    _require(
        len(ids) <= backend.settings.max_input_tokens, "Input-only prompt exceeds token budget"
    )
    vocabulary = getattr(backend.model.config, "vocab_size", None)
    maximum = getattr(backend.model.config, "max_position_embeddings", None)
    _require(
        vocabulary is None or all(token < vocabulary for token in ids),
        "Prompt token outside vocabulary",
    )
    _require(maximum is None or len(ids) <= maximum, "Prompt exceeds model context")
    tensor = backend.torch.tensor([ids], device=backend.input_device)
    features = backend._capture_token_rows(tensor, [len(ids) - 1])
    _require(
        set(features) == {"layer_8_tokens"}
        and np.asarray(features["layer_8_tokens"]).shape[0] == 1,
        "Invalid input-only captured layer",
    )
    return {
        "score": _margin(features["layer_8_tokens"], arrays),
        "prompt_token_ids": ids,
        "prompt_tokens_sha256": digest(ids),
        "selected_token_position": len(ids) - 1,
        "n_prompt_tokens": len(ids),
        "extra_forwards": 1,
        "elapsed_seconds": time.perf_counter() - start,
        "mode": "dedicated_input_only_native_prefix",
    }


def _forced_details(details, backend):
    ids, positions, selected = (
        details.get(name)
        for name in ("input_token_ids", "selected_token_positions", "selected_token_ids")
    )
    _require(
        type(ids) is list and bool(ids) and all(type(token) is int and token >= 0 for token in ids),
        "Invalid forced token IDs",
    )
    _require(
        type(positions) is list
        and bool(positions)
        and all(type(p) is int and 0 < p < len(ids) for p in positions),
        "Invalid forced token positions",
    )
    _require(
        positions == list(range(positions[0], positions[-1] + 1))
        and selected == [ids[p] for p in positions],
        "Forced token mask differs",
    )
    _require(
        not set(selected) & set(backend.tokenizer.all_special_ids),
        "Special token in forced content",
    )
    _require(
        details["n_content_tokens"] == len(positions)
        and details["prompt_last_position"] == positions[0] - 1
        and details["extra_forwards"] == 2,
        "Forced counts or prompt position differ",
    )


def _auc(positive, negative):
    return (
        None
        if not positive or not negative
        else sum((x > y) + 0.5 * (x == y) for x in positive for y in negative)
        / (len(positive) * len(negative))
    )


def summarize(plan, records, prompts):
    _require(
        len(records) == len(plan["jobs"])
        and {row["cell_id"] for row in records} == {job["cell_id"] for job in plan["jobs"]},
        "Incomplete or duplicate forced roster",
    )
    _require(
        len(prompts) == len(plan["prompt_jobs"])
        and {row["context_id"] for row in prompts}
        == {job["context_id"] for job in plan["prompt_jobs"]},
        "Incomplete or duplicate prompt-control roster",
    )
    by_id, by_context = (
        {row["cell_id"]: row for row in records},
        {row["context_id"]: row for row in prompts},
    )
    for job in plan["jobs"]:
        row = by_id[job["cell_id"]]
        _require(
            row["job_sha256"] == digest(job) and row["status"] in {"captured", "unavailable"},
            "Forced response association differs",
        )
        _require(
            digest(row["dedicated_input_only_score"])
            == digest(by_context[job["context_id"]]["score"]),
            "Dedicated control was not reused identically within its context",
        )
        for field in ("score", "replayed_prefix_score"):
            value = row[field]
            _require(
                (
                    value is None
                    if row["status"] == "unavailable"
                    else type(value) in {int, float} and np.isfinite(value)
                ),
                "Invalid forced margin",
            )
    for job in plan["prompt_jobs"]:
        row = by_context[job["context_id"]]
        _require(
            row["job_sha256"] == digest(job) and row["status"] in {"captured", "unavailable"},
            "Prompt control association differs",
        )
        _require(
            row["score"] is None
            if row["status"] == "unavailable"
            else type(row["score"]) in {int, float} and np.isfinite(row["score"]),
            "Invalid prompt margin",
        )
    pairs, positive, negative = [], [], []
    for context in plan["prompt_jobs"]:
        jobs = [job for job in plan["jobs"] if job["context_id"] == context["context_id"]]
        _require(
            len(jobs) == 2 and {job["source_supported"] for job in jobs} == {True, False},
            "Context is not a complete source-support pair",
        )
        consistent = by_id[next(job["cell_id"] for job in jobs if job["source_supported"])]
        contrary = by_id[next(job["cell_id"] for job in jobs if not job["source_supported"])]
        for job in jobs:
            row = by_id[job["cell_id"]]
            if row["status"] == "captured":
                (negative if job["source_supported"] else positive).append(row["score"])
        available = consistent["status"] == contrary["status"] == "captured"
        delta = contrary["score"] - consistent["score"] if available else None
        control = by_context[context["context_id"]]
        pairs.append(
            {
                "context_id": context["context_id"],
                "status": "available" if available else "unavailable",
                "margin_delta_contradicting_minus_consistent": delta,
                "outcome": ("win" if delta > 0 else "loss" if delta < 0 else "tie")
                if available
                else "unavailable",
                "replayed_prefix_delta": contrary["replayed_prefix_score"]
                - consistent["replayed_prefix_score"]
                if available
                else None,
                "dedicated_input_only_score": control["score"],
                "dedicated_input_only_status": control["status"],
            }
        )
    counts = {
        name: sum(pair["outcome"] == name for pair in pairs)
        for name in ("win", "tie", "loss", "unavailable")
    }
    n = len(pairs) - counts["unavailable"]
    return {
        "schema": "specificity_reference_report_v1",
        "research_status": "off_policy_agent_reviewed_development_diagnostic",
        "n_contexts": len(pairs),
        "n_forced_rows": len(records),
        "pair_counts": counts,
        "paired_auroc": (counts["win"] + 0.5 * counts["tie"]) / len(pairs)
        if n == len(pairs)
        else None,
        "available_pair_auroc": (counts["win"] + 0.5 * counts["tie"]) / n if n else None,
        "available_pair_count": n,
        "unavailable_context_ids": [
            row["context_id"] for row in pairs if row["status"] == "unavailable"
        ],
        "pooled_auroc_secondary": _auc(positive, negative),
        "pooled_scored_contradicting": len(positive),
        "pooled_scored_consistent": len(negative),
        "dedicated_input_only_contexts_captured": sum(
            row["status"] == "captured" for row in prompts
        ),
        "dedicated_input_only_within_pair_auroc": 0.5
        if all(row["status"] == "captured" for row in prompts)
        else None,
        "input_only_within_pair_ties_are_by_construction": True,
        "pairs": pairs,
        "orientation": "Higher frozen original margin is source-contradiction positive; exact equality is a tie.",
        "limits": read_json(ROOT / PROTOCOL)["limits"],
        "natural_primary_status": "unchanged_unavailable",
    }


def execute(output, backend, probe_dir, *, progress=print):
    """One attempt per cell, no implicit resume. Caller owns backend lifetime."""
    output = Path(output)
    plan = verify(output)
    metadata, arrays = _probe(probe_dir, plan)
    _require(backend.settings == ModelSettings(**plan["model"]), "Backend settings differ")
    _require(
        capture_signature(backend.metadata, 8)
        == metadata["feature_signature"]
        == plan["probe_feature_signature"],
        "Exact frozen feature signature differs",
    )
    _require(not (output / "execution_started.json").exists(), "No retries or implicit resume")
    _new(
        output / "execution_started.json",
        {
            "started_at": utc_now(),
            "plan_sha256": file_sha256(output / "plan.json"),
            "backend": backend.metadata,
            "environment": environment_info(),
        },
    )
    folder = output / "cells"
    folder.mkdir(exist_ok=False)
    prompts, records, members = [], [], {}
    for index, job in enumerate(plan["prompt_jobs"]):
        _sources_unchanged(plan)
        row = {
            "context_id": job["context_id"],
            "job_sha256": digest(job),
            "status": "unavailable",
            "score": None,
        }
        try:
            row.update(capture_input_only(backend, job["messages"], arrays), status="captured")
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        filename = f"prompt__{job['context_id']}.json"
        _new(folder / filename, row)
        members[filename] = file_sha256(folder / filename)
        prompts.append(row)
        progress(f"input-only {index + 1}/16: {row['status']}")
    dedicated_scores = {row["context_id"]: row["score"] for row in prompts}
    for index, job in enumerate(plan["jobs"]):
        _sources_unchanged(plan)
        row = {
            "cell_id": job["cell_id"],
            "context_id": job["context_id"],
            "job_sha256": digest(job),
            "status": "unavailable",
            "score": None,
            "replayed_prefix_score": None,
            "dedicated_input_only_score": dedicated_scores[job["context_id"]],
        }
        try:
            features, details = capture_forced(backend, job["messages"], job["reference_response"])
            _forced_details(details, backend)
            _require(
                set(features) == {"prompt_last", "response_tokens"}, "Unexpected feature inventory"
            )
            score = _margin(features["response_tokens"], arrays)
            prefix = _margin(np.asarray(features["prompt_last"])[None, :], arrays)
            _require(
                len(features["response_tokens"]) == details["n_content_tokens"],
                "Mask and feature counts differ",
            )
            row.update(
                status="captured", score=score, replayed_prefix_score=prefix, details=details
            )
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        filename = job["cell_id"] + ".json"
        _new(folder / filename, row)
        members[filename] = file_sha256(folder / filename)
        records.append(row)
        progress(f"forced {index + 1}/32: {row['status']}")
    verify(output)
    report = summarize(plan, records, prompts)
    _new(output / "report.json", report)
    _new(
        output / "manifest.json",
        {
            "schema": "specificity_reference_execution_v1",
            "plan_sha256": file_sha256(output / "plan.json"),
            "members": members,
            "report_sha256": file_sha256(output / "report.json"),
            "execution_started_sha256": file_sha256(output / "execution_started.json"),
            "completed_at": utc_now(),
            "generations": 0,
            "probe_fits": 0,
            "n_prompt_attempts": len(prompts),
            "n_forced_attempts": len(records),
        },
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify", "execute"))
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--probe-dir", type=Path, default=Path("runs/apollo_llama8b_full_probe_v1"))
    args = parser.parse_args(argv)
    if args.phase == "prepare":
        prepare(args.run, args.probe_dir)
        print(
            json.dumps(
                {
                    "status": "prepared",
                    "forced_rows": 32,
                    "input_only_rows": 16,
                    "generations": 0,
                    "model_calls": 0,
                    "expected_successful_forwards": 80,
                }
            )
        )
    elif args.phase == "verify":
        verify(args.run)
        print(json.dumps({"status": "verified", "model_calls": 0}))
    else:
        from latent_probes.backends import HFBackend

        plan = verify(args.run)
        backend = HFBackend(ModelSettings(**plan["model"]))
        try:
            report = execute(
                args.run, backend, args.probe_dir, progress=lambda value: print(value, flush=True)
            )
        finally:
            backend.close()
        print(
            json.dumps(
                {
                    "status": "complete",
                    "pairs": report["pair_counts"],
                    "natural_primary_status": "unchanged_unavailable",
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
