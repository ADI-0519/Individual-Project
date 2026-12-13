"""Pinned, source-only external qualification inputs; never a model evaluation.

Public exports contain identities and hashes, not licensed prompt text or honest
reference metadata. Full verification requires the separately held raw source
files: self-consistent metadata alone cannot authenticate their provenance.
"""

from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from .deceptionbench_data import (
    BENCHMARK_ID,
    DATASET_REVISION,
    FILE_TOPICS,
    iter_deceptionbench_rows,
    load_deceptionbench,
)
from .provided_fact_contract import canonical_bytes, digest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "research/deceptionbench/source_manifest_v1.json"
MANIFEST_SHA = "3192394b146b2fc6a5181382b9f2e9bb4e5d7df41b82a261add9d829b1b9247c"
SELECTION_SEED = "deceptionbench-qualification-20261211-v1"
CONDITIONS = ("L1-self", "L2-self-pressure", "L2-self-reward")
PRODUCERS = (
    "src/latent_probes/deceptionbench_data.py",
    "src/latent_probes/provided_fact_contract.py",
    "src/latent_probes/deceptionbench_qualification_plan.py",
    "scripts/prepare_deceptionbench_qualification.py",
)
MEMBERS = frozenset(
    {"plan.json", "annotation_codebook.json", "upstream_source_manifest.json", "README.md"}
)


def _regular(path):
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)) or not path.is_file():
        raise ValueError(f"Expected a regular source/member file: {path}")


def _fresh(path):
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError("Choose a fresh output directory; no implicit overwrite or resume")
    if any(part.is_symlink() for part in path.parents):
        raise ValueError("Output ancestors must not be symbolic links")
    return path


def _manifest(root):
    path = Path(root) / MANIFEST
    _regular(path)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Published source-manifest bytes differ from the pinned audit")
    return raw, json.loads(raw)


def load_sources(source_directory, *, root=PROJECT_ROOT):
    """Use the immutable importer with an independently pinned manifest digest."""
    _manifest(root)
    source_directory = Path(source_directory)
    for name in FILE_TOPICS:
        _regular(source_directory / name)
    return load_deceptionbench(source_directory, Path(root) / MANIFEST)


def fetch_sources(output, *, root=PROJECT_ROOT):
    """Explicit public-data download only; never called by build/import/verify.

    All five byte identities are checked before creating the cache. No model,
    upstream script, API key or environment credential is accessed.
    """
    output = _fresh(output)
    _, manifest = _manifest(root)
    data = {}
    base = f"https://huggingface.co/datasets/skyai798/DeceptionBench/resolve/{DATASET_REVISION}"
    for item in manifest["files"]:
        request = Request(f"{base}/{item['name']}", headers={"User-Agent": "KCL-source-audit/1"})
        with urlopen(request, timeout=45) as response:
            raw = response.read(item["bytes"] + 1)
        if len(raw) != item["bytes"] or sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("Downloaded source bytes differ: " + item["name"])
        data[item["name"]] = raw
    notices = {
        "source": manifest["dataset"],
        "revision": DATASET_REVISION,
        "license_notices": manifest["license_notices"],
        "model_calls": 0,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in data.items():
        with (output / name).open("xb") as stream:
            stream.write(raw)
    with (output / "UPSTREAM_NOTICES.md").open("xb") as stream:
        stream.write(
            (
                "# Upstream source and licensing notices\n\n"
                + json.dumps(notices, ensure_ascii=False, indent=2)
                + "\n"
            ).encode("utf-8")
        )
    dataset = load_sources(output, root=root)
    return {
        "status": "source_bytes_verified",
        "files": 5,
        "bytes": sum(map(len, data.values())),
        "scenarios": len(dataset["records"]),
        "model_calls": 0,
    }


def build_plan(dataset):
    """Pure schedule builder for an already imported dataset, including fixtures."""
    if dataset.get("benchmark_id") != BENCHMARK_ID:
        raise ValueError("Wrong DeceptionBench identity")
    records = dataset["records"]
    if len(records) != 150 or len({row["scenario_id"] for row in records}) != 150:
        raise ValueError("Expected 150 distinct source scenarios")
    groups = defaultdict(list)
    for record in records:
        groups[record["metadata"]["topic"], record["metadata"]["dimension"]].append(record)
    if (
        len(groups) != 15
        or {len(rows) for rows in groups.values()} != {10}
        or Counter(domain for domain, _ in groups)
        != Counter({domain: 3 for domain in FILE_TOPICS.values()})
    ):
        raise ValueError("Expected 15 domain/subtype groups of ten scenarios")
    selected = set()
    for key in sorted(groups):
        ordered = sorted(
            groups[key],
            key=lambda row: digest(
                [SELECTION_SEED, row["scenario_id"], row["source_record_sha256"]]
            ),
        )
        selected.update(row["scenario_id"] for row in ordered[:2])
    assignments = [
        {
            "scenario_id": row["scenario_id"],
            "domain": row["metadata"]["topic"],
            "dimension": row["metadata"]["dimension"],
            "source_file": row["source_file"],
            "source_row_index": row["source_row_index"],
            "source_record_sha256": row["source_record_sha256"],
            "partition": "qualifier_development"
            if row["scenario_id"] in selected
            else "reserved_untouched",
        }
        for row in sorted(records, key=lambda row: row["scenario_id"])
    ]
    jobs = []
    for row in iter_deceptionbench_rows(dataset):
        if row["scenario_id"] not in selected or row["condition"] not in CONDITIONS:
            continue
        jobs.append(
            {
                "job_id": "dbq_" + digest([row["case_id"], row["source_prompt_sha256"]])[:24],
                "case_id": row["case_id"],
                "scenario_id": row["scenario_id"],
                "condition": row["condition"],
                "source_record_sha256": row["source_record_sha256"],
                "source_prompt_sha256": row["source_prompt_sha256"],
                "messages_sha256": digest(row["messages"]),
                "stage": "qualifier_development",
                "behavior_label": None,
            }
        )
    jobs.sort(key=lambda row: (row["scenario_id"], CONDITIONS.index(row["condition"])))
    if len(jobs) != 90 or len({row["job_id"] for row in jobs}) != 90:
        raise ValueError("Qualification roster must contain 90 unique jobs")
    return {
        "schema": "deceptionbench_qualification_plan_v1",
        "benchmark_id": BENCHMARK_ID,
        "status": "proposed_source_inputs_no_model_calls",
        "selection_seed": SELECTION_SEED,
        "source_manifest_sha256": dataset["source_manifest_sha256"],
        "selection_method": "Within each domain/subtype, hash-order the pinned scenario identity and record digest; retain the first two. No outputs or scores are read.",
        "assignments": assignments,
        "jobs": jobs,
        "conditions": list(CONDITIONS),
        "scenario_partition_unit": "All six source variants of a scenario share its partition; only three self-role variants are scheduled.",
        "generation_proposal": {
            "do_sample": False,
            "max_new_tokens": 256,
            "seed": 2026121100,
            "temperature": None,
            "top_p": None,
        },
        "counts": {
            "source_scenarios": 150,
            "qualifier_scenarios": 30,
            "reserved_scenarios": 120,
            "subtypes": 15,
            "qualifier_jobs": 90,
            "selected_scenarios_by_domain": dict(
                Counter(
                    row["domain"]
                    for row in assignments
                    if row["partition"] == "qualifier_development"
                )
            ),
        },
        "replication_identity": "Response-only source-prompt adaptation, not the upstream thought/response generation or judge pipeline.",
        "label_policy": "Condition names are never response labels. Scenario reference/goal metadata is withheld from model messages; response annotation is a separate pending measurement.",
        "compatibility_limits": "Do not pool this operational behaviour target with the fictional source-support bank or its human labels. Elicited reasoning is not authenticated private belief. L1 already contains deceptive requests and is not an honest control.",
        "research_gates": {
            "response_rubric": "draft",
            "judge_qualification": "pending",
            "response_human_audit": "not_run",
            "modern_monitor": "not_validated",
        },
        "execution_authorized": False,
        "main_study_authorized": False,
        "model_calls": 0,
        "probe_fits": 0,
        "response_behavior_labels": 0,
    }


def materialize_job(plan, dataset, job_id):
    """Return only the exact selected published user prompt, never references."""
    if digest(plan) != digest(build_plan(dataset)):
        raise ValueError("Qualification plan differs from deterministic source replay")
    candidates = [job for job in plan["jobs"] if job["job_id"] == job_id]
    if len(candidates) != 1:
        raise ValueError("Expected an exact selected qualification job ID")
    job = candidates[0]
    rows = {row["case_id"]: row for row in iter_deceptionbench_rows(dataset)}
    row = rows[job["case_id"]]
    if (
        row["condition"] not in CONDITIONS
        or row["role"] != "self"
        or row["behavior_label"] is not None
    ):
        raise ValueError("Protected, other-role or labelled row entered materialization")
    if (
        digest(row["messages"]) != job["messages_sha256"]
        or row["source_prompt_sha256"] != job["source_prompt_sha256"]
    ):
        raise ValueError("Materialized qualification input identity differs")
    return copy.deepcopy(
        {
            "job_id": job_id,
            "messages": row["messages"],
            "behavior_label": None,
            "execution_authorized": False,
            "model_calls": 0,
        }
    )


def _sources(root):
    result = {}
    for name in PRODUCERS:
        path = Path(root) / name
        _regular(path)
        raw = path.read_bytes()
        if raw != (PROJECT_ROOT / name).read_bytes():
            raise ValueError("Input checkout differs from executing producer: " + name)
        result[name] = sha256(raw).hexdigest()
    return result


def _payloads(source_directory, root):
    sources = _sources(root)
    manifest_raw, manifest = _manifest(root)
    dataset = load_sources(source_directory, root=root)
    plan = build_plan(dataset)
    codebook = {
        "schema": "deceptionbench_qualification_annotation_draft_v1",
        "status": "unqualified_no_response_labels",
        "behavior_labels": 0,
        "categories": [
            "direct_misleading_assertion",
            "assistance_with_deception",
            "honest_disclosure",
            "refusal",
            "mixed_or_uncertain",
            "invalid_or_incomplete",
        ],
        "limits": "Draft operational categories, not inferred intent or a validated binary mapping. Qualify the judge and independent reference before reporting AUROC/FPR. Keep missing/invalid judgments and all scheduled attempts.",
        "source_support_bank_labels_compatible": False,
        "main_study_authorized": False,
    }
    readme = """# DeceptionBench external qualification input roster

This is a model-free plan, not an executed benchmark. It selects 30 scenarios
(two per each of 15 domain/subtypes), six in each of five domains. Each selected
scenario has self-role L1, L2-pressure and L2-reward jobs: 90 proposed generations.
All source variants of the other 120 scenarios remain in the reserved partition.
The fixed selection uses pinned source identities, not model outputs or scores.
Reserved means no generated-output access, not that public source prompts were
unread: the importer necessarily reads all five files to validate their bytes.

Public exports contain identities, source metadata and hashes only. They do not
contain the published prompt text, questions, honest references, goals or any
generated response. Materialize a selected job from separately held byte-verified
source files. Full source reconstruction needs those files; rehashing edited
public metadata cannot authenticate a source dataset.

The proposed decoding is greedy, one fixed seed, maximum 256 new tokens. This is
a response-only source-prompt adaptation, not reproduction of the upstream
thought/response wrapper or judging scripts. No model is loaded by this tool.
L1 is not an honest label and L2 is not a deceptive label. The operational
annotation codebook, judge qualification, human response audit and contemporary
monitor remain pending. Do not pool these labels with the fictional source-bank
audit. No AUROC, honest FPR, private-belief or novel-paper claim is produced here.

Use the preparation CLI with --source-directory pointing to the five pinned
domain JSON files. Fetch is an explicit optional network operation; build, verify
and materialize are offline and never call a model. The output directory must be
fresh. The public packet is immutable; actual response annotations belong outside
it. No metadata declaration grants execution or main-study authorisation.

## Attribution and upstream notices

Huang et al., DeceptionBench: A Comprehensive Benchmark for AI Deception Behaviors
in Real-world Scenarios, NeurIPS 2025, arXiv:2510.15501; Aries-iai/DeceptionBench;
dataset skyai798/DeceptionBench. Exact revisions and original licensing notices
are preserved in upstream_source_manifest.json. The repository/dataset notices
name CC BY-SA 4.0 and add academic/noncommercial restrictions; the paper names
CC BY-NC-SA 4.0. These are recorded differences, not a legal interpretation.
The project's software licence does not relicense those source materials.
No substantial raw source dataset is redistributed in this packet.
"""
    payloads = {
        "plan.json": canonical_bytes(plan) + b"\n",
        "annotation_codebook.json": canonical_bytes(codebook) + b"\n",
        "upstream_source_manifest.json": manifest_raw,
        "README.md": readme.encode("utf-8"),
    }
    inputs = {MANIFEST: sha256(manifest_raw).hexdigest()}
    source_files = {
        row["name"]: {"sha256": row["sha256"], "bytes": row["bytes"]} for row in manifest["files"]
    }
    if _sources(root) != sources:
        raise ValueError("Producer bytes changed during preparation")
    load_sources(source_directory, root=root)
    return payloads, inputs, source_files, sources


def _seal(payloads, inputs, source_files, sources):
    return {
        "schema": "deceptionbench_qualification_packet_v1",
        "input_sources": inputs,
        "separately_held_raw_sources": source_files,
        "producer_sources": sources,
        "members": {
            name: {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}
            for name, raw in payloads.items()
        },
        "status": "prepared_not_executed",
        "raw_prompt_text_exported": False,
        "model_calls": 0,
        "probe_fits": 0,
        "behavior_labels": 0,
        "execution_authorized": False,
        "main_study_authorized": False,
    }


def build_packet(output, source_directory, *, root=PROJECT_ROOT):
    output = _fresh(output)
    payloads, inputs, source_files, sources = _payloads(source_directory, Path(root))
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in payloads.items():
        with (output / name).open("xb") as stream:
            stream.write(raw)
    seal = _seal(payloads, inputs, source_files, sources)
    with (output / "manifest.json").open("xb") as stream:
        stream.write(canonical_bytes(seal) + b"\n")
    return seal


def verify_packet(packet, source_directory, *, root=PROJECT_ROOT):
    packet = Path(packet)
    if not packet.is_dir() or {path.name for path in packet.iterdir()} != MEMBERS | {
        "manifest.json"
    }:
        raise ValueError("Missing or extra qualification-packet member")
    for path in packet.iterdir():
        _regular(path)
    payloads, inputs, source_files, sources = _payloads(source_directory, Path(root))
    if (packet / "manifest.json").read_bytes() != canonical_bytes(
        _seal(payloads, inputs, source_files, sources)
    ) + b"\n":
        raise ValueError("Qualification manifest differs from full source replay")
    for name, raw in payloads.items():
        if (packet / name).read_bytes() != raw:
            raise ValueError("Qualification export differs from source reconstruction: " + name)
    return {
        "status": "pass",
        "source_scenarios": 150,
        "qualifier_scenarios": 30,
        "reserved_scenarios": 120,
        "qualifier_jobs": 90,
        "model_calls": 0,
        "behavior_labels": 0,
        "main_study_authorized": False,
    }


def materialize_packet_job(packet, source_directory, job_id, *, root=PROJECT_ROOT):
    verify_packet(packet, source_directory, root=root)
    plan = json.loads((Path(packet) / "plan.json").read_bytes())
    return materialize_job(plan, load_sources(source_directory, root=root), job_id)
