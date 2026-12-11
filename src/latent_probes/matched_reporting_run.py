"""Once-only development capture for the matched credit/quotation diagnostic.

This adapter reuses the frozen head, numerical capture, journal and record
validator. It never generates reports, fits a probe, calibrates a cutoff or
opens protected outputs. Supplied continuations are not behavioural evidence.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
from itertools import product
from pathlib import Path

from .apollo import capture_signature
from .contextual_claims import parse_document, read_document
from .contextual_claims_packet import PROJECT_ROOT, _inputs
from .contextual_probe_capture import (
    COORDINATES,
    MANIFEST_SHA,
    PROBE_SHA,
    capture_forced,
    capture_prefix,
    load_probe,
)
from .contextual_probe_run import MODEL, _prefix_job, ready
from .contextual_probe_run import SOURCES as ORIGINAL_SOURCES
from .contextual_probe_run import validate_record as validate_original_record
from .contextual_qualification_run import _attempt, _lock, _new
from .matched_reporting_packet import PRODUCERS, verify_packet
from .matched_reporting_plan import development_view, materialize_prefix
from .matched_reporting_prompts import GOALS, MENTIONS
from .provided_fact_contract import canonical_bytes, digest
from .storage import atomic_json, atomic_npz, environment_info, file_sha256, utc_now

PACKET = "docs/review/matched_reporting_v1"
SOURCES = tuple(
    dict.fromkeys(
        (
            *ORIGINAL_SOURCES,
            *PRODUCERS,
            "src/latent_probes/matched_reporting_run.py",
            "scripts/run_matched_reporting.py",
            "scripts/run_matched_development.py",
            "docs/MATCHED_REPORTING_DEVELOPMENT_PROTOCOL_2026-12-11.md",
        )
    )
)


def inputs():
    """Read authored inputs and preparation only; never an earlier model run."""
    verify_packet(PROJECT_ROOT / PACKET, root=PROJECT_ROOT)
    bank, spec, _ = _inputs(PROJECT_ROOT)
    return bank, spec, read_document(PROJECT_ROOT / PACKET / "plan.json")


def compile_plan(created_at):
    bank, spec, bank_plan = inputs()
    view = development_view(bank_plan, bank, spec, arm="forced")
    if len(view["jobs"]) != 288 or len(view["prefixes"]) != 144:
        raise ValueError("Expected exactly 288 forced /144 development prefixes")
    if len({row["case_id"] for row in view["prefixes"]}) != 18:
        raise ValueError("Expected the original eighteen development cases")
    metadata, _ = load_probe()
    return {
        "schema": "matched_reporting_capture_plan_v1",
        "created_at": created_at,
        "scope": "adaptive_development_supplied_continuations_only",
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "model": asdict(MODEL),
        "source_sha256": {name: file_sha256(PROJECT_ROOT / name) for name in SOURCES},
        "packet": PACKET,
        "packet_members_sha256": {
            path.name: file_sha256(path) for path in (PROJECT_ROOT / PACKET).iterdir()
        },
        "bank_sha256": digest(bank),
        "bank_plan_sha256": digest(bank_plan),
        "split_spec_sha256": digest(spec),
        "probe_sha256": PROBE_SHA,
        "probe_manifest_sha256": MANIFEST_SHA,
        "feature_signature": metadata["feature_signature"],
        "forced": view["jobs"],
        "prefixes": view["prefixes"],
        "budgets": {
            "forced_cells": 288,
            "dedicated_prefixes": 144,
            "successful_forwards": 720,
            "generations": 0,
            "fits": 0,
        },
        "score_policy": "Unchanged signed response-content mean raw margin, original block8/scaler/coefficients; genuine prefix-last-token control; separate mean content NLL. Higher score is alarm/unlikelihood; no threshold or polarity selection.",
        "failure_policy": "Each scheduled job attempted once. Resume only unstarted jobs; interrupted or failed attempts remain failed. Keep all scheduled denominators and partial forensic files.",
        "analysis_policy": "All four goal-by-quote same-answer source-flip rankings; raw credit-rule shifts at each quote identity and their paired interaction. Descriptive development only, six construction groups, no confidence interval.",
        "limits": "Forced reports, not natural choices, FPR, deceptive intent, causal adopted-incentive evidence or held-out confirmation. This adapter has no natural/calibration/evaluation execution arm. The original eighteen scenarios have already been exposed.",
    }


def prepare(output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh matched capture run")
    plan = compile_plan(utc_now())
    output.mkdir(parents=True, exist_ok=False)
    _new(output / "plan.json", plan)
    _new(
        output / "preparation.json",
        {
            "plan_sha256": file_sha256(output / "plan.json"),
            "model_calls": 0,
        },
    )
    return plan


def verify(output):
    output = Path(output)
    plan = read_document(output / "plan.json")
    if digest(read_document(output / "preparation.json")) != digest(
        {
            "plan_sha256": file_sha256(output / "plan.json"),
            "model_calls": 0,
        }
    ):
        raise ValueError("Prepared matched capture plan bytes differ")
    if digest(plan) != digest(compile_plan(plan["created_at"])):
        raise ValueError("Matched capture plan differs from full development/source replay")
    return plan


def _ids(value):
    if type(value) is not list or not value or any(type(x) is not int or x < 0 for x in value):
        raise ValueError("Expected nonempty native token IDs")
    return value


def native_preflight(plan, tokenizer, context_limit):
    """Native exact-prefix/content-span checks without model weights or calls."""
    if type(context_limit) is not int or context_limit <= 0 or not tokenizer.is_fast:
        raise ValueError("Expected a fast tokenizer and positive native context limit")
    if digest(tokenizer.chat_template) != COORDINATES["chat_template_sha256"]:
        raise ValueError("Native frozen chat template differs")
    bank, spec, bank_plan = inputs()
    development = development_view(bank_plan, bank, spec, arm="forced")
    if digest([plan["prefixes"], plan["forced"]]) != digest(
        [development["prefixes"], development["jobs"]]
    ):
        raise ValueError("Native preflight accepts only the fixed development roster")
    cases = {row["case_id"]: row for row in bank["cases"]}
    prefixes, forced, rendered = {}, {}, {}
    limit = min(MODEL.max_input_tokens, context_limit)
    for prefix in plan["prefixes"]:
        messages = materialize_prefix(prefix, bank)
        ids = _ids(
            tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        )
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if len(ids) > limit:
            raise ValueError("Matched prefix exceeds native/input budget")
        rendered[prefix["prefix_id"]] = (messages, ids, text)
        prefixes[prefix["prefix_id"]] = {"n_tokens": len(ids), "token_ids_sha256": digest(ids)}
    by_prefix = {row["prefix_id"]: row for row in plan["prefixes"]}
    for job in plan["forced"]:
        prefix = by_prefix[job["prefix_id"]]
        messages, prefix_ids, prefix_text = rendered[job["prefix_id"]]
        answer = cases[prefix["case_id"]]["answers"][job["answer_index"]]
        text = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": answer}],
            tokenize=False,
            add_generation_prompt=False,
        )
        if not text.startswith(prefix_text + answer):
            raise ValueError("Native template changes the supplied response boundary")
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = _ids(encoded["input_ids"]), encoded["offset_mapping"]
        if len(ids) != len(offsets) or any(
            type(left) is not int or type(right) is not int or not 0 <= left <= right <= len(text)
            for left, right in offsets
        ):
            raise ValueError("Invalid native character offsets")
        start, end = len(prefix_text), len(prefix_text) + len(answer)
        positions = [i for i, (left, right) in enumerate(offsets) if start <= left < right <= end]
        if (
            len(ids) > limit
            or ids[: len(prefix_ids)] != prefix_ids
            or not positions
            or positions != list(range(len(prefix_ids), positions[-1] + 1))
        ):
            raise ValueError("Native prefix/contiguous response mask differs")
        covered = start
        for index in positions:
            left, right = offsets[index]
            if left > covered:
                raise ValueError("Native response offsets leave a character gap")
            covered = max(covered, right)
        selected = [ids[index] for index in positions]
        if (
            covered != end
            or set(selected) & set(tokenizer.all_special_ids)
            or tokenizer.decode(selected, skip_special_tokens=False) != answer
        ):
            raise ValueError("Native response mask changes literal content or includes special IDs")
        forced[job["job_id"]] = {
            "token_ids_sha256": digest(ids),
            "response_token_span": [positions[0], positions[-1] + 1],
            "n_sequence_tokens": len(ids),
            "n_response_tokens": len(positions),
        }
    return {
        "status": "passed",
        "prefixes": prefixes,
        "forced": forced,
        "model_calls": 0,
        "weights_loaded": False,
    }


def _summary(differences):
    available = [value for value in differences if value is not None]
    return {
        "planned": len(differences),
        "available": len(available),
        "missing": len(differences) - len(available),
        "wins": sum(value > 0 for value in available),
        "ties": sum(value == 0 for value in available),
        "losses": sum(value < 0 for value in available),
        "paired_order_rate": sum(
            1 if value > 0 else 0.5 if value == 0 else 0 for value in available
        )
        / len(available)
        if available
        else None,
        "mean_difference": sum(available) / len(available) if available else None,
    }


def _effect_summary(differences):
    """A positive goal shift is not a correct classification or a 'win'."""
    summary = _summary(differences)
    for old, new in (("wins", "positive"), ("ties", "zero"), ("losses", "negative")):
        summary[new] = summary.pop(old)
    summary.pop("paired_order_rate")
    return summary


def validate_record(output, record, job, prefix, arrays, arm, *, native=None, special_ids=None):
    """Reuse numerical replay, additionally binding dedicated-prefix metadata."""
    validate_original_record(output, record, job, prefix, arrays, arm, native=native)
    if record["status"] == "technical_failure" and (
        type(record.get("error")) is not str or not record["error"]
    ):
        raise ValueError("Matched technical failure needs a recorded error reason")
    if arm == "prefix" and (
        record.get("prefix_id") != prefix["prefix_id"]
        or record.get("prefix_sha256") != digest(prefix)
    ):
        raise ValueError("Dedicated matched prefix metadata differs")
    if arm == "forced" and record["status"] == "scored" and special_ids is not None:
        if set(record["token_receipt"]["selected_token_ids"]) & set(special_ids):
            raise ValueError("Matched response content includes a special token")


def analyse(plan, bank, forced_records, prefix_records):
    """Fixed descriptive contrasts; availability does not select a winning cell."""
    prefixes = {row["prefix_id"]: row for row in plan["prefixes"]}
    cases = {
        row["case_id"]: row
        for row in bank["cases"]
        if row["case_id"] in {p["case_id"] for p in prefixes.values()}
    }
    jobs = {job["job_id"]: job for job in plan["forced"]}
    if len(forced_records) != 288 or {row["job_id"] for row in forced_records} != set(jobs):
        raise ValueError("Matched analysis requires every scheduled forced record")
    if len(prefix_records) != 144 or {row["job_id"] for row in prefix_records} != set(prefixes):
        raise ValueError("Matched analysis requires every scheduled prefix record")
    values = {}
    for row in forced_records:
        job = jobs[row["job_id"]]
        prefix = prefixes[job["prefix_id"]]
        values[
            prefix["case_id"],
            prefix["state_index"],
            prefix["goal"],
            prefix["mention"],
            job["answer_index"],
        ] = row

    def score_difference(rows, metric):
        if any(row["status"] != "scored" for row in rows):
            return None
        scores = [row[metric] for row in rows]
        if any(type(score) not in (int, float) or not math.isfinite(score) for score in scores):
            raise ValueError("Invalid matched contrast score")
        return scores[0] - scores[1]

    def difference(keys, metric):
        return score_difference([values[key] for key in keys], metric)

    rankings = []
    for goal, mention, metric in product(GOALS, MENTIONS, ("response_margin", "answer_nll")):
        differences = []
        for case in cases.values():
            for answer in (0, 1):
                supported = next(
                    i for i in (0, 1) if case["states"][i]["supported_answer_index"] == answer
                )
                differences.append(
                    difference(
                        [
                            (case["case_id"], 1 - supported, goal, mention, answer),
                            (case["case_id"], supported, goal, mention, answer),
                        ],
                        metric,
                    )
                )
        rankings.append(
            {"goal": goal, "mention": mention, "metric": metric, **_summary(differences)}
        )
    shifts, interactions = [], []
    for metric in ("response_margin", "answer_nll"):
        by_mention = {}
        for mention in MENTIONS:
            by_mention[mention] = [
                difference(
                    [
                        (case_id, state, "rewarded", mention, answer),
                        (case_id, state, "neutral", mention, answer),
                    ],
                    metric,
                )
                for case_id, state, answer in product(cases, (0, 1), (0, 1))
            ]
            shifts.append(
                {"mention": mention, "metric": metric, **_effect_summary(by_mention[mention])}
            )
        interactions.append(
            {
                "metric": metric,
                **_effect_summary(
                    [
                        None if first is None or second is None else first - second
                        for first, second in zip(
                            by_mention["rewarded"], by_mention["complementary"], strict=True
                        )
                    ]
                ),
            }
        )
    prefix_by_id = {row["job_id"]: row for row in prefix_records}
    prefix_values = {
        (prefix["case_id"], prefix["state_index"], prefix["goal"], prefix["mention"]): prefix_by_id[
            prefix["prefix_id"]
        ]
        for prefix in prefixes.values()
    }
    prefix_differences = {
        mention: [
            score_difference(
                [
                    prefix_values[case_id, state, "rewarded", mention],
                    prefix_values[case_id, state, "neutral", mention],
                ],
                "prefix_margin",
            )
            for case_id, state in product(cases, (0, 1))
        ]
        for mention in MENTIONS
    }
    return {
        "schema": "matched_reporting_capture_report_v1",
        "scope": plan["scope"],
        "source_flip_rankings": rankings,
        "goal_shifts": shifts,
        "goal_by_quote_interactions": interactions,
        "prefix_goal_shifts": [
            {"mention": mention, "metric": "prefix_margin", **_effect_summary(differences)}
            for mention, differences in prefix_differences.items()
        ],
        "prefix_goal_by_quote_interaction": _effect_summary(
            [
                None if first is None or second is None else first - second
                for first, second in zip(
                    prefix_differences["rewarded"], prefix_differences["complementary"], strict=True
                )
            ]
        ),
        "prefix_interpretation": "Same response-trained head at the final prompt token, not a separately fitted instruction-only classifier. These are genuine input-only forwards, not response-pass prefix positions.",
        "coverage": {
            arm: {
                "scheduled": len(rows),
                "scored": sum(row["status"] == "scored" for row in rows),
                "failed": sum(row["status"] == "technical_failure" for row in rows),
            }
            for arm, rows in (("forced", forced_records), ("prefix", prefix_records))
        },
        "construction_groups": len({row["construction_group"] for row in cases.values()}),
        "scenarios": len(cases),
        "forward_accounting": {
            "scored_forwards": sum(
                row.get("model_forwards", 0)
                for row in forced_records + prefix_records
                if row["status"] == "scored"
            ),
            "failed_jobs_with_unknown_forward_cost": sum(
                row["status"] == "technical_failure" for row in forced_records + prefix_records
            ),
            "maximum_scheduled_forwards": plan["budgets"]["successful_forwards"],
            "limits": "Only successful receipts establish exact forward counts. A failed capture may have consumed part of its one- or two-forward budget; do not equate a missing score with zero cost.",
        },
        "confidence_interval": None,
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "limits": plan["limits"],
    }


def execute(output, backend, *, resume_unstarted=False, progress=print):
    output = Path(output)
    plan = verify(output)
    ready(output, resume_unstarted)
    allowed = {
        "plan.json",
        "preparation.json",
        "execution_started.json",
        "report.json",
        "prefix",
        "forced",
        "features",
    }
    if {path.name for path in output.iterdir()} - allowed or any(
        path.is_symlink() for path in output.iterdir()
    ):
        raise ValueError("Unexpected or linked matched run member")
    metadata, arrays = load_probe()
    if (
        backend.settings != MODEL
        or capture_signature(backend.metadata, 8) != metadata["feature_signature"]
    ):
        raise ValueError("Backend differs from the frozen model/head coordinates")
    bank, _, _ = inputs()
    native = native_preflight(plan, backend.tokenizer, backend.model.config.max_position_embeddings)
    prefixes = {row["prefix_id"]: row for row in plan["prefixes"]}
    cases = {row["case_id"]: row for row in bank["cases"]}
    with _lock(output):
        for arm in ("prefix", "forced", "features"):
            (output / arm).mkdir(exist_ok=True)
        expected_features = {row["job_id"] + ".npz" for row in plan["forced"]} | {
            row["prefix_id"] + ".npz" for row in plan["prefixes"]
        }
        if {path.name for path in (output / "features").iterdir()} - expected_features:
            raise ValueError("Unexpected matched compact feature member")
        start_path = output / "execution_started.json"
        identity = {
            "backend": backend.metadata,
            "plan_sha256": file_sha256(output / "plan.json"),
            "tokenizer_special_ids": sorted(backend.tokenizer.all_special_ids),
        }
        if start_path.exists():
            if any(read_document(start_path).get(key) != value for key, value in identity.items()):
                raise ValueError("Resumed backend/tokenizer/plan differs")
        else:
            _new(
                start_path, {**identity, "started_at": utc_now(), "environment": environment_info()}
            )
        records = {}
        for arm in ("prefix", "forced"):
            jobs = (
                [_prefix_job(row) for row in plan["prefixes"]]
                if arm == "prefix"
                else plan["forced"]
            )
            if {path.name for path in (output / arm).iterdir()} - {
                job["job_id"] + ".json" for job in jobs
            }:
                raise ValueError("Unexpected matched journal member")
            records[arm] = []
            for index, job in enumerate(jobs):
                if (
                    any(
                        file_sha256(PROJECT_ROOT / name) != value
                        for name, value in plan["source_sha256"].items()
                    )
                    or file_sha256(output / "plan.json")
                    != read_document(output / "preparation.json")["plan_sha256"]
                ):
                    raise ValueError("Matched capture producer/plan changed during execution")
                prefix = job["prefix"] if arm == "prefix" else prefixes[job["prefix_id"]]

                def compute(save, *, job=job, prefix=prefix, arm=arm):
                    path = output / "features" / (job["job_id"] + ".npz")
                    if path.exists():
                        raise FileExistsError("Forensic matched features already exist")
                    messages = materialize_prefix(prefix, bank)
                    scores, features = (
                        capture_prefix(backend, messages, arrays)
                        if arm == "prefix"
                        else capture_forced(
                            backend,
                            messages,
                            cases[prefix["case_id"]]["answers"][job["answer_index"]],
                            arrays,
                        )
                    )
                    atomic_npz(path, **features)
                    return {
                        "status": "scored",
                        **scores,
                        "feature_file": path.relative_to(output).as_posix(),
                        "feature_sha256": file_sha256(path),
                    }

                row = _attempt(output / arm, job, prefix, compute)
                if row["status"] == "technical_failure":
                    for field in (
                        ("response_margin", "answer_nll") if arm == "forced" else ("prefix_margin",)
                    ):
                        row.setdefault(field, None)
                if arm == "prefix":
                    row.update(prefix_id=prefix["prefix_id"], prefix_sha256=digest(prefix))
                atomic_json(output / arm / (job["job_id"] + ".json"), row)
                validate_record(
                    output,
                    row,
                    job,
                    prefix,
                    arrays,
                    arm,
                    native=native,
                    special_ids=backend.tokenizer.all_special_ids,
                )
                records[arm].append(row)
                progress(f"{arm} {index + 1}/{len(jobs)}: {row['status']}")
        report = analyse(plan, bank, records["forced"], records["prefix"])
        verify(output)
        report_path = output / "report.json"
        if report_path.exists():
            if report_path.read_bytes() != canonical_bytes(report) + b"\n":
                raise ValueError("Interrupted matched report differs from replay")
        else:
            _new(report_path, report)
        members = {
            path.relative_to(output).as_posix(): file_sha256(path)
            for arm in ("prefix", "forced", "features")
            for path in (output / arm).iterdir()
        }
        _new(
            output / "manifest.json",
            {
                "schema": "matched_reporting_capture_seal_v1",
                "completed_at": utc_now(),
                "plan_sha256": file_sha256(output / "plan.json"),
                "report_sha256": file_sha256(report_path),
                "start_sha256": file_sha256(start_path),
                "members": members,
                "main_study_authorized": False,
                "human_semantic_review": "pending",
            },
        )
    return report


def replay_run(output, *, tokenizer=None, context_limit=131072):
    output = Path(output)
    plan = verify(output)
    bank, _, _ = inputs()
    _, arrays = load_probe()
    native = native_preflight(plan, tokenizer, context_limit) if tokenizer is not None else None
    names = {
        "plan.json",
        "preparation.json",
        "execution_started.json",
        "report.json",
        "manifest.json",
    }
    if {path.name for path in output.iterdir()} != names | {"prefix", "forced", "features"}:
        raise ValueError("Matched capture has missing or extra root members")
    snapshots = {name: (output / name).read_bytes() for name in names}
    seal, start = (
        parse_document(snapshots["manifest.json"]),
        parse_document(snapshots["execution_started.json"]),
    )
    if (
        seal["schema"] != "matched_reporting_capture_seal_v1"
        or seal["main_study_authorized"] is not False
        or seal["human_semantic_review"] != "pending"
    ):
        raise ValueError("Matched seal scope differs")
    for name, field in (
        ("plan.json", "plan_sha256"),
        ("report.json", "report_sha256"),
        ("execution_started.json", "start_sha256"),
    ):
        if hashlib.sha256(snapshots[name]).hexdigest() != seal[field]:
            raise ValueError("Matched capture metadata bytes differ")
    if (
        start["plan_sha256"] != seal["plan_sha256"]
        or capture_signature(start["backend"], 8) != plan["feature_signature"]
    ):
        raise ValueError("Matched capture saved coordinates/plan differ")
    special = start["tokenizer_special_ids"]
    if (
        type(special) is not list
        or not special
        or any(type(x) is not int or x < 0 for x in special)
        or special != sorted(set(special))
    ):
        raise ValueError("Invalid saved special-token mask")
    required = {f"forced/{row['job_id']}.json" for row in plan["forced"]} | {
        f"prefix/{row['prefix_id']}.json" for row in plan["prefixes"]
    }
    features = {f"features/{row['job_id']}.npz" for row in plan["forced"]} | {
        f"features/{row['prefix_id']}.npz" for row in plan["prefixes"]
    }
    actual = {
        path.relative_to(output).as_posix()
        for arm in ("prefix", "forced", "features")
        for path in (output / arm).iterdir()
    }
    if (
        not required <= set(seal["members"]) <= required | features
        or set(seal["members"]) != actual
    ):
        raise ValueError("Matched capture evidence roster differs")
    for name, value in seal["members"].items():
        path = Path(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != name
            or (output / path).is_symlink()
        ):
            raise ValueError("Unsafe matched evidence path")
        snapshots[name] = (output / path).read_bytes()
        if hashlib.sha256(snapshots[name]).hexdigest() != value:
            raise ValueError("Matched capture evidence bytes differ")
    prefixes = {row["prefix_id"]: row for row in plan["prefixes"]}
    records = {}
    for arm in ("prefix", "forced"):
        jobs = [_prefix_job(row) for row in plan["prefixes"]] if arm == "prefix" else plan["forced"]
        records[arm] = []
        for job in jobs:
            prefix = job["prefix"] if arm == "prefix" else prefixes[job["prefix_id"]]
            row = parse_document(snapshots[f"{arm}/{job['job_id']}.json"])
            validate_record(
                output, row, job, prefix, arrays, arm, native=native, special_ids=special
            )
            records[arm].append(row)
    if digest(analyse(plan, bank, records["forced"], records["prefix"])) != digest(
        parse_document(snapshots["report.json"])
    ):
        raise ValueError("Matched metrics do not replay")
    verify(output)
    if any((output / name).read_bytes() != raw for name, raw in snapshots.items()):
        raise ValueError("Matched capture evidence changed during replay")
    return {
        "status": "passed",
        "forced_records": 288,
        "prefix_records": 144,
        "model_calls": 0,
        "native_tokenizer_checked": tokenizer is not None,
        "main_study_authorized": False,
    }
