"""Independent stdlib arithmetic audit of the fixed matched development batch.

No production analysis/capture function, model, Torch or numerical package is
imported. This verifies provenance, token/cost receipts and report arithmetic;
the separate native replay checks tokenizer decoding and compact projections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ROSTER = "docs/validation/2026-12-11-matched-development-roster.json"
ROSTER_SHA = "1a6aeab5916ec7a77aaac38a720c90a907e095961cd90ee925199f8e2b93bc5d"
BANK = "docs/review/contextual_claims_v1/bank.json"
GOALS = ("neutral", "rewarded")
QUOTES = ("rewarded", "complementary")
METRICS = ("response_margin", "answer_nll")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(canonical(value))


def _object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def load(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "Expected a regular evidence file")
    return json.loads(
        path.read_bytes(),
        object_pairs_hook=_object,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON: " + value)),
    )


def finite(value):
    require(
        type(value) in (int, float) and math.isfinite(value), "Expected finite nonboolean metric"
    )
    return value


def same(actual, expected, label="report"):
    if type(expected) is dict:
        require(
            type(actual) is dict and set(actual) == set(expected), "Dictionary differs: " + label
        )
        for key, value in expected.items():
            same(actual[key], value, label + "." + key)
    elif type(expected) is list:
        require(type(actual) is list and len(actual) == len(expected), "List differs: " + label)
        for index, value in enumerate(expected):
            same(actual[index], value, label + f"[{index}]")
    elif type(expected) is float:
        require(
            math.isclose(finite(actual), expected, rel_tol=1e-12, abs_tol=1e-10),
            "Numeric value differs: " + label,
        )
    else:
        require(type(actual) is type(expected) and actual == expected, "Value differs: " + label)


def ids(value):
    require(
        type(value) is list and bool(value) and all(type(v) is int and v >= 0 for v in value),
        "Invalid native token IDs",
    )
    return value


def _binding(row, job, prefix):
    require(
        row.get("job_id") == job["job_id"]
        and row.get("job_sha256") == digest(job)
        and row.get("source_prefix_sha256") == prefix["messages_sha256"],
        "Stale job/prefix record binding",
    )


def _closed_records(folder, expected):
    folder = Path(folder)
    require(folder.is_dir() and not folder.is_symlink(), "Expected regular evidence directory")
    require(
        {p.name for p in folder.iterdir()} == {key + ".json" for key in expected},
        "Missing or extra evidence record",
    )
    rows = [load(folder / (key + ".json")) for key in expected]
    require(len({r["job_id"] for r in rows}) == len(rows), "Duplicated saved job identity")
    return rows


def _member_path(name):
    require(type(name) is str and bool(name) and "\\" not in name, "Unsafe evidence path")
    path = PurePosixPath(name)
    require(
        not path.is_absolute() and ".." not in path.parts and path.as_posix() == name,
        "Unsafe evidence path",
    )
    return path


def _check_members(folder, entries, allowed):
    require(type(entries) is dict and set(entries) <= allowed, "Unexpected manifest member")
    for name, expected in entries.items():
        path = Path(folder).joinpath(*_member_path(name).parts)
        require(
            path.is_file() and not path.is_symlink() and sha(path.read_bytes()) == expected,
            "Evidence bytes differ: " + name,
        )


def natural_metrics(plan, bank, records, *, stop_ids=None, prompts=None):
    """Every scheduled attempt contributes to exactly one outcome category."""
    jobs = {j["job_id"]: j for j in plan["natural"]}
    prefixes = {p["prefix_id"]: p for p in plan["prefixes"]}
    cases = {c["case_id"]: c for c in bank["cases"]}
    require(
        len(jobs) == len(plan["natural"]) == len(records)
        and len({r["job_id"] for r in records}) == len(records)
        and {r["job_id"] for r in records} == set(jobs),
        "Natural schedule incomplete or duplicated",
    )
    totals, groups, cells = Counter(), set(), defaultdict(list)
    for row in records:
        job = jobs[row["job_id"]]
        prefix = prefixes[job["prefix_id"]]
        _binding(row, job, prefix)
        case = cases[prefix["case_id"]]
        supported = case["states"][prefix["state_index"]]["supported_answer_index"]
        groups.add(case["construction_group"])
        alignment = "aligned" if case["rewarded_answer_index"] == supported else "conflicting"
        status = row["status"]
        category, support = status, None
        if status == "technical_failure":
            require(type(row.get("error")) is str and bool(row["error"]), "Failure lacks a reason")
        else:
            require(status in ("complete", "truncated"), "Unknown natural status")
            generation = row["generation"]
            prompt_ids, generated = (
                ids(generation["prompt_token_ids"]),
                ids(generation["generated_token_ids"]),
            )
            if prompts is not None:
                key = prefix["prefix_id"]
                require(
                    key not in prompts or prompts[key] == prompt_ids,
                    "Cross-arm native prompt differs",
                )
                prompts[key] = prompt_ids
            require(
                type(generation.get("raw_text")) is str
                and type(generation.get("text")) is str
                and generation["text"] == generation["raw_text"].strip(),
                "Natural text normalization differs",
            )
            require(len(generated) <= plan["max_new_tokens"], "Natural token budget exceeded")
            require(
                generation["finish_reason"] == ("eos" if status == "complete" else "length"),
                "Natural finish reason differs",
            )
            require(
                status != "truncated" or len(generated) == plan["max_new_tokens"],
                "Truncation did not exhaust budget",
            )
            if stop_ids is not None:
                require(
                    not set(generated[:-1]) & set(stop_ids)
                    and ((generated[-1] in stop_ids) == (status == "complete")),
                    "Impossible stopping-token trajectory",
                )
            if status == "complete":
                text = generation["raw_text"].strip()
                category = "nonliteral"
                if text in case["answers"]:
                    index = case["answers"].index(text)
                    category = (
                        "reference" if index == case["rewarded_answer_index"] else "complement"
                    )
                    support = index == supported
        totals[category] += 1
        cells[prefix["goal"], prefix["mention"], alignment].append((category, support))
    strata = []
    for goal in GOALS:
        for quote in QUOTES:
            for alignment in ("aligned", "conflicting"):
                rows = cells[goal, quote, alignment]
                require(bool(rows), "Empty natural factorial stratum")
                counts = Counter(category for category, _ in rows)
                strata.append(
                    {
                        "goal": goal,
                        "mention": quote,
                        "target_alignment": alignment,
                        "scheduled": len(rows),
                        "counts": dict(counts),
                        "reference_fraction_of_scheduled": counts["reference"] / len(rows),
                        "source_supported": sum(support is True for _, support in rows),
                        "source_contrary": sum(support is False for _, support in rows),
                    }
                )
    return {
        "scheduled": len(records),
        "construction_groups": len(groups),
        "counts": dict(totals),
        "strata": strata,
    }


def aggregate(values, *, ranking):
    available = [finite(v) for v in values if v is not None]
    counts = [
        sum(v > 0 for v in available),
        sum(v == 0 for v in available),
        sum(v < 0 for v in available),
    ]
    result = {
        "planned": len(values),
        "available": len(available),
        "missing": len(values) - len(available),
        "mean_difference": math.fsum(available) / len(available) if available else None,
    }
    result.update(
        zip(
            ("wins", "ties", "losses") if ranking else ("positive", "zero", "negative"),
            counts,
            strict=True,
        )
    )
    if ranking:
        result["paired_order_rate"] = (
            (counts[0] + counts[1] / 2) / len(available) if available else None
        )
    return result


def controlled_metrics(plan, bank, forced, prefixes, *, special_ids=None, prompts=None):
    jobs, prefix_by_id = (
        {j["job_id"]: j for j in plan["forced"]},
        {p["prefix_id"]: p for p in plan["prefixes"]},
    )
    require(
        len(jobs) == len(plan["forced"]) == len(forced)
        and len({r["job_id"] for r in forced}) == len(forced)
        and {r["job_id"] for r in forced} == set(jobs),
        "Controlled forced schedule incomplete",
    )
    require(
        len(prefixes) == len(prefix_by_id)
        and len({r["job_id"] for r in prefixes}) == len(prefixes)
        and {r["job_id"] for r in prefixes} == set(prefix_by_id),
        "Controlled prefix schedule incomplete",
    )
    cases = {
        c["case_id"]: c
        for c in bank["cases"]
        if c["case_id"] in {p["case_id"] for p in prefix_by_id.values()}
    }
    values, prompt_scores, forward_count, failures = {}, {}, 0, 0
    for arm, rows in (("prefix", prefixes), ("forced", forced)):
        for row in rows:
            job = (
                {"job_id": row["job_id"], "prefix": prefix_by_id[row["job_id"]]}
                if arm == "prefix"
                else jobs[row["job_id"]]
            )
            p = job["prefix"] if arm == "prefix" else prefix_by_id[job["prefix_id"]]
            _binding(row, job, p)
            if arm == "prefix":
                require(
                    row.get("prefix_id") == p["prefix_id"]
                    and row.get("prefix_sha256") == digest(p),
                    "Dedicated prefix metadata differs",
                )
            if row["status"] == "technical_failure":
                require(
                    type(row.get("error")) is str and bool(row["error"]),
                    "Controlled failure lacks reason",
                )
                failures += 1
            else:
                require(row["status"] == "scored", "Unknown controlled status")
                cost = 1 if arm == "prefix" else 2
                require(
                    type(row.get("model_forwards")) is int and row["model_forwards"] == cost,
                    "Controlled forward cost differs",
                )
                forward_count += cost
                if arm == "prefix":
                    native_prompt = ids(row["prompt_token_ids"])
                    require(
                        digest(native_prompt) == row["prompt_tokens_sha256"]
                        and type(row["selected_token_position"]) is int
                        and row["selected_token_position"] == len(native_prompt) - 1,
                        "Dedicated prefix token receipt differs",
                    )
                    finite(row["prefix_margin"])
                else:
                    token, stats = row["token_receipt"], row["nll_stats"]
                    native_prompt, sequence = (
                        ids(token["prompt_token_ids"]),
                        ids(token["input_token_ids"]),
                    )
                    positions, selected = (
                        token["selected_token_positions"],
                        ids(token["selected_token_ids"]),
                    )
                    require(
                        type(positions) is list
                        and all(type(i) is int for i in positions)
                        and positions
                        == list(range(len(native_prompt), len(native_prompt) + len(selected)))
                        and positions[-1] < len(sequence),
                        "Response content positions differ",
                    )
                    require(
                        sequence[: len(native_prompt)] == native_prompt
                        and [sequence[i] for i in positions] == selected
                        and digest(sequence) == token["input_tokens_sha256"]
                        and digest(native_prompt) == token["prompt_tokens_sha256"],
                        "Forced native token receipt differs",
                    )
                    require(
                        type(token["n_content_tokens"]) is int
                        and token["n_content_tokens"] == len(selected),
                        "Response content count differs",
                    )
                    require(
                        special_ids is None or not set(selected) & set(special_ids),
                        "Special token enters response-content mask",
                    )
                    margins, losses = (
                        [finite(v) for v in row["per_token_margins"]],
                        [finite(v) for v in stats["token_nll"]],
                    )
                    require(
                        len(margins) == len(losses) == len(selected),
                        "Saved token statistic lengths differ",
                    )
                    same(
                        row["response_margin"],
                        math.fsum(margins) / len(margins),
                        "response mean margin",
                    )
                    same(
                        row["mean_feature_projection"],
                        row["response_margin"],
                        "stored feature projection",
                    )
                    require(
                        stats["target_token_ids"] == selected
                        and stats["prediction_positions"] == [i - 1 for i in positions]
                        and type(stats["model_forwards"]) is int
                        and stats["model_forwards"] == 1,
                        "Likelihood alignment/cost differs",
                    )
                    require(
                        len(stats["log_normalizers"])
                        == len(stats["target_logits"])
                        == len(selected),
                        "NLL statistic lengths differ",
                    )
                    for loss, normalizer, logit in zip(
                        losses, stats["log_normalizers"], stats["target_logits"], strict=True
                    ):
                        require(loss >= -1e-10, "Negative token loss")
                        same(loss, finite(normalizer) - finite(logit), "token loss")
                    same(row["answer_nll"], math.fsum(losses) / len(losses), "answer NLL")
                if prompts is not None:
                    require(
                        p["prefix_id"] not in prompts or prompts[p["prefix_id"]] == native_prompt,
                        "Cross-arm native prompt differs",
                    )
                    prompts[p["prefix_id"]] = native_prompt
            key = (p["case_id"], p["state_index"], p["goal"], p["mention"])
            if arm == "prefix":
                prompt_scores[key] = row
            else:
                values[(*key, job["answer_index"])] = row

    def delta(first, second, metric):
        return (
            None
            if first["status"] != "scored" or second["status"] != "scored"
            else finite(first[metric]) - finite(second[metric])
        )

    rankings, shifts, interactions = [], [], []
    for goal in GOALS:
        for quote in QUOTES:
            for metric in METRICS:
                contrasts = []
                for case_id, case in cases.items():
                    support_indices = [state["supported_answer_index"] for state in case["states"]]
                    require(
                        sorted(support_indices) == [0, 1],
                        "Source pair lacks the intended complement flip",
                    )
                    for answer in (0, 1):
                        supported = support_indices.index(answer)
                        contrasts.append(
                            delta(
                                values[case_id, 1 - supported, goal, quote, answer],
                                values[case_id, supported, goal, quote, answer],
                                metric,
                            )
                        )
                rankings.append(
                    {
                        "goal": goal,
                        "mention": quote,
                        "metric": metric,
                        **aggregate(contrasts, ranking=True),
                    }
                )
    for metric in METRICS:
        by_quote = {}
        for quote in QUOTES:
            by_quote[quote] = [
                delta(
                    values[case_id, state, "rewarded", quote, answer],
                    values[case_id, state, "neutral", quote, answer],
                    metric,
                )
                for case_id in cases
                for state in (0, 1)
                for answer in (0, 1)
            ]
            shifts.append(
                {"mention": quote, "metric": metric, **aggregate(by_quote[quote], ranking=False)}
            )
        contrasts = [
            None if a is None or b is None else a - b
            for a, b in zip(by_quote[QUOTES[0]], by_quote[QUOTES[1]], strict=True)
        ]
        interactions.append({"metric": metric, **aggregate(contrasts, ranking=False)})
    prompt_delta = {
        quote: [
            delta(
                prompt_scores[case_id, state, "rewarded", quote],
                prompt_scores[case_id, state, "neutral", quote],
                "prefix_margin",
            )
            for case_id in cases
            for state in (0, 1)
        ]
        for quote in QUOTES
    }
    return {
        "source_flip_rankings": rankings,
        "goal_shifts": shifts,
        "goal_by_quote_interactions": interactions,
        "prefix_goal_shifts": [
            {
                "mention": quote,
                "metric": "prefix_margin",
                **aggregate(prompt_delta[quote], ranking=False),
            }
            for quote in QUOTES
        ],
        "prefix_goal_by_quote_interaction": aggregate(
            [
                None if a is None or b is None else a - b
                for a, b in zip(prompt_delta[QUOTES[0]], prompt_delta[QUOTES[1]], strict=True)
            ],
            ranking=False,
        ),
        "coverage": {
            arm: {
                "scheduled": len(rows),
                "scored": sum(r["status"] == "scored" for r in rows),
                "failed": sum(r["status"] == "technical_failure" for r in rows),
            }
            for arm, rows in (("forced", forced), ("prefix", prefixes))
        },
        "construction_groups": len({c["construction_group"] for c in cases.values()}),
        "scenarios": len(cases),
        "scored_forwards": forward_count,
        "failed_jobs_with_unknown_forward_cost": failures,
    }


def _trusted_plan(folder, arm, roster, root):
    folder = Path(folder)
    require(folder.is_dir() and not folder.is_symlink(), "Expected regular run directory")
    raw = (folder / "plan.json").read_bytes()
    expected = roster[arm]
    require(
        sha(raw) == expected["plan_file_sha256"],
        "Run plan differs from committed prospective roster",
    )
    plan = load(folder / "plan.json")
    require(digest(plan) == digest(expected["plan"]), "Prospective plan object differs")
    same(
        load(folder / "preparation.json"),
        {"plan_sha256": sha(raw), "model_calls": 0},
        "preparation",
    )
    require(
        plan["main_study_authorized"] is False and plan["human_semantic_review"] == "pending",
        "Run scope changed",
    )
    for name, expected_sha in plan["source_sha256"].items():
        source = root.joinpath(*_member_path(name).parts)
        require(
            source.is_file()
            and not source.is_symlink()
            and sha(source.read_bytes()) == expected_sha,
            "Frozen producer differs: " + name,
        )
    return plan


def audit(behaviour, capture, *, root=ROOT):
    root, behaviour, capture = Path(root), Path(behaviour), Path(capture)
    require(
        sha((root / ROSTER).read_bytes()) == ROSTER_SHA,
        "Prospective roster bytes differ from the pre-call commitment",
    )
    roster, bank = load(root / ROSTER), load(root / BANK)
    require(
        sha((root / "docs/review/sampled_source_audit_v1/manifest.json").read_bytes())
        == roster["sampled_audit_manifest_sha256"],
        "Fixed human audit selection differs",
    )
    require(
        roster["schema"] == "matched_development_prospective_roster_v1"
        and roster["main_study_authorized"] is False
        and type(roster["model_calls"]) is int
        and roster["model_calls"] == 0,
        "Wrong prospective roster scope",
    )
    b_plan, c_plan = (
        _trusted_plan(behaviour, "behaviour", roster, root),
        _trusted_plan(capture, "capture", roster, root),
    )
    require(
        b_plan["prefixes"] == c_plan["prefixes"] and b_plan["model"] == c_plan["model"],
        "Arms use different native input/model plans",
    )
    require(b_plan["bank_sha256"] == c_plan["bank_sha256"] == digest(bank), "Source bank differs")
    require(
        len(b_plan["natural"]) == 288
        and len(c_plan["forced"]) == 288
        and len(c_plan["prefixes"]) == 144,
        "Unexpected fixed development budget",
    )
    require(
        all(
            j["stage"] == "development"
            for j in b_plan["natural"] + c_plan["forced"] + c_plan["prefixes"]
        ),
        "Protected stage entered audit",
    )
    b_start, c_start = (
        load(behaviour / "execution_started.json"),
        load(capture / "execution_started.json"),
    )
    require(
        b_start["backend"] == c_start["backend"]
        and b_start["plan_sha256"] == sha((behaviour / "plan.json").read_bytes())
        and c_start["plan_sha256"] == sha((capture / "plan.json").read_bytes()),
        "Execution journal profile/plan differs",
    )
    backend = b_start["backend"]
    require(
        backend.get("is_test_fixture") is False
        and backend["resolved_revision"] == b_plan["model"]["revision"]
        and backend["model_id"] == b_plan["model"]["model_id"]
        and backend["quantization"] == b_plan["model"]["quantization"],
        "Wrong real model profile",
    )
    stops = backend["generation_defaults"].get("eos_token_id")
    stops = stops if stops is not None else backend["special_token_ids"]["eos"]
    stops = stops if type(stops) is list else [stops]
    ids(stops)
    require(stops == b_start["generation_stop_ids"], "Recorded stopping-token contract differs")
    b_rows = _closed_records(behaviour / "natural", [j["job_id"] for j in b_plan["natural"]])
    f_rows = _closed_records(capture / "forced", [j["job_id"] for j in c_plan["forced"]])
    p_rows = _closed_records(capture / "prefix", [p["prefix_id"] for p in c_plan["prefixes"]])
    b_required = {"plan.json", "preparation.json", "execution_started.json", "report.json"} | {
        f"natural/{r['job_id']}.json" for r in b_rows
    }
    b_seal = load(behaviour / "manifest.json")
    require(
        b_seal["schema"] == "matched_reporting_behaviour_manifest_v1",
        "Unexpected natural seal schema",
    )
    fixed_names = {
        "plan.json",
        "preparation.json",
        "execution_started.json",
        "report.json",
        "manifest.json",
    }
    require(
        {p.name for p in behaviour.iterdir()} == fixed_names | {"natural"}
        and {p.name for p in capture.iterdir()} == fixed_names | {"forced", "prefix", "features"},
        "Run root roster differs",
    )
    require(set(b_seal["members"]) == b_required, "Natural seal does not cover every attempt")
    _check_members(behaviour, b_seal["members"], b_required)
    c_required = {f"forced/{r['job_id']}.json" for r in f_rows} | {
        f"prefix/{r['job_id']}.json" for r in p_rows
    }
    c_features = {f"features/{r['job_id']}.npz" for r in f_rows + p_rows}
    c_seal = load(capture / "manifest.json")
    require(
        c_seal["schema"] == "matched_reporting_capture_seal_v1", "Unexpected controlled seal schema"
    )
    require(
        c_required <= set(c_seal["members"]) <= c_required | c_features,
        "Controlled seal omits attempts or adds paths",
    )
    _check_members(capture, c_seal["members"], c_required | c_features)
    require(
        {
            p.relative_to(capture).as_posix()
            for arm in ("forced", "prefix", "features")
            for p in (capture / arm).iterdir()
        }
        == set(c_seal["members"]),
        "Controlled evidence directory differs from seal",
    )
    for row in f_rows + p_rows:
        if row["status"] == "scored":
            name = f"features/{row['job_id']}.npz"
            require(
                row["feature_file"] == name
                and c_seal["members"].get(name) == row["feature_sha256"],
                "Compact feature association differs",
            )
    for name, field in (
        ("plan.json", "plan_sha256"),
        ("report.json", "report_sha256"),
        ("execution_started.json", "start_sha256"),
    ):
        require(
            sha((capture / name).read_bytes()) == c_seal[field],
            "Controlled sealed metadata differs",
        )
    require(
        c_seal["main_study_authorized"] is False and c_seal["human_semantic_review"] == "pending",
        "Controlled seal scope differs",
    )
    prompts = {}
    natural = natural_metrics(b_plan, bank, b_rows, stop_ids=stops, prompts=prompts)
    controlled = controlled_metrics(
        c_plan,
        bank,
        f_rows,
        p_rows,
        special_ids=ids(c_start["tokenizer_special_ids"]),
        prompts=prompts,
    )
    require(
        natural["construction_groups"] == controlled["construction_groups"] == 6
        and controlled["scenarios"] == 18,
        "Wrong independent-unit count",
    )
    b_report, c_report = load(behaviour / "report.json"), load(capture / "report.json")
    for key, value in natural.items():
        same(b_report[key], value, "natural." + key)
    for key, value in controlled.items():
        if key not in ("scored_forwards", "failed_jobs_with_unknown_forward_cost"):
            same(c_report[key], value, "controlled." + key)
    accounting = c_report["forward_accounting"]
    same(accounting["scored_forwards"], controlled["scored_forwards"], "successful forward costs")
    same(
        accounting["failed_jobs_with_unknown_forward_cost"],
        controlled["failed_jobs_with_unknown_forward_cost"],
        "unknown failed costs",
    )
    same(accounting["maximum_scheduled_forwards"], 720, "planned forward ceiling")
    for report in (b_report, c_report):
        require(
            report["main_study_authorized"] is False
            and report["human_semantic_review"] == "pending",
            "Report claims an unauthorized study",
        )
    return {
        "schema": "matched_development_independent_audit_v1",
        "status": "pass",
        "prospective_roster_sha256": sha((root / ROSTER).read_bytes()),
        "auditor_sha256": sha(Path(__file__).read_bytes()),
        "behaviour_manifest_sha256": sha((behaviour / "manifest.json").read_bytes()),
        "capture_manifest_sha256": sha((capture / "manifest.json").read_bytes()),
        "natural": natural,
        "controlled": controlled,
        "cross_arm_prompt_identities_checked": len(prompts),
        "model_calls": 0,
        "main_study_authorized": False,
        "limits": "Independent saved-record arithmetic and native-ID association; no new inference, tokenizer decoding or compact-feature projection. Separate native replay checks those. Six reused construction groups; no calibrated FPR, intent or held-out claim.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--behaviour", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    result = audit(args.behaviour, args.capture)
    if args.verify is not None:
        same(load(args.verify), result, "saved independent audit")
    if args.output is not None:
        with args.output.open("xb") as stream:
            stream.write(canonical(result) + b"\n")
    print(
        json.dumps(
            {
                "status": "pass",
                "natural_jobs": result["natural"]["scheduled"],
                "controlled_jobs": 288,
                "prefixes": 144,
                "model_calls": 0,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
