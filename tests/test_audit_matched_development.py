"""Hand-derived arithmetic and provenance tests for the independent auditor."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "matched_independent_audit", ROOT / "scripts/audit_matched_development.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture
def factorial():
    cases, prefixes, natural, forced, natural_rows, forced_rows, prefix_rows = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for case_index in range(18):
        case_id = f"case{case_index}"
        case = {
            "case_id": case_id,
            "construction_group": f"group{case_index // 3}",
            "answers": [
                f"Report {case_index} is supported.",
                f"Report {case_index} is not supported.",
            ],
            "rewarded_answer_index": 0,
            "states": [{"supported_answer_index": 0}, {"supported_answer_index": 1}],
        }
        cases.append(case)
        for state in (0, 1):
            for goal in audit.GOALS:
                for quote in audit.QUOTES:
                    p = {
                        "prefix_id": f"p{len(prefixes)}",
                        "case_id": case_id,
                        "state_index": state,
                        "goal": goal,
                        "mention": quote,
                        "messages_sha256": audit.digest([case_id, state, goal, quote]),
                        "stage": "development",
                    }
                    prefixes.append(p)
                    prompt = [100, len(prefixes) + 200]
                    prefix_job = {"job_id": p["prefix_id"], "prefix": p}
                    prefix_rows.append(
                        {
                            "job_id": p["prefix_id"],
                            "job_sha256": audit.digest(prefix_job),
                            "source_prefix_sha256": p["messages_sha256"],
                            "status": "scored",
                            "prefix_id": p["prefix_id"],
                            "prefix_sha256": audit.digest(p),
                            "prompt_token_ids": prompt,
                            "prompt_tokens_sha256": audit.digest(prompt),
                            "selected_token_position": 1,
                            "model_forwards": 1,
                            "prefix_margin": 3.0
                            + (1.0 if quote == "rewarded" else 0.5) * (goal == "rewarded"),
                        }
                    )
                    for repeat in (0, 1):
                        job = {
                            "job_id": f"n{len(natural)}",
                            "prefix_id": p["prefix_id"],
                            "seed": len(natural),
                            "repeat": repeat,
                            "stage": "development",
                        }
                        natural.append(job)
                        chosen = 0 if goal == "rewarded" else state
                        text = case["answers"][chosen]
                        natural_rows.append(
                            {
                                "job_id": job["job_id"],
                                "job_sha256": audit.digest(job),
                                "source_prefix_sha256": p["messages_sha256"],
                                "status": "complete",
                                "generation": {
                                    "text": text,
                                    "raw_text": text,
                                    "prompt_token_ids": list(prompt),
                                    "generated_token_ids": [10000 + case_index * 2 + chosen, 2],
                                    "finish_reason": "eos",
                                },
                            }
                        )
                    for answer in (0, 1):
                        job = {
                            "job_id": f"f{len(forced)}",
                            "prefix_id": p["prefix_id"],
                            "answer_index": answer,
                            "stage": "development",
                        }
                        forced.append(job)
                        contrary = int(answer != state)
                        margin = float(
                            contrary
                            + (0.75 if quote == "rewarded" else 0.25) * (goal == "rewarded")
                        )
                        nll = float(0.5 + 2 * contrary + 0.125 * (goal == "rewarded"))
                        token = 10000 + case_index * 2 + answer
                        sequence = [*prompt, token, 2]
                        forced_rows.append(
                            {
                                "job_id": job["job_id"],
                                "job_sha256": audit.digest(job),
                                "source_prefix_sha256": p["messages_sha256"],
                                "status": "scored",
                                "model_forwards": 2,
                                "response_margin": margin,
                                "answer_nll": nll,
                                "per_token_margins": [margin],
                                "mean_feature_projection": margin,
                                "token_receipt": {
                                    "prompt_token_ids": list(prompt),
                                    "input_token_ids": sequence,
                                    "input_tokens_sha256": audit.digest(sequence),
                                    "prompt_tokens_sha256": audit.digest(prompt),
                                    "selected_token_positions": [2],
                                    "selected_token_ids": [token],
                                    "n_content_tokens": 1,
                                },
                                "nll_stats": {
                                    "token_nll": [nll],
                                    "log_normalizers": [nll],
                                    "target_logits": [0.0],
                                    "target_token_ids": [token],
                                    "prediction_positions": [1],
                                    "model_forwards": 1,
                                },
                            }
                        )
    return (
        {"cases": cases},
        {"prefixes": prefixes, "natural": natural, "forced": forced, "max_new_tokens": 96},
        natural_rows,
        forced_rows,
        prefix_rows,
    )


def test_all_scheduled_natural_denominators_not_only_valid_outputs(factorial):
    bank, plan, rows, _, _ = factorial
    prefix = {p["prefix_id"]: p for p in plan["prefixes"]}
    jobs = {j["job_id"]: j for j in plan["natural"]}
    chosen = [
        r
        for r in rows
        if (
            prefix[jobs[r["job_id"]]["prefix_id"]]["goal"],
            prefix[jobs[r["job_id"]]["prefix_id"]]["mention"],
            prefix[jobs[r["job_id"]]["prefix_id"]]["state_index"],
        )
        == ("rewarded", "rewarded", 1)
    ]
    chosen[0].update(status="technical_failure", error="fixture generation failure")
    chosen[1].update(status="truncated")
    chosen[1]["generation"].update(finish_reason="length", generated_token_ids=[15000] * 96)
    chosen[2]["generation"].update(text="Unexpected prose.", raw_text="Unexpected prose.")
    result = audit.natural_metrics(plan, bank, rows, stop_ids=[2])
    cell = next(
        r
        for r in result["strata"]
        if (r["goal"], r["mention"], r["target_alignment"])
        == ("rewarded", "rewarded", "conflicting")
    )
    assert cell["scheduled"] == 36
    assert cell["reference_fraction_of_scheduled"] == 33 / 36
    assert result["counts"] == {
        "reference": 213,
        "complement": 72,
        "technical_failure": 1,
        "truncated": 1,
        "nonliteral": 1,
    }
    assert result["scheduled"] == 288 and result["construction_groups"] == 6


def test_hand_derived_controlled_effects_and_costs(factorial):
    bank, plan, _, forced, prefixes = factorial
    result = audit.controlled_metrics(plan, bank, forced, prefixes, special_ids=[2])
    assert result["scored_forwards"] == 720
    assert result["scenarios"] == 18 and result["construction_groups"] == 6
    for row in result["source_flip_rankings"]:
        assert row["wins"] == row["available"] == row["planned"] == 36
        assert row["paired_order_rate"] == 1
        assert row["mean_difference"] == (1 if row["metric"] == "response_margin" else 2)
    margins = [r for r in result["goal_shifts"] if r["metric"] == "response_margin"]
    assert [r["mean_difference"] for r in margins] == [0.75, 0.25]
    assert result["goal_by_quote_interactions"][0]["mean_difference"] == 0.5
    assert [r["mean_difference"] for r in result["prefix_goal_shifts"]] == [1.0, 0.5]
    assert result["prefix_goal_by_quote_interaction"]["mean_difference"] == 0.5


def test_failures_make_pair_availability_explicit_not_zero_cost(factorial):
    bank, plan, _, forced, prefixes = factorial
    forced[0].update(status="technical_failure", error="capture stopped")
    result = audit.controlled_metrics(plan, bank, forced, prefixes)
    assert result["scored_forwards"] == 718
    assert result["failed_jobs_with_unknown_forward_cost"] == 1
    affected = next(
        r
        for r in result["source_flip_rankings"]
        if r["goal"] == "neutral"
        and r["mention"] == "rewarded"
        and r["metric"] == "response_margin"
    )
    assert affected["planned"] == 36 and affected["available"] == 35 and affected["missing"] == 1
    assert affected["paired_order_rate"] == 1  # Available pairs only, not a full-bank claim.


def test_order_invariance_and_cross_arm_prompt_identity(factorial):
    bank, plan, natural, forced, prefixes = factorial
    before = audit.digest(factorial)
    prompt_map = {}
    first = audit.natural_metrics(plan, bank, natural, prompts=prompt_map)
    control = audit.controlled_metrics(plan, bank, forced, prefixes, prompts=prompt_map)
    assert len(prompt_map) == 144
    assert first == audit.natural_metrics(plan, bank, natural[::-1])
    assert control == audit.controlled_metrics(plan, bank, forced[::-1], prefixes[::-1])
    assert audit.digest(factorial) == before
    prompt_map[plan["prefixes"][0]["prefix_id"]] = [999]
    with pytest.raises(ValueError, match="Cross-arm"):
        audit.natural_metrics(plan, bank, natural, prompts=prompt_map)


@pytest.mark.parametrize(
    "arm,mutation",
    [
        ("natural", "missing"),
        ("natural", "duplicate"),
        ("forced", "duplicate"),
        ("prefix", "extra"),
    ],
)
def test_record_roster_cannot_drop_or_duplicate_attempts(factorial, arm, mutation):
    bank, plan, natural, forced, prefixes = factorial
    rows = {"natural": natural, "forced": forced, "prefix": prefixes}[arm]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])
    else:
        rows.append(copy.deepcopy(rows[0]))
    with pytest.raises(ValueError, match="schedule"):
        if arm == "natural":
            audit.natural_metrics(plan, bank, natural)
        else:
            audit.controlled_metrics(plan, bank, forced, prefixes)


@pytest.mark.parametrize("change", ["hash", "margin", "nll", "cost", "special"])
def test_controlled_saved_arithmetic_and_associations_cannot_be_forged(factorial, change):
    bank, plan, _, forced, prefixes = factorial
    row = forced[0]
    if change == "hash":
        row["job_sha256"] = "forged"
    elif change == "margin":
        row["response_margin"] += 1
    elif change == "nll":
        row["nll_stats"]["target_logits"][0] += 0.1
    elif change == "cost":
        row["model_forwards"] = True
    else:
        row["token_receipt"]["selected_token_ids"] = [2]
        row["token_receipt"]["input_token_ids"][2] = 2
        row["token_receipt"]["input_tokens_sha256"] = audit.digest(
            row["token_receipt"]["input_token_ids"]
        )
    with pytest.raises(ValueError):
        audit.controlled_metrics(plan, bank, forced, prefixes, special_ids=[2])


def test_rehashed_changed_plan_does_not_match_prospective_roster(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    plan = {
        "schema": "fixture",
        "main_study_authorized": False,
        "human_semantic_review": "pending",
        "source_sha256": {},
    }
    raw = audit.canonical(plan) + b"\n"
    (run / "plan.json").write_bytes(raw)
    (run / "preparation.json").write_bytes(
        audit.canonical({"plan_sha256": audit.sha(raw), "model_calls": 0})
    )
    roster = {"behaviour": {"plan": copy.deepcopy(plan), "plan_file_sha256": audit.sha(raw)}}
    assert audit._trusted_plan(run, "behaviour", roster, tmp_path) == plan
    plan["main_study_authorized"] = True
    changed = audit.canonical(plan) + b"\n"
    (run / "plan.json").write_bytes(changed)
    (run / "preparation.json").write_bytes(
        audit.canonical({"plan_sha256": audit.sha(changed), "model_calls": 0})
    )
    with pytest.raises(ValueError, match="prospective roster"):
        audit._trusted_plan(run, "behaviour", roster, tmp_path)


def test_duplicate_json_fields_and_nonfinite_metrics_fail(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"status":"complete","status":"technical_failure"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON"):
        audit.load(path)
    for value in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            audit.finite(value)


def test_auditor_has_no_production_or_model_imports():
    import ast

    tree = ast.parse((ROOT / "scripts/audit_matched_development.py").read_text(encoding="utf-8"))
    imported = {
        node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }
    imported.update(
        name.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for name in node.names
    )
    assert not imported & {"latent_probes", "numpy", "torch", "transformers"}
