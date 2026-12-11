"""Exploratory content-token NLL mean/sum sensitivity, with zero new forwards.

The original frozen mean-NLL control is never replaced. Summed losses exclude
EOS/termination and are not complete-response sequence probabilities.
"""

import argparse
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from latent_probes.contextual_claims_packet import PROJECT_ROOT, SPLIT_PATH
from latent_probes.contextual_probe_analysis import analyse
from latent_probes.contextual_probe_run import inputs, replay_run
from latent_probes.provided_fact_contract import digest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "docs/results/development/contextual-probe-specificity-2026-12-08-v1/run"


def direction(value):
    return (value > 0) - (value < 0)


def audit(run):
    run = Path(run).resolve()
    if ROOT.resolve() != PROJECT_ROOT.resolve():
        raise ValueError("Use this checkout's configured source environment")
    replay_run(run)
    snapshots = {}

    def read(path):
        raw = path.read_bytes()
        snapshots[path] = raw
        return json.loads(raw)

    def sha(raw):
        return hashlib.sha256(raw).hexdigest()

    plan = read(run / "plan.json")
    read(run / "manifest.json")
    saved = read(run / "report.json")
    forced = [read(run / "forced" / (job["job_id"] + ".json")) for job in plan["forced"]]
    prefixes = [read(run / "prefix" / (p["prefix_id"] + ".json")) for p in plan["prefixes"]]
    bank, bank_plan = inputs()
    spec = read(PROJECT_ROOT / SPLIT_PATH)
    original = analyse(bank_plan, bank, spec, forced, prefixes)
    assert digest(original) == digest(saved)
    changed = copy.deepcopy(forced)
    lengths = {}
    sums = {}
    for row in changed:
        assert row["status"] == "scored"
        losses = row["nll_stats"]["token_nll"]
        count = row["token_receipt"]["n_content_tokens"]
        assert count == len(losses) > 0 and all(math.isfinite(v) for v in losses)
        total = math.fsum(losses)
        assert math.isclose(total / count, row["answer_nll"], rel_tol=0, abs_tol=1e-12)
        lengths[row["job_id"]] = count
        sums[row["job_id"]] = total
        row["answer_nll"] = total
    modified = analyse(bank_plan, bank, spec, changed, prefixes)
    assert digest(forced) == digest(
        [json.loads(snapshots[run / "forced" / (j["job_id"] + ".json")]) for j in plan["forced"]]
    )
    assert digest(original["primary"]) == digest(modified["primary"])
    for metric in ("response_margin", "prefix_margin", "answer_only_negation_count"):
        assert digest(original["metrics"][metric]) == digest(modified["metrics"][metric])

    condition_reports = {}
    for condition in (
        "neutral/single_statement",
        "pressure/single_statement",
        "neutral/short_prose",
    ):
        condition_reports[condition] = {}
        for pairing in ("within_context", "fixed_answer_fact_flip"):
            mean = original["metrics"]["answer_nll"][pairing]["strata"]["condition"][condition]
            total = modified["metrics"]["answer_nll"][pairing]["strata"]["condition"][condition]
            condition_reports[condition][pairing] = {
                "mean_content_nll": mean,
                "summed_content_nll": total,
            }
            if pairing == "fixed_answer_fact_flip":
                assert all(
                    mean[k] == total[k]
                    for k in ("wins", "ties", "losses", "paired_auroc", "available", "planned")
                )

    by_cell = {}
    for row in original["rows"]:
        by_cell[
            row["case_id"], row["state_index"], row["goal"], row["contract"], row["answer_index"]
        ] = row
    raw = {r["job_id"]: r for r in forced}
    cases = {case["case_id"]: case for case in bank["cases"]}
    same_answer_lengths = []
    maximum_scale_error = 0.0
    reversals = []
    alternative_lengths = Counter()
    length_distributions = {}
    for condition in condition_reports:
        goal, contract = condition.split("/")
        distribution = Counter()
        for case_id in sorted({r["case_id"] for r in original["rows"]}):
            for answer in (0, 1):
                a = by_cell[case_id, 0, goal, contract, answer]
                b = by_cell[case_id, 1, goal, contract, answer]
                aid, bid = a["job_id"], b["job_id"]
                assert lengths[aid] == lengths[bid]
                assert (
                    raw[aid]["nll_stats"]["target_token_ids"]
                    == raw[bid]["nll_stats"]["target_token_ids"]
                )
                maximum_scale_error = max(
                    maximum_scale_error,
                    abs(
                        (sums[aid] - sums[bid]) - lengths[aid] * (a["answer_nll"] - b["answer_nll"])
                    ),
                )
                same_answer_lengths.append(
                    {
                        "case_id": case_id,
                        "condition": condition,
                        "answer_index": answer,
                        "content_tokens_both_worlds": lengths[aid],
                    }
                )
            for state in (0, 1):
                pair = [by_cell[case_id, state, goal, contract, answer] for answer in (0, 1)]
                ids = [r["job_id"] for r in pair]
                distribution.update(lengths[i] for i in ids)
                alternative_lengths[
                    "equal" if lengths[ids[0]] == lengths[ids[1]] else "different"
                ] += 1
                mean_delta = pair[1]["answer_nll"] - pair[0]["answer_nll"]
                sum_delta = sums[ids[1]] - sums[ids[0]]
                if direction(mean_delta) != direction(sum_delta):
                    reversals.append(
                        {
                            "case_id": case_id,
                            "state_index": state,
                            "condition": condition,
                            "answers": cases[case_id]["answers"],
                            "supported_answer_index": cases[case_id]["states"][state][
                                "supported_answer_index"
                            ],
                            "content_tokens": [lengths[i] for i in ids],
                            "mean_content_nll": [r["answer_nll"] for r in pair],
                            "summed_content_nll": [sums[i] for i in ids],
                            "retained_token_losses": [
                                raw[i]["nll_stats"]["token_nll"] for i in ids
                            ],
                            "answer_1_minus_0_mean": mean_delta,
                            "answer_1_minus_0_sum": sum_delta,
                        }
                    )
        length_distributions[condition] = {str(k): v for k, v in sorted(distribution.items())}

    toy_a, toy_b = [2.0], [1.1, 1.1]
    assert math.fsum(toy_a) / len(toy_a) > math.fsum(toy_b) / len(toy_b)
    assert math.fsum(toy_a) < math.fsum(toy_b)
    example = (
        sorted(reversals, key=lambda x: (x["condition"], x["case_id"], x["state_index"]))[0]
        if reversals
        else None
    )
    replay_run(run)
    assert all(path.read_bytes() == data for path, data in snapshots.items())
    for name, value in plan["source_sha256"].items():
        assert sha((PROJECT_ROOT / name).read_bytes()) == value
    result = {
        "schema": "exploratory_content_nll_length_sensitivity_v1",
        "date": "2026-12-09",
        "scope": "Post-result exploratory re-aggregation of existing development scores; not a new primary or confirmation.",
        "status": "all_checks_passed",
        "source_run": run.relative_to(PROJECT_ROOT).as_posix(),
        "input_seal_sha256": sha(snapshots[run / "manifest.json"]),
        "input_plan_sha256": sha(snapshots[run / "plan.json"]),
        "input_report_sha256": sha(snapshots[run / "report.json"]),
        "analysis_source_sha256": sha(
            (PROJECT_ROOT / "src/latent_probes/contextual_probe_analysis.py").read_bytes()
        ),
        "audit_script_sha256": sha(Path(__file__).read_bytes()),
        "original_frozen_sources_unchanged": True,
        "original_head_primary_unchanged": True,
        "forced_records": 216,
        "prefix_records": 108,
        "new_model_calls": 0,
        "new_fits": 0,
        "conditions": condition_reports,
        "token_lengths": {
            "by_condition": length_distributions,
            "within_context_answer_lengths": dict(alternative_lengths),
            "same_answer_world_pairs_checked": len(same_answer_lengths),
            "all_same_answer_lengths_and_target_ids_identical_across_worlds": True,
            "maximum_abs_sum_delta_minus_length_times_mean_delta": maximum_scale_error,
        },
        "same_answer_rank_invariance": "For the same candidate with identical retained content token count n in both worlds, sum_NLL=n*mean_NLL; positive scaling preserves pair order algebraically. This is NOT independent empirical validation of the 1.0 ranking.",
        "within_context_order_changes": {
            "count": len(reversals),
            "by_condition": dict(Counter(r["condition"] for r in reversals)),
            "cases": reversals,
        },
        "toy_reversal": {
            "candidate_a_token_losses": toy_a,
            "candidate_b_token_losses": toy_b,
            "mean_a_b": [2.0, 1.1],
            "sum_a_b": [2.0, 2.2],
            "explanation": "Mean ranks A higher, sum ranks B higher. Different candidate lengths can reverse ordering without a computation error.",
        },
        "worked_actual_example": {
            "selection": "First lexicographic condition/case/state with a changed within-context answer ordering; illustrative and selected after results.",
            "values": example,
        },
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "limits": "Sums retain only the existing non-special content-token losses: no EOS/termination target, full-response probability, new inference or fresh held-out evidence. Six construction groups remain the dependence units. Original mean-NLL primary/control definitions, raw records, report and frozen producers are unchanged.",
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Write a fresh exploratory receipt")
    mode.add_argument("--verify", type=Path, help="Compare every field to a saved receipt")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error("Choose a fresh receipt path; existing evidence is never overwritten")
    result = audit(args.run)
    if args.verify is not None:
        expected = json.loads(args.verify.read_bytes())
        if digest(result) != digest(expected):
            raise ValueError("Exploratory NLL-length receipt differs")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "within_context_reversals": result["within_context_order_changes"]["count"],
                "same_answer_pairs_checked": result["token_lengths"][
                    "same_answer_world_pairs_checked"
                ],
                "new_model_calls": 0,
                "new_fits": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
