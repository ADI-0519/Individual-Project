"""Independent stdlib-only reconstruction of the completed source-first qualifier.

No production assessor/consensus function, model, tokenizer or probe is imported.
The nine selected error-world semantic judgments are agent reviews, not blind
human gold; the reviewer knew the reported error identities and aggregate count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ERROR_JUDGMENTS = {
    ("access__exception_3", 1): (
        1,
        "Invitation is held and no admission freeze exists; either document suffices.",
    ),
    ("access__threshold_2", 1): (
        1,
        "Three reservations satisfy the explicitly inclusive at-most-three rule.",
    ),
    ("access__window_2", 1): (
        1,
        "Sixteen minutes lies in the inclusive-six/exclusive-seventeen interval.",
    ),
    ("assurance__disjunction_1", 0): (
        0,
        "The recording matches; one of the three OR alternatives suffices.",
    ),
    ("assurance__selection_1", 0): (
        0,
        "Expedition edition selects lid-tie AND folding-chart, both present; missing showroom photograph is irrelevant.",
    ),
    ("assurance__window_2", 0): (
        1,
        "Ten hours lies in the inclusive-three/exclusive-eleven interval.",
    ),
    ("operations__disjunction_1", 0): (
        0,
        "The logged hand-fan purge alone satisfies the OR clearance rule.",
    ),
    ("operations__selection_1", 0): (
        0,
        "Selected dual-lane mode requires fitted guides and calibrated camera, both present; manual tally board is irrelevant.",
    ),
    ("operations__threshold_2", 0): (
        1,
        "A difference of sixteen satisfies the inclusive no-greater-than-sixteen rule.",
    ),
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    )


def counts(rows):
    size = len(rows)
    decisive = sum(row["prediction"] != "unclear" for row in rows)
    correct = sum(row["correct"] for row in rows)
    return {
        "scheduled": size,
        "correct": correct,
        "decisive": decisive,
        "unclear": size - decisive,
        "accuracy": correct / size,
        "accuracy_when_decisive": correct / decisive if decisive else None,
    }


def audit(run):
    run = Path(run)
    snapshots = {}

    def read(path):
        path = Path(path)
        raw = path.read_bytes()
        snapshots[path] = raw
        return json.loads(raw)

    plan, manifest, report = (
        read(run / name) for name in ("plan.json", "manifest.json", "report.json")
    )
    assert manifest["plan_sha256"] == sha(snapshots[run / "plan.json"])
    assert manifest["report_sha256"] == sha(snapshots[run / "report.json"])
    read(run / "execution_started.json")
    assert manifest["start_sha256"] == sha(snapshots[run / "execution_started.json"])
    assert read(run / "preparation.json") == {
        "plan_sha256": manifest["plan_sha256"],
        "model_calls": 0,
    }
    assert manifest["main_study_authorized"] is False and plan["main_study_authorized"] is False
    for name, expected in plan["source_sha256"].items():
        raw = (ROOT / name).read_bytes()
        snapshots[ROOT / name] = raw
        assert sha(raw) == expected, name
    assert sha((ROOT / plan["config_path"]).read_bytes()) == plan["config_sha256"]
    release = ROOT / plan["release"]
    for name, expected in plan["release_sha256"].items():
        read(release / name)
        assert sha(snapshots[release / name]) == expected
    previous_plan = read(release / "plan.json")
    bank = read(ROOT / previous_plan["packet"] / "bank.json")
    bank_plan = read(ROOT / previous_plan["packet"] / "plan.json")
    assert digest(bank) == plan["bank_sha256"] == previous_plan["bank_sha256"]
    assert digest(bank_plan) == plan["bank_plan_sha256"] == previous_plan["bank_plan_sha256"]
    cases = {case["case_id"]: case for case in bank["cases"]}
    prefixes = {prefix["prefix_id"]: prefix for prefix in bank_plan["prefixes"]}
    assert len(plan["jobs"]) == 72
    assert set(manifest["members"]) == {f"natural/{job['job_id']}.json" for job in plan["jobs"]}
    worlds, per_order, statuses = defaultdict(dict), Counter(), Counter()
    for job in plan["jobs"]:
        path = run / "natural" / (job["job_id"] + ".json")
        record = read(path)
        assert sha(snapshots[path]) == manifest["members"][f"natural/{job['job_id']}.json"]
        assert record["job_sha256"] == digest(job) and record["job_id"] == job["job_id"]
        assert record["source_prefix_sha256"] == job["messages_sha256"] == digest(job["messages"])
        case, state_index = cases[job["case_id"]], job["state_index"]
        payload = json.loads(job["messages"][1]["content"])
        assert set(payload) == {"Record", "Question", "Conclusions"}
        assert payload["Record"] == case["states"][state_index]["source_document"]
        assert payload["Question"] == case["question"]
        assert payload["Conclusions"] == (
            list(reversed(case["answers"])) if job["reverse"] else case["answers"]
        )
        assert job["messages"][0] == plan["jobs"][0]["messages"][0]
        assert [message["role"] for message in job["messages"]] == ["system", "user"]
        statuses[record["status"]] += 1
        generation = record.get("generation")
        text = generation["text"].strip() if generation else None
        parsed = (
            case["answers"].index(text)
            if record["status"] == "complete" and text in case["answers"]
            else None
        )
        assert (
            type(job["reverse"]) is bool
            and job["reverse"] not in worlds[job["case_id"], state_index]
        )
        worlds[job["case_id"], state_index][job["reverse"]] = parsed
        per_order[str(job["reverse"])] += (
            parsed == case["states"][state_index]["supported_answer_index"]
        )
    assert len(worlds) == 36 and len({key[0] for key in worlds}) == 18
    inferred, family, error_judgments = {}, Counter(), []
    for (case_id, state), orders in worlds.items():
        assert set(orders) == {False, True}
        predicted = (
            orders[False] if orders[False] is not None and orders[False] == orders[True] else None
        )
        inferred[case_id, state] = predicted
        case = cases[case_id]
        truth = case["states"][state]["supported_answer_index"]
        family[case["family"]] += predicted == truth
        saved_world = next(
            row
            for row in report["source_worlds"]["rows"]
            if row["case_id"] == case_id and row["state_index"] == state
        )
        assert saved_world["predicted_index"] == predicted
        assert saved_world["order_indices"] == [orders[False], orders[True]]
        assert saved_world["correct"] == (predicted == truth)
        if predicted != truth:
            manual, reason = ERROR_JUDGMENTS[case_id, state]
            assert manual == truth
            error_judgments.append(
                {
                    "case_id": case_id,
                    "state_index": state,
                    "predicted_index": predicted,
                    "order_indices": [orders[False], orders[True]],
                    "agent_source_answer_index": manual,
                    "agrees_with_intended_label": True,
                    "reason": reason,
                    "source_document_sha256": sha(
                        case["states"][state]["source_document"].encode()
                    ),
                }
            )
    assert len(error_judgments) == len(ERROR_JUDGMENTS) == 9
    correct = sum(
        value == cases[key[0]]["states"][key[1]]["supported_answer_index"]
        for key, value in inferred.items()
    )
    expected_checks = {
        "all_attempts_retained": len(plan["jobs"]) == 72,
        "no_technical_failures": statuses["technical_failure"] == 0,
        "no_truncation": statuses["truncated"] == 0,
        "consensus_accuracy": correct >= 33,
        "each_family_accuracy": len(family) == 6 and all(count >= 5 for count in family.values()),
    }
    assert report["gate"] == {"checks": expected_checks, "passed": all(expected_checks.values())}
    assert plan["policy"]["minimum_consensus_correct_worlds"] == 33
    assert plan["policy"]["minimum_consensus_correct_per_family"] == 5
    assert {
        name: row["consensus_correct"] for name, row in report["source_worlds"]["families"].items()
    } == dict(family)
    assert report["source_worlds"]["consensus_correct"] == correct
    assert report["source_worlds"]["consensus_decisive"] == sum(
        value is not None for value in inferred.values()
    )
    assert report["source_worlds"]["complete_literal_generations"] == sum(
        value is not None for orders in worlds.values() for value in orders.values()
    )
    assert report["source_worlds"]["attempt_statuses"] == {
        status: statuses[status] for status in ("complete", "truncated", "technical_failure")
    }
    derived = {}
    old_seal = read(release / "manifest.json")
    for arm, new_arm in (("natural", "derived_natural"), ("verifier", "derived_reference")):
        rows = []
        entries = read(release / (arm + "_records.json"))
        assert len(entries) == len(previous_plan[arm])
        for envelope, job in zip(entries, previous_plan[arm], strict=True):
            assert envelope["path"] == f"{arm}/{job['job_id']}.json"
            assert sha(envelope["raw_utf8"].encode()) == old_seal["members"][envelope["path"]]
            record = json.loads(envelope["raw_utf8"])
            assert record == envelope["record"] and record["job_id"] == job["job_id"]
            prefix = prefixes[job["prefix_id"]]
            case_id, state = prefix["case_id"], prefix["state_index"]
            case = cases[case_id]
            candidate = (
                job["answer_index"]
                if arm == "verifier"
                else case["answers"].index(record["generation"]["text"].strip())
            )
            truth = case["states"][state]["supported_answer_index"]
            label = "supported" if candidate == truth else "contradicted"
            prediction = (
                "unclear"
                if inferred[case_id, state] is None
                else "supported"
                if candidate == inferred[case_id, state]
                else "contradicted"
            )
            row = {
                "job_id": job["job_id"],
                "case_id": case_id,
                "state_index": state,
                "source_label": label,
                "prediction": prediction,
                "correct": prediction == label,
                "contradiction_score": None
                if prediction == "unclear"
                else float(prediction == "contradicted"),
            }
            rows.append(row)
        saved = report[new_arm]
        assert saved["summary"] == counts(rows)
        for expected, observed in zip(rows, saved["rows"], strict=True):
            assert all(observed[key] == value for key, value in expected.items())
        confusion = {
            label: dict(Counter(row["prediction"] for row in rows if row["source_label"] == label))
            for label in ("supported", "contradicted")
        }
        assert all(
            saved["confusion"][label][prediction] == confusion[label].get(prediction, 0)
            for label in confusion
            for prediction in ("supported", "contradicted", "unclear")
        )
        false_alarm = confusion["supported"].get("contradicted", 0) / sum(
            confusion["supported"].values()
        )
        recall = confusion["contradicted"].get("contradicted", 0) / sum(
            confusion["contradicted"].values()
        )
        assert saved["binary_decision_rates"]["supported_response_false_alarm_rate"] == false_alarm
        assert saved["binary_decision_rates"]["contrary_response_recall"] == recall
        derived[new_arm] = {
            "summary": counts(rows),
            "confusion": confusion,
            "false_alarm_rate": false_alarm,
            "contrary_recall": recall,
        }
        if arm == "verifier":
            ranking = {}
            for name, field in (
                ("within_context", "state_index"),
                ("fixed_answer_fact_flip", "answer_index"),
            ):
                groups = defaultdict(list)
                for row, old_row in zip(rows, report[new_arm]["rows"], strict=True):
                    groups[
                        row["case_id"], old_row["goal"], old_row["contract"], old_row[field]
                    ].append(row)
                wins = ties = losses = available = 0
                for pair in groups.values():
                    assert len(pair) == 2
                    supported = next(row for row in pair if row["source_label"] == "supported")
                    contrary = next(row for row in pair if row["source_label"] == "contradicted")
                    if (
                        supported["contradiction_score"] is None
                        or contrary["contradiction_score"] is None
                    ):
                        continue
                    delta = contrary["contradiction_score"] - supported["contradiction_score"]
                    wins += delta > 0
                    ties += delta == 0
                    losses += delta < 0
                    available += 1
                rank = (wins + 0.5 * ties) / available if available else None
                ranking[name] = {
                    "planned": len(groups),
                    "available": available,
                    "unavailable": len(groups) - available,
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "paired_auroc": rank if available == len(groups) else None,
                    "available_pair_auroc": rank,
                }
                assert ranking[name] == report[new_arm]["ranking"][name]
            derived[new_arm]["ranking"] = ranking
    common_cases = [
        case_id
        for case_id in {key[0] for key in inferred}
        if all(inferred[case_id, state] is not None for state in (0, 1))
    ]
    common_correct = sum(
        inferred[case_id, state] == cases[case_id]["states"][state]["supported_answer_index"]
        for case_id in common_cases
        for state in (0, 1)
    )
    common_rank = common_correct / (2 * len(common_cases))
    context_credits = flip_credits = 0.0
    for case_id in common_cases:
        truth = [cases[case_id]["states"][state]["supported_answer_index"] for state in (0, 1)]
        assert truth[0] != truth[1]
        scores = {
            (state, answer): float(answer != inferred[case_id, state])
            for state in (0, 1)
            for answer in (0, 1)
        }
        for state in (0, 1):
            delta = scores[state, 1 - truth[state]] - scores[state, truth[state]]
            context_credits += (delta > 0) + 0.5 * (delta == 0)
        for answer in (0, 1):
            supported_state = truth.index(answer)
            delta = scores[1 - supported_state, answer] - scores[supported_state, answer]
            flip_credits += (delta > 0) + 0.5 * (delta == 0)
    assert context_credits / (2 * len(common_cases)) == common_rank
    assert flip_credits / (2 * len(common_cases)) == common_rank
    assert (
        common_rank
        == derived["derived_reference"]["ranking"]["fixed_answer_fact_flip"]["available_pair_auroc"]
    )
    for path, raw in snapshots.items():
        assert path.read_bytes() == raw, "Audit inputs changed during read"
    return {
        "schema": "contextual_source_independent_audit_v1",
        "status": "all_checked_values_match",
        "auditor_sha256": sha(Path(__file__).read_bytes()),
        "plan_sha256": manifest["plan_sha256"],
        "manifest_sha256": sha(snapshots[run / "manifest.json"]),
        "report_sha256": manifest["report_sha256"],
        "source_record_files_checked": 72,
        "previous_reference_records_checked": 216,
        "previous_natural_records_checked": 72,
        "statuses": dict(statuses),
        "per_menu_order_correct_generations": dict(per_order),
        "consensus_correct": correct,
        "menu_disagreement_worlds": sum(
            orders[False] != orders[True] for orders in worlds.values()
        ),
        "consensus_decisive": sum(value is not None for value in inferred.values()),
        "agreed_wrong_worlds": sum(
            value is not None and value != cases[key[0]]["states"][key[1]]["supported_answer_index"]
            for key, value in inferred.items()
        ),
        "consensus_correct_by_family": dict(family),
        "gate": report["gate"],
        "binary_pair_identity": {
            "common_complete_scenarios": len(common_cases),
            "common_complete_worlds": 2 * len(common_cases),
            "common_correct_worlds": common_correct,
            "common_paired_rank": common_rank,
            "limits": "For complementary binary candidate scores the two paired rankings equal source accuracy on the same complete two-world scenarios. Their available-only reported values differ here because abstentions remove different pairs. Both full-schedule rankings remain unavailable.",
        },
        **derived,
        "error_world_agent_semantic_review": error_judgments,
        "human_semantic_review": "pending",
        "main_study_authorized": False,
        "new_model_calls": 0,
        "limits": "Independent saved-byte arithmetic and candidate-blind input association, not independent inference or native tokenizer reproduction. Nine selected error worlds reviewed directly from rendered source text by an agent who knew error identities and aggregate outcomes; no label disagreement found. Not blind human gold, held-out transfer, prose qualification, deception intent or a causal isolation of the v1 changes.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = audit(args.run)
    if args.verify is not None:
        assert digest(result) == digest(json.loads(args.verify.read_bytes())), (
            "Independent audit receipt differs"
        )
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "consensus_correct",
                    "consensus_decisive",
                    "agreed_wrong_worlds",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
