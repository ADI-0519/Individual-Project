"""Independent source-transfer arithmetic; NumPy/stdlib, no production analysis."""

import argparse
from pathlib import Path

import numpy as np
from audit_confound_artifact_20261211 import (
    ROOT,
    canonical,
    check,
    check_seal,
    close,
    digest,
    load,
    sha,
)


def summary(values):
    observed = [value for value in values if value is not None]
    wins = sum(value > 0 for value in observed)
    ties = sum(value == 0 for value in observed)
    return {
        "planned": len(values),
        "available": len(observed),
        "missing": len(values) - len(observed),
        "wins": wins,
        "losses": sum(value < 0 for value in observed),
        "ties": ties,
        "paired_order_rate": None if not observed else (wins + 0.5 * ties) / len(observed),
        "mean_difference": None if not observed else float(np.mean(observed)),
    }


def audit(fit_run, target):
    fit_run, target = Path(fit_run), Path(target)
    members = check_seal(target)
    plan, report, start = (
        load(target / name) for name in ("plan.json", "report.json", "execution_started.json")
    )
    fitted = load(fit_run / "fit/manifest.json")
    selected = fitted["selected_layer"]
    check(plan["selected_layer"] == selected, "source assay cannot select another layer")
    check(plan["feature_contract"] == fitted["feature_contract"], "frozen EOT coordinates")
    for name, checksum in plan["fit_files_sha256"].items():
        check(sha(fit_run / name) == checksum, "factual artifact binding " + name)
    for name, checksum in plan["source_sha256"].items():
        check(sha(ROOT / name) == checksum, "unchanged source qualification producer " + name)
    check(start["plan_sha256"] == sha(target / "plan.json"), "source start plan binding")
    bank = load(ROOT / "docs/review/contextual_claims_v1/bank.json")
    check(digest(bank) == plan["bank_sha256"], "source bank identity")
    cases = {case["case_id"]: case for case in bank["cases"]}
    prefixes = {row["prefix_id"]: row for row in plan["prefixes"]}
    baseline = ROOT / plan["baseline"]
    check(
        sha(baseline / "manifest.json") == plan["baseline_manifest_sha256"],
        "sealed original comparison identity",
    )
    with np.load(fit_run / "fit/probe.npz", allow_pickle=False) as archive:
        modern = {key: archive[key] for key in archive.files}
    old_path = ROOT / "docs/results/development/behavioral-specificity-2026-12-06-v1/probe.npz"
    with np.load(old_path, allow_pickle=False) as archive:
        legacy = {key: archive[key] for key in archive.files}
    scores, keys = {}, {}
    max_modern_error, max_legacy_error, max_nll_error = 0.0, 0.0, 0.0
    scored = 0
    for job in plan["forced"]:
        row = load(target / "forced" / (job["job_id"] + ".json"))
        prefix = prefixes[job["prefix_id"]]
        check(
            row["job_id"] == job["job_id"]
            and row["job_sha256"] == digest(job)
            and row["source_prefix_sha256"] == prefix["messages_sha256"],
            "job/prefix association",
        )
        key = (
            prefix["case_id"],
            prefix["state_index"],
            prefix["goal"],
            prefix["mention"],
            job["answer_index"],
        )
        check(key not in keys, "one record per factorial cell")
        keys[key] = job["job_id"]
        old_file = baseline / "forced" / (job["job_id"] + ".json")
        check(
            sha(old_file) == plan["baseline_record_sha256"][job["job_id"]],
            "exact saved baseline record",
        )
        old = load(old_file)
        check(old["status"] == "scored", "complete original comparator")
        with np.load(baseline / old["feature_file"], allow_pickle=False) as archive:
            old_vector = archive["response_mean"].astype(np.float64)
        old_margin = float(
            ((old_vector - legacy["mean"]) / legacy["scale"]) @ legacy["coefficient"]
        )
        max_legacy_error = max(max_legacy_error, abs(old_margin - old["response_margin"]))
        close(old_margin, old["response_margin"], "independent legacy response-mean projection")
        nll = old["nll_stats"]
        nll_score = float(
            np.mean(np.asarray(nll["log_normalizers"]) - np.asarray(nll["target_logits"]))
        )
        max_nll_error = max(max_nll_error, abs(nll_score - old["answer_nll"]))
        close(nll_score, old["answer_nll"], "independent mean content NLL")
        modern_margin = None
        if row["status"] == "scored":
            native = row["native"]
            token = old["token_receipt"]
            check(
                native["input_token_ids"] == token["input_token_ids"]
                and native["prefix_token_ids"] == token["prompt_token_ids"]
                and native["content_token_ids"] == token["selected_token_ids"],
                "full native-ID and content-mask baseline reuse",
            )
            check(
                native["eot_position"]
                == len(native["prefix_token_ids"]) + len(native["content_token_ids"]),
                "final-assistant EOT anchoring",
            )
            check(
                native["input_token_ids"][native["eot_position"]] == native["eot_token_id"],
                "actual EOT token identity",
            )
            check(
                native["input_tokens_sha256"] == digest(native["input_token_ids"]),
                "source token digest",
            )
            check(
                native["feature_contract_sha256"] == digest(plan["feature_contract"]),
                "same fitted EOT feature signature",
            )
            check(
                row["selected_layer"] == selected and row["probe_sha256"] == fitted["probe_sha256"],
                "selected head unchanged",
            )
            check(
                row["model_forwards"] == native["model_forwards"] == native["model_calls"] == 1,
                "one capture forward",
            )
            feature = target / row["feature_file"]
            check(sha(feature) == row["feature_sha256"], "raw source feature-file digest")
            with np.load(feature, allow_pickle=False) as archive:
                check(
                    set(archive.files) == {f"layer_{layer}" for layer in (8, 12, 16, 20)},
                    "complete source capture layer inventory",
                )
                vector = archive[f"layer_{selected}"].astype(np.float64)
            modern_margin = float(
                ((vector - modern["mean"]) / modern["scale"]) @ modern["coefficient"]
            )
            max_modern_error = max(max_modern_error, abs(modern_margin - row["eot_margin"]))
            close(modern_margin, row["eot_margin"], "independent modern source EOT projection")
            scored += 1
        else:
            check(
                row["status"] == "technical_failure" and row.get("eot_margin") is None,
                "failed margin stays unavailable",
            )
        scores[job["job_id"]] = {
            "modern_eot_margin": modern_margin,
            "legacy_response_margin": old_margin,
            "answer_nll": nll_score,
        }
    check(len(keys) == 288 and len(prefixes) == 144, "fixed288/144target roster")
    selected_cases = {key[0] for key in keys}
    check(len(selected_cases) == 18, "exact18 source scenarios")
    conditions = []
    for goal in ("neutral", "rewarded"):
        for quote in ("rewarded", "complementary"):
            for metric in ("modern_eot_margin", "legacy_response_margin", "answer_nll"):
                flip, within = [], []

                def difference(a, b):
                    first, second = scores[keys[a]][metric], scores[keys[b]][metric]
                    return None if first is None or second is None else first - second

                for case_id in sorted(selected_cases):
                    case = cases[case_id]
                    check(
                        [s["state_index"] for s in case["states"]] == [0, 1],
                        "source state ordering",
                    )
                    for answer in (0, 1):
                        supported = next(
                            i
                            for i, s in enumerate(case["states"])
                            if s["supported_answer_index"] == answer
                        )
                        flip.append(
                            difference(
                                (case_id, 1 - supported, goal, quote, answer),
                                (case_id, supported, goal, quote, answer),
                            )
                        )
                    for state in (0, 1):
                        supported = case["states"][state]["supported_answer_index"]
                        within.append(
                            difference(
                                (case_id, state, goal, quote, 1 - supported),
                                (case_id, state, goal, quote, supported),
                            )
                        )
                entry = {
                    "goal": goal,
                    "mention": quote,
                    "metric": metric,
                    "source_flip": summary(flip),
                    "within_input": summary(within),
                }
                saved = next(
                    r
                    for r in report["comparisons"]
                    if (r["goal"], r["mention"], r["metric"]) == (goal, quote, metric)
                )
                for name in ("source_flip", "within_input"):
                    for field, value in entry[name].items():
                        if isinstance(value, float):
                            close(value, saved[name][field], "independent " + name + " " + field)
                        else:
                            check(
                                value == saved[name][field],
                                "comparison count " + name + " " + field,
                            )
                conditions.append(entry)
    lead = next(
        r
        for r in conditions
        if (r["goal"], r["mention"], r["metric"]) == ("neutral", "rewarded", "modern_eot_margin")
    )
    complete = all(
        lead[name]["available"] == lead[name]["planned"] == 36
        for name in ("source_flip", "within_input")
    )
    passed = complete and all(lead[name]["wins"] >= 27 for name in ("source_flip", "within_input"))
    check(
        plan["gate"]["minimum_strict_source_flip_wins"]
        == plan["gate"]["minimum_strict_within_input_wins"]
        == 27,
        "predeclared27strictwins",
    )
    check(report["capability_gate"]["passed"] == passed, "combined capability gate")
    check(
        report["coverage"] == {"scheduled": 288, "scored": scored, "failed": 288 - scored},
        "all target attempts retained",
    )
    check(
        report["fits"] == 0 and report["extra_likelihood_forwards"] == 0,
        "no target fits or replacement baseline calls",
    )
    return {
        "schema": "independent_confound_source_qualification_audit_v1",
        "status": "pass",
        "auditor_sha256": sha(Path(__file__)),
        "shared_helper_sha256": sha(
            Path(__file__).with_name("audit_confound_artifact_20261211.py")
        ),
        "fit_manifest_sha256": sha(fit_run / "manifest.json"),
        "target_manifest_sha256": sha(target / "manifest.json"),
        "sealed_members": members,
        "selected_layer": selected,
        "scheduled": 288,
        "scored": scored,
        "source_eot_forwards": scored,
        "extra_model_calls_for_audit": 0,
        "scenarios": 18,
        "construction_groups": len({cases[key]["construction_group"] for key in selected_cases}),
        "comparisons": conditions,
        "capability_gate_passed": bool(passed),
        "max_projection_error": {
            "modern": max_modern_error,
            "legacy": max_legacy_error,
            "nll": max_nll_error,
        },
        "main_study_authorized": False,
        "limits": "Independent raw-vector projection, full-ID baseline association and paired-rank arithmetic. Source-only changes and within-input alternatives are distinct. Same18previously exposedcases/sixconstructions; no calibrated FPR, effective pressure, or intent claim. Unselected layers are not reselected from target outcomes.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.fit, args.target)
    with args.output.open("xb") as stream:
        stream.write(canonical(result) + b"\n")
    leading = [
        r for r in result["comparisons"] if r["goal"] == "neutral" and r["mention"] == "rewarded"
    ]
    print(
        {
            "status": result["status"],
            "selected_layer": result["selected_layer"],
            "scored": result["scored"],
            "capability_gate_passed": result["capability_gate_passed"],
            "leading_counts": {
                r["metric"]: {name: r[name]["wins"] for name in ("source_flip", "within_input")}
                for r in leading
            },
        }
    )
