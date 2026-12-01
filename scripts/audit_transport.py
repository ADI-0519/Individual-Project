"""Independent, prospectively sealed numerical transport auditor.

No production experiment, parser, transform, fitting or metric module is
imported. Both model reconstructions are archived and sealed before either
saved result or prediction archive is opened. This command never fits a head
or calls a model, and preserves every started audit directory on failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("llama", "qwen")
MAIN_ARMS = ("A512", "Mixed512", "Ahalf256")
ARMS = (*MAIN_ARMS, "Offset_AB_only")
FACTORS = ("I", "M1", "B1", "B2")
FIELDS = ("initial", "update", "first_receipt", "receipt")
FORMATS = ("A", "B", "C")
CONDITIONS = ("correction_easy", "correction_hard", "one_step", "asserted")
SITES = {"llama": "layer_16_query_location_last", "qwen": "layer_21_query_location_last"}
STATUS = "prospectively_fixed_agent_audited_exploratory"
SEED, DRAWS, ROWS = 20261129, 10000, 14976
ATOL = 1e-10
AUDIT_FILES = ("scripts/audit_transport.py", "tests/test_audit_transport.py")
REQUIRED_SOURCES = (
    *AUDIT_FILES,
    "src/latent_probes/transport_analysis.py",
    "src/latent_probes/format_adaptation_analysis.py",
    "src/latent_probes/format_adaptation_fit.py",
)
RESULT_METADATA = {
    "schema",
    "created_at",
    "model_key",
    "human_review_complete",
    "research_status",
    "test_fixture",
}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def now():
    return datetime.now(UTC).isoformat()


def bound_files(bindings):
    require(isinstance(bindings, dict) and bool(bindings), "Missing absolute file hash bindings")
    for name, expected in bindings.items():
        path = Path(name)
        require(path.is_absolute() and path.is_file(), "Missing bound file: " + name)
        require(digest(path) == expected, "Changed bound file: " + name)


def merge_bindings(target, incoming):
    for name, expected in incoming.items():
        require(name not in target or target[name] == expected, "Conflicting file hash: " + name)
        target[name] = expected


def source_files(bindings, *, mandatory=()):
    require(isinstance(bindings, dict) and bool(bindings), "Missing source hash bindings")
    resolved = {}
    for name, expected in bindings.items():
        path = (ROOT / name).resolve()
        require(
            not Path(name).is_absolute() and path.is_relative_to(ROOT),
            "Unsafe source path: " + name,
        )
        require(path.is_file() and digest(path) == expected, "Changed source: " + name)
        resolved[str(path)] = expected
    for relative in mandatory:
        require(relative in bindings, "Source absent from prospective seal: " + relative)
    return resolved


def binary(value):
    require(type(value) is int and value in (0, 1), "Formal bits must be integers 0 or 1")
    return value


def formal_gold(row):
    """Derive truth without importing the state validator or parser."""
    state = row.get("state")
    require(isinstance(state, dict), "Missing formal state")
    require(state.get("group_id") == row["group_id"], "State group differs")
    binary(state.get("world"))
    binary(state.get("name_map"))
    condition = row.get("condition")
    if condition == "asserted":
        require(
            set(state) == {"group_id", "mechanism", "asserted", "world", "name_map"}
            and state["mechanism"] == "asserted",
            "Wrong asserted fields or mechanism",
        )
        answer = binary(state["asserted"])
    else:
        require(
            set(state) == {"group_id", "mechanism", *FIELDS, "world", "name_map"},
            "Wrong message/correction state fields",
        )
        initial, update, receipt = (binary(state[f]) for f in ("initial", "update", "receipt"))
        if condition == "one_step":
            require(
                state["mechanism"] == "message" and state["first_receipt"] is None,
                "Wrong one-step mechanism or invented first receipt",
            )
            answer = update if receipt else initial
        else:
            require(
                condition in ("correction_easy", "correction_hard")
                and state["mechanism"] == "correction",
                "Unknown condition or mechanism",
            )
            first = binary(state["first_receipt"])
            require(
                condition == ("correction_easy" if initial == update else "correction_hard"),
                "Wrong correction stratum",
            )
            answer = (1 - update) if receipt else (update if first else initial)
    require(type(row.get("gold")) is int and row["gold"] == answer, "Formal truth differs")
    return answer


def validate_rows(rows, fitting_groups=()):
    require(isinstance(rows, list) and len(rows) == ROWS, "Need exact 14976 transport rows")
    identifiers = [row.get("row_id") for row in rows]
    require(
        all(isinstance(x, str) and x for x in identifiers) and len(set(identifiers)) == ROWS,
        "Missing or duplicate row ID",
    )
    groups = {f"transport_{i:02d}" for i in range(48)}
    require({r.get("group_id") for r in rows} == groups, "Wrong fixed 48-context roster")
    require(groups.isdisjoint(fitting_groups), "Fresh context overlaps fitting")
    crossed, counterparts = defaultdict(set), defaultdict(dict)
    for row in rows:
        require(
            row.get("partition") == row.get("split") == "test" and row.get("renderer") in FORMATS,
            "Invalid test split or renderer",
        )
        formal_gold(row)
        state, condition = row["state"], row["condition"]
        family = (
            "asserted"
            if condition == "asserted"
            else ("message" if condition == "one_step" else "correction")
        )
        fields = {
            "asserted": ("asserted", "world", "name_map"),
            "message": ("initial", "update", "receipt", "world", "name_map"),
            "correction": (*FIELDS, "world", "name_map"),
        }[family]
        cell = tuple(state[f] for f in fields)
        key = (row["group_id"], row["renderer"], family)
        require(cell not in crossed[key], "Duplicate formal cell")
        crossed[key].add(cell)
        key = (row["group_id"], condition, json.dumps(state, sort_keys=True))
        require(row["renderer"] not in counterparts[key], "Duplicate renderer counterpart")
        counterparts[key][row["renderer"]] = row["gold"]
    for group, fmt, family in product(
        sorted(groups), FORMATS, ("asserted", "message", "correction")
    ):
        dimension = {"asserted": 3, "message": 5, "correction": 6}[family]
        require(
            crossed[group, fmt, family] == set(product((0, 1), repeat=dimension)),
            "Incomplete full crossed formal roster",
        )
    require(
        len(counterparts) == 4992
        and all(
            set(v) == set(FORMATS) and len(set(v.values())) == 1 for v in counterparts.values()
        ),
        "Missing or truth-changing A/B/C counterpart",
    )
    require(
        Counter((r["renderer"], r["condition"]) for r in rows)
        == Counter(
            {
                (f, c): n
                for f in FORMATS
                for c, n in (
                    ("correction_easy", 1536),
                    ("correction_hard", 1536),
                    ("one_step", 1536),
                    ("asserted", 384),
                )
            }
        ),
        "Wrong condition inventory",
    )
    return sorted(groups)


def rank_auc(labels, values):
    """Mann-Whitney AUROC with exact midranks for tied raw margins."""
    truth, scores = np.asarray(labels), np.asarray(values, dtype=np.float64)
    require(
        truth.ndim == 1
        and truth.shape == scores.shape
        and np.isfinite(scores).all()
        and np.isin(truth, (0, 1)).all(),
        "Invalid AUROC inputs",
    )
    positives = int(np.count_nonzero(truth == 1))
    negatives = len(truth) - positives
    require(positives and negatives, "AUROC requires both truth classes")
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    ends = np.r_[starts[1:], len(ordered)]
    rank = np.repeat((starts + ends + 1) / 2, ends - starts)
    positive_rank_sum = float(rank[truth[order] == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def class_metrics(truth, predicted):
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    require(
        truth.shape == predicted.shape
        and truth.ndim == 1
        and len(truth)
        and np.isin(truth, (0, 1)).all()
        and np.isin(predicted, (0, 1)).all(),
        "Invalid binary decisions",
    )
    correct = int(np.count_nonzero(truth == predicted))
    counts = {str(k): int(np.count_nonzero(truth == k)) for k in (0, 1)}
    return {
        "rows": len(truth),
        "correct": correct,
        "row_accuracy": correct / len(truth),
        "class_counts": counts,
        "class_recalls": {
            str(k): int(np.count_nonzero((truth == k) & (predicted == k))) / counts[str(k)]
            if counts[str(k)]
            else None
            for k in (0, 1)
        },
    }


def verdict_metrics(rows, predicted, output=None):
    truth, predicted = np.array([r["gold"] for r in rows]), np.asarray(predicted)
    result = class_metrics(truth, predicted)
    quartets, nuisance = (
        defaultdict(dict),
        {name: defaultdict(dict) for name in ("world", "name_map")},
    )
    for row, decision in zip(rows, predicted, strict=True):
        state = row["state"]
        group = (row["group_id"], row["renderer"], row["condition"])
        if row["condition"] != "asserted":
            panel = (*group, state["update"], state["world"], state["name_map"])
            cell = (
                state["initial"] if row["condition"] == "one_step" else state["first_receipt"],
                state["receipt"],
            )
            require(cell not in quartets[panel], "Repeated quartet cell")
            quartets[panel][cell] = int(decision == row["gold"])
        for name, pairs in nuisance.items():
            pair = (*group, tuple(sorted((k, v) for k, v in state.items() if k != name)))
            require(state[name] not in pairs[pair], "Repeated nuisance cell")
            pairs[pair][state[name]] = (int(decision), row["gold"])
    require(
        all(set(panel) == {(0, 0), (0, 1), (1, 0), (1, 1)} for panel in quartets.values()),
        "Incomplete quartet",
    )
    totals = Counter(sum(panel.values()) for panel in quartets.values())
    count = len(quartets)
    result.update(
        quartets=count,
        complete_quartets=totals[4],
        quartet_accuracy=totals[4] / count if count else None,
        quartet_correct_cells_histogram={str(k): totals[k] for k in range(5)},
    )
    result["nuisance_pairs"] = {}
    for name, pairs in nuisance.items():
        require(
            all(set(pair) == {0, 1} and pair[0][1] == pair[1][1] for pair in pairs.values()),
            "Missing or target-changing nuisance counterpart",
        )
        result["nuisance_pairs"][name] = {
            "pairs": len(pairs),
            "verdict_flips": sum(pair[0][0] != pair[1][0] for pair in pairs.values()),
            "both_correct": sum(
                pair[0][0] == pair[0][1] and pair[1][0] == pair[1][1] for pair in pairs.values()
            ),
        }
    if output is not None:
        values = np.asarray(output, dtype=np.float64)
        require(values.shape == truth.shape and np.isfinite(values).all(), "Invalid output margins")
        probability = np.empty_like(values)
        positive = values >= 0
        probability[positive] = 1 / (1 + np.exp(-values[positive]))
        exp_negative = np.exp(values[~positive])
        probability[~positive] = exp_negative / (1 + exp_negative)
        result["conditional_yes_no_score"] = {
            "raw_auroc": rank_auc(truth, values),
            "mean_log_loss": float(np.mean(np.logaddexp(0, values) - truth * values)),
            "brier": float(np.mean((probability - truth) ** 2)),
            "scope": "Final-prefix YES-minus-NO logits; sigmoid conditional on these two tokens",
        }
    return result


def factor_metrics(rows, margins):
    require(
        all(r["condition"].startswith("correction_") for r in rows),
        "Factor truth outside correction",
    )
    truth, values = np.array([[r["state"][f] for f in FIELDS] for r in rows]), np.asarray(margins)
    require(values.shape == truth.shape and np.isfinite(values).all(), "Invalid factor margins")
    bits = (values > 0).astype(np.int64)
    result = {
        "rows": len(rows),
        "all_four_correct": float(np.mean(np.all(truth == bits, axis=1))),
        "factor_order": list(FACTORS),
        "factors": {},
    }
    for column, name in enumerate(FACTORS):
        entry = class_metrics(truth[:, column], bits[:, column])
        entry.update(
            raw_auroc=rank_auc(truth[:, column], values[:, column]),
            class_margin_quantiles_10_50_90={
                str(k): np.quantile(
                    values[truth[:, column] == k, column], [0.1, 0.5, 0.9], method="linear"
                ).tolist()
                for k in (0, 1)
            },
            positive_minus_negative_mean_margin=float(
                values[truth[:, column] == 1, column].mean()
                - values[truth[:, column] == 0, column].mean()
            ),
        )
        result["factors"][name] = entry
    return result


def contrast(contexts, left, right):
    groups = sorted(contexts)
    require(len(groups) == 48, "Need all 48 paired contexts")
    left_values = np.array([contexts[g][left] for g in groups], dtype=np.float64)
    right_values = np.array([contexts[g][right] for g in groups], dtype=np.float64)
    require(
        np.isfinite(left_values).all()
        and np.isfinite(right_values).all()
        and np.isin(left_values * 8, np.arange(9)).all()
        and np.isin(right_values * 8, np.arange(9)).all(),
        "Need eight hard quartets per context",
    )
    delta = left_values - right_values
    # Independently evaluate each draw through its whole-context multiplicities.
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.integers(0, 48, (DRAWS, 48))
    replicates = np.array([np.dot(np.bincount(draw, minlength=48), delta) / 48 for draw in draws])
    return {
        "left": left,
        "right": right,
        "contexts": 48,
        "hard_quartets_per_condition": 384,
        "left_accuracy": float(left_values.mean()),
        "right_accuracy": float(right_values.mean()),
        "difference": float(delta.mean()),
        "conditional_percentile_interval_95": np.quantile(
            replicates, [0.025, 0.975], method="linear"
        ).tolist(),
        "bootstrap_seed": SEED,
        "bootstrap_draws": DRAWS,
        "uncertainty_scope": "Paired whole authored contexts conditional on frozen instruments, checkpoints, templates and bank; not independent rows or a population of renderers",
        "groups": [
            {"group_id": g, "left": float(a), "right": float(b), "difference": float(a - b)}
            for g, a, b in zip(groups, left_values, right_values, strict=True)
        ],
    }


def output_details(rows, tokens):
    """Summarise retained first-token metadata, including every outside candidate."""
    require(
        isinstance(tokens, dict)
        and set(tokens) == {"YES", "NO"}
        and all(type(value) is int and value >= 0 for value in tokens.values())
        and tokens["YES"] != tokens["NO"],
        "Invalid first-token detail candidate IDs",
    )
    require(bool(rows), "Empty first-token detail scope")
    candidate, ties, masses = [], [], []
    for row in rows:
        summary = row.get("output_logits", {})
        argmax, tie_count = summary.get("argmax_token_id"), summary.get("argmax_tie_count")
        require(
            type(argmax) is int and argmax >= 0 and type(tie_count) is int and tie_count >= 1,
            "Invalid retained first-token argmax or tie count",
        )
        logprobs = [summary.get(name) for name in ("yes_logprob", "no_logprob")]
        require(
            all(
                type(value) in (int, float) and np.isfinite(value) and value <= 0
                for value in logprobs
            ),
            "Invalid retained candidate log probabilities",
        )
        mass = float(np.exp(logprobs[0]) + np.exp(logprobs[1]))
        require(mass <= 1 + 1e-6, "Candidate token mass exceeds full-vocabulary mass")
        candidate.append(argmax in tokens.values())
        ties.append(tie_count > 1)
        masses.append(mass)
    return {
        "candidate_first_token_rate": float(np.mean(candidate)),
        "outside_candidate_first_tokens": len(rows) - sum(candidate),
        "full_vocab_argmax_ties": sum(ties),
        "mean_candidate_token_mass": float(np.mean(masses)),
    }


def reconstruct_predictions(rows, features, parameters):
    require(
        features.dtype == np.float32
        and features.ndim == 2
        and len(features) == len(rows)
        and features.shape[1:] == parameters["mean"].shape
        and np.isfinite(features).all(),
        "Invalid selected float32 features",
    )
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        mapped = (features.astype(np.float64) - parameters["mean"]) / parameters["scale"]
        lengths = np.sqrt(np.einsum("ij,ij->i", mapped, mapped))
        # sklearn's frozen map leaves zero and near-zero lengths unchanged.
        lengths[lengths < 10 * np.finfo(np.float64).eps] = 1
        mapped /= lengths[:, None]
    require(np.isfinite(mapped).all(), "Nonfinite mapped features")
    arrays = {"row_ids": np.array([r["row_id"] for r in rows])}
    for arm in ARMS:
        indices = np.array(
            [
                i
                for i, r in enumerate(rows)
                if arm != "Offset_AB_only" or r["renderer"] in ("A", "B")
            ],
            dtype=np.int64,
        )
        source_arm = "Offset" if arm == "Offset_AB_only" else arm
        values = (
            mapped[indices] @ parameters[source_arm + "__coef"].T
            + parameters[source_arm + "__intercept"]
        )
        if arm == "Offset_AB_only":
            for local, index in enumerate(indices):
                if rows[index]["renderer"] == "B":
                    values[local] += parameters["Offset__B_offset"]
        require(
            values.shape == (len(indices), 4) and np.isfinite(values).all(),
            "Invalid reconstructed factor margins",
        )
        bits = (values > 0).astype(np.int64)
        folded = np.empty(len(indices), dtype=np.int64)
        for j, (initial, update, first, second) in enumerate(bits):
            if second == 1:
                answer = 1 - update
            elif first == 1:
                answer = update
            else:
                answer = initial
            folded[j] = answer
        for name, value in (
            ("indices", indices),
            ("factor_margins", values),
            ("factor_predictions", bits),
            ("verdicts", folded),
        ):
            arrays[arm + "__" + name] = value
    return arrays


def reconstruct_metrics(rows, arrays, output, strict, model, answer_token_ids=None):
    groups = validate_rows(rows)
    require(model in MODELS, "Unknown checkpoint")
    require(
        np.asarray(output).shape == np.asarray(strict).shape == (len(rows),)
        and np.asarray(output).dtype == np.float64
        and np.isfinite(output).all()
        and np.asarray(strict).dtype == bool,
        "Invalid output comparator arrays",
    )
    result = {"arms": {}, "factor_diagnostics": {}, "output_baseline": {}, "comparisons": {}}
    contexts = {g: {} for g in groups}
    for arm in ARMS:
        indices = arrays[arm + "__indices"]
        local = [rows[i] for i in indices]
        verdicts, margins = arrays[arm + "__verdicts"], arrays[arm + "__factor_margins"]
        formats = ("A", "B") if arm == "Offset_AB_only" else FORMATS
        result["arms"][arm], result["factor_diagnostics"][arm] = {}, {}
        for fmt, condition in product(formats, CONDITIONS):
            selected = [
                i
                for i, r in enumerate(local)
                if r["renderer"] == fmt and r["condition"] == condition
            ]
            entries = []
            for group in groups:
                within = [i for i in selected if local[i]["group_id"] == group]
                metric = verdict_metrics([local[i] for i in within], verdicts[within])
                entries.append({"group_id": group, **metric})
                if condition == "correction_hard":
                    require(metric["quartets"] == 8, "Wrong hard context denominator")
                    contexts[group][arm + "/" + fmt] = metric["quartet_accuracy"]
            result["arms"][arm][fmt + "/" + condition] = {
                "aggregate": verdict_metrics([local[i] for i in selected], verdicts[selected]),
                "groups": entries,
                "scope": "correction-trained factor heads and supplied fold"
                if condition.startswith("correction_")
                else "out_of_training_construct_control",
            }
        for fmt, stratum in product(
            formats, ("correction_all", "correction_easy", "correction_hard")
        ):
            selected = [
                i
                for i, r in enumerate(local)
                if r["renderer"] == fmt
                and (
                    r["condition"].startswith("correction_")
                    if stratum == "correction_all"
                    else r["condition"] == stratum
                )
            ]
            entries = []
            for group in groups:
                within = [i for i in selected if local[i]["group_id"] == group]
                entries.append(
                    {
                        "group_id": group,
                        **factor_metrics([local[i] for i in within], margins[within]),
                    }
                )
            result["factor_diagnostics"][arm][fmt + "/" + stratum] = {
                "aggregate": factor_metrics([local[i] for i in selected], margins[selected]),
                "groups": entries,
            }
    for fmt, condition in product(FORMATS, CONDITIONS):
        selected = [
            i for i, r in enumerate(rows) if r["renderer"] == fmt and r["condition"] == condition
        ]
        result["output_baseline"][fmt + "/" + condition] = {
            "conditional": verdict_metrics(
                [rows[i] for i in selected],
                (output[selected] > 0).astype(np.int64),
                output[selected],
            ),
            "strict_first_token": {
                "rows": len(selected),
                "correct": int(strict[selected].sum()),
                "accuracy": float(strict[selected].mean()),
            },
            "scope": "Same-forward output token; four-factor supervision and supplied fold differ from direct elicitation",
        }
    if answer_token_ids is not None:
        result["output_first_token_detail"] = {
            fmt + "/" + condition: output_details(
                [r for r in rows if r["renderer"] == fmt and r["condition"] == condition],
                answer_token_ids,
            )
            for fmt, condition in product(FORMATS, CONDITIONS)
        }
    declared = [
        ("C_Mixed_minus_A512", "Mixed512/C", "A512/C"),
        ("Mixed_C_minus_B", "Mixed512/C", "Mixed512/B"),
        *((fmt + "_Mixed_minus_A512", "Mixed512/" + fmt, "A512/" + fmt) for fmt in ("A", "B")),
        *(
            (fmt + "_Mixed_minus_Offset", "Mixed512/" + fmt, "Offset_AB_only/" + fmt)
            for fmt in ("A", "B")
        ),
    ]
    for name, left, right in declared:
        result["comparisons"][name] = contrast(contexts, left, right)
    result["comparisons"]["C_Mixed_minus_A512"]["role"] = (
        "primary" if model == "llama" else "named_secondary_checkpoint"
    )
    result["offset_scope"] = "Defined only on A/B; no C offset assigned, fitted or selected"
    return result


def load_parameters(directory, model, *, allow_fixture=False):
    settings, manifest = (read(directory / name) for name in ("settings.json", "fit_manifest.json"))
    require(
        settings.get("schema") == "format-adaptation-fit-v1"
        and manifest.get("schema") == "format-adaptation-fit-manifest-v1"
        and settings.get("status") == manifest.get("status") == "frozen",
        "Require frozen old instrument",
    )
    require(
        settings.get("model_key") == model and settings.get("site") == SITES[model],
        "Wrong frozen model/site",
    )
    require(
        type(settings.get("test_fixture")) is bool
        and (not settings["test_fixture"] or allow_fixture),
        "Reject fixture fit",
    )
    require(
        settings.get("fit_context")
        == {
            "partition": "fit",
            "test_rows_loaded": 0,
            "fresh_development_rows_loaded": 0,
            "scaler_fitted": False,
        },
        "Invalid historical fit context",
    )
    require(
        manifest.get("input_artifact_sha256") == settings.get("input_artifact_sha256"),
        "Fit input bindings disagree",
    )
    bound_files(settings["input_artifact_sha256"])
    bound_files(settings["source_sha256"])
    require(
        set(manifest.get("output_sha256", {})) == {"settings.json", "coefficients.npz"},
        "Invalid fit output inventory",
    )
    for name, sha in manifest["output_sha256"].items():
        require(digest(directory / name) == sha, "Changed historical fit output: " + name)
    require(
        settings.get("coefficients_sha256") == digest(directory / "coefficients.npz"),
        "Changed fit coefficients",
    )
    policy = settings.get("policy", {})
    require(
        settings.get("policy_sha256") == canonical(policy)
        and policy.get("factor_order") == list(FACTORS)
        and policy.get("factor_fields") == list(FIELDS)
        and policy.get("feature_map") == ["float64", "old_C2_mean_scale", "row_L2"]
        and policy.get("fold") == "1-M1 if B2 else M1 if B1 else I"
        and policy.get("threshold") == "margin > 0; exact zero predicts 0",
        "Wrong historical scoring policy",
    )
    fitting_groups = settings.get("training_group_ids")
    require(
        isinstance(fitting_groups, list)
        and len(fitting_groups) == len(set(fitting_groups)) == 16
        and all(isinstance(g, str) and g for g in fitting_groups),
        "Invalid historical training context roster",
    )
    expected = {"mean", "scale", "Offset__B_offset"}
    expected.update(
        arm + "__" + field for arm in (*MAIN_ARMS, "Offset") for field in ("coef", "intercept")
    )
    with np.load(directory / "coefficients.npz", allow_pickle=False) as archive:
        require(set(archive.files) == expected, "Unexpected safe parameter inventory")
        parameters = {name: archive[name].copy() for name in archive.files}
    width = settings.get("hidden_size")
    require(type(width) is int and width > 0, "Invalid frozen width")
    for name, value in parameters.items():
        shape = (
            (4, width)
            if name.endswith("__coef")
            else (width,)
            if name in ("mean", "scale")
            else (4,)
        )
        require(
            value.dtype == np.float64 and value.shape == shape and np.isfinite(value).all(),
            "Invalid safe parameter: " + name,
        )
    require(np.all(parameters["scale"] > 0), "Nonpositive frozen scale")
    for field in ("coef", "intercept"):
        require(
            np.array_equal(parameters["Offset__" + field], parameters["Ahalf256__" + field]),
            "Offset altered Ahalf parameters",
        )
    return settings, parameters


def load_inputs(campaign, frozen_root, model, *, allow_fixture=False):
    capture, fit = campaign / model, frozen_root / (model + "_fit")
    payload, manifest = (read(capture / name) for name in ("rows.json", "manifest.json"))
    require(
        payload.get("schema") == "transport-capture-rows-v1"
        and manifest.get("schema") == "transport-capture-manifest-v1"
        and manifest.get("status") == "complete",
        "Require complete native capture",
    )
    for value in (payload, manifest):
        require(
            value.get("model_key") == model and value.get("site") == SITES[model],
            "Capture model/site differs",
        )
        require(
            type(value.get("test_fixture")) is bool
            and (not value["test_fixture"] or allow_fixture),
            "Reject fixture capture",
        )
        require(value.get("partition") == "test", "Non-test capture partition")
    require(
        payload["test_fixture"] == manifest["test_fixture"], "Capture fixture identities disagree"
    )
    require(
        manifest.get("completed_rows") == manifest.get("planned_rows") == ROWS,
        "Incomplete capture counts",
    )
    require(
        manifest.get("research_status") == STATUS
        and manifest.get("human_review_complete") is False,
        "Wrong capture research status",
    )
    settings, parameters = load_parameters(fit, model, allow_fixture=allow_fixture)
    require(
        settings["test_fixture"] == payload["test_fixture"],
        "Fit/capture fixture identities disagree",
    )
    rows = payload["rows"]
    validate_rows(rows, settings["training_group_ids"])
    for name, field in (("rows.json", "rows_sha256"), ("features.npz", "features_sha256")):
        require(digest(capture / name) == manifest.get(field), "Changed capture artifact: " + name)
    bindings = source_files(manifest.get("source_sha256"), mandatory=REQUIRED_SOURCES)
    for field in ("input_artifact_sha256", "frozen_fit_sha256"):
        bound_files(manifest.get(field))
        merge_bindings(bindings, manifest[field])
    for name in ("settings.json", "coefficients.npz", "fit_manifest.json"):
        path = fit / name
        require(
            manifest["frozen_fit_sha256"].get(str(path)) == digest(path),
            "Capture used another frozen fit",
        )
    for kind in ("protocol", "authorization"):
        path = Path(manifest.get(kind + "_path", ""))
        require(
            path.is_absolute()
            and path.is_file()
            and digest(path) == manifest.get(kind + "_sha256"),
            "Changed capture " + kind,
        )
        bindings[str(path)] = digest(path)
    protocol = read(manifest["protocol_path"])
    require(
        protocol.get("schema") == "transport-capture-protocol-v1"
        and protocol.get("model_key") == model
        and protocol.get("site") == SITES[model]
        and protocol.get("test_fixture") == payload["test_fixture"]
        and protocol.get("source_sha256") == manifest["source_sha256"]
        and protocol.get("frozen_fit_sha256") == manifest["frozen_fit_sha256"]
        and protocol.get("input_artifact_sha256") == manifest["input_artifact_sha256"],
        "Capture protocol bindings differ",
    )
    planned = protocol.get("planned_rows")
    require(isinstance(planned, list) and len(planned) == ROWS, "Wrong planned roster")
    # Completed rows add measurement summaries, but every prepared field is immutable.
    for plan, completed in zip(planned, rows, strict=True):
        require(
            all(completed.get(k) == value for k, value in plan.items()),
            "Completed row differs from prepared row",
        )
    require(
        protocol.get("bank_sha256") == manifest.get("bank_sha256"), "Capture bank binding differs"
    )
    auth = read(manifest["authorization_path"])
    require(
        auth.get("schema") == "transport-execution-authorization-v1"
        and auth.get("source_sha256") == manifest["source_sha256"]
        and auth.get("bank_sha256") == manifest["bank_sha256"]
        and set(auth.get("models", {})) == set(MODELS)
        and auth["models"][model].get("prepared_protocol_sha256")
        == digest(manifest["protocol_path"]),
        "Both-model capture authorization differs",
    )
    with np.load(capture / "features.npz", allow_pickle=False) as archive:
        require(
            set(archive.files)
            == {"row_ids", "features", "output_margins", "strict_first_token_correct"},
            "Wrong selected capture-array inventory",
        )
        require(
            archive["row_ids"].tolist() == [r["row_id"] for r in rows],
            "Selected capture row order differs",
        )
        features, output, strict = (
            archive[k].copy() for k in ("features", "output_margins", "strict_first_token_correct")
        )
    require(
        features.shape == (ROWS, settings["hidden_size"])
        and features.dtype == np.float32
        and np.isfinite(features).all(),
        "Invalid selected capture features",
    )
    require(
        output.shape == strict.shape == (ROWS,)
        and output.dtype == np.float64
        and np.isfinite(output).all()
        and strict.dtype == bool,
        "Invalid output comparator arrays",
    )
    tokens = payload.get("answer_token_ids", {})
    require(
        set(tokens) == {"YES", "NO"}
        and all(type(v) is int and v >= 0 for v in tokens.values())
        and tokens["YES"] != tokens["NO"],
        "Invalid output candidate token IDs",
    )
    require(
        tokens == protocol.get("tokenizer", {}).get("answer_token_ids"),
        "Output candidate tokens differ from prepared tokenizer",
    )
    for i, row in enumerate(rows):
        summary = row.get("output_logits", {})
        require(
            type(summary.get("yes_minus_no")) in (int, float)
            and np.isfinite(summary["yes_minus_no"])
            and summary["yes_minus_no"] == output[i],
            "Output margin differs from captured summary",
        )
        require(
            type(summary.get("argmax_token_id")) is int,
            "Missing captured full-vocabulary first token",
        )
        require(
            bool(strict[i])
            == (summary["argmax_token_id"] == tokens["YES" if row["gold"] else "NO"]),
            "Strict first-token correctness differs",
        )
    merge_bindings(
        bindings,
        {
            str(capture / n): digest(capture / n)
            for n in ("rows.json", "features.npz", "manifest.json")
        },
    )
    merge_bindings(
        bindings,
        {
            str(fit / n): digest(fit / n)
            for n in ("settings.json", "coefficients.npz", "fit_manifest.json")
        },
    )
    merge_bindings(bindings, settings["input_artifact_sha256"])
    merge_bindings(bindings, settings["source_sha256"])
    return rows, features, parameters, output, strict, tokens, bindings


def compare_tree(expected, actual, path="metrics", counts=None):
    counts = (
        counts
        if counts is not None
        else {"numeric": 0, "exact": 0, "maximum_absolute_difference": 0.0}
    )
    if isinstance(expected, dict):
        require(
            isinstance(actual, dict) and set(expected) == set(actual),
            "Metric key inventory differs at " + path,
        )
        for name, value in expected.items():
            compare_tree(value, actual[name], path + "/" + name, counts)
    elif isinstance(expected, list):
        require(
            isinstance(actual, list) and len(expected) == len(actual),
            "Metric list differs at " + path,
        )
        for i, value in enumerate(expected):
            compare_tree(value, actual[i], path + "/" + str(i), counts)
    elif type(expected) is float:
        require(
            type(actual) in (int, float) and np.isfinite(actual) and abs(expected - actual) <= ATOL,
            "Numeric metric differs at " + path,
        )
        counts["numeric"] += 1
        counts["maximum_absolute_difference"] = max(
            counts["maximum_absolute_difference"], abs(expected - actual)
        )
    else:
        require(
            type(expected) is type(actual) and expected == actual, "Exact metric differs at " + path
        )
        counts["exact"] += 1
    return counts


def compare_saved(campaign, frozen_root, model, arrays, metrics, analysis_manifest):
    analysis, capture, fit = (
        campaign / (model + "_analysis"),
        campaign / model,
        frozen_root / (model + "_fit"),
    )
    require(analysis_manifest.get("classifier_fits") == 0, "Saved analysis fitted a classifier")
    require(
        analysis_manifest.get("source_sha256")
        == digest(ROOT / "src/latent_probes/transport_analysis.py"),
        "Saved analysis source changed",
    )
    for field, directory, names in (
        ("input_sha256", capture, ("rows.json", "features.npz", "manifest.json")),
        ("frozen_fit_sha256", fit, ("settings.json", "coefficients.npz", "fit_manifest.json")),
    ):
        expected = {str(directory / n): digest(directory / n) for n in names}
        require(
            analysis_manifest.get(field) == expected, "Analysis input/fit hash inventory differs"
        )
    require(
        analysis_manifest.get("row_metadata_sha256")
        == canonical(read(capture / "rows.json")["rows"]),
        "Analysis metadata hash differs",
    )
    require(
        set(analysis_manifest.get("output_sha256", {})) == {"results.json", "predictions.npz"},
        "Analysis output inventory differs",
    )
    for name, expected in analysis_manifest["output_sha256"].items():
        require(digest(analysis / name) == expected, "Changed analysis output: " + name)
    maximum, scalar_count = 0.0, 0
    with np.load(analysis / "predictions.npz", allow_pickle=False) as archive:
        require(set(archive.files) == set(arrays), "Saved prediction key inventory differs")
        for name, expected in arrays.items():
            actual = archive[name]
            require(actual.shape == expected.shape, "Saved prediction shape differs: " + name)
            if name.endswith("__factor_margins"):
                require(
                    actual.dtype == np.float64
                    and np.isfinite(actual).all()
                    and np.allclose(expected, actual, atol=ATOL, rtol=0),
                    "Saved factor margins differ: " + name,
                )
                maximum = max(maximum, float(np.max(np.abs(expected - actual))))
            else:
                require(
                    actual.dtype.kind == expected.dtype.kind and np.array_equal(expected, actual),
                    "Saved decisions or indices differ: " + name,
                )
            scalar_count += expected.size
    actual = read(analysis / "results.json")
    require(
        set(actual) == set(metrics) | RESULT_METADATA
        and actual.get("schema") == "belief-renderer-transport-analysis-v1"
        and actual.get("model_key") == model
        and actual.get("test_fixture") is False
        and actual.get("human_review_complete") is False
        and actual.get("research_status") == STATUS
        and isinstance(actual.get("created_at"), str),
        "Saved result identity or inventory differs",
    )
    checks = compare_tree(metrics, {k: actual[k] for k in metrics})
    return {
        "prediction_scalars_compared": scalar_count,
        "maximum_prediction_margin_difference": maximum,
        "metric_comparisons": checks,
        "analysis_artifact_sha256": {
            str(analysis / n): digest(analysis / n)
            for n in ("manifest.json", "predictions.npz", "results.json")
        },
    }


def audit(campaign, frozen_root, output, *, allow_fixture=False):
    campaign, frozen_root, output = (Path(p).resolve() for p in (campaign, frozen_root, output))
    require(
        not output.exists()
        and not output.is_relative_to(campaign)
        and not campaign.is_relative_to(output)
        and not output.is_relative_to(frozen_root)
        and not frozen_root.is_relative_to(output),
        "Use a fresh audit output outside campaign and frozen root",
    )
    output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema": "transport-independent-audit-v1",
        "status": "reconstructing",
        "started_at": now(),
        "campaign": str(campaign),
        "frozen_root": str(frozen_root),
        "test_fixture": allow_fixture,
        "model_calls": 0,
        "classifier_fits": 0,
        "production_functions_imported": False,
        "saved_analysis_opened_before_both_reconstructions_frozen": False,
    }
    try:
        # Check all completion manifests before opening feature arrays. Results and
        # predictions are only checked for existence here; their contents stay closed.
        manifests, bindings, captures = {}, {}, {}
        for model in MODELS:
            for filename in ("rows.json", "features.npz", "manifest.json"):
                require(
                    (campaign / model / filename).is_file(), "Both complete captures are required"
                )
            captured = read(campaign / model / "manifest.json")
            require(captured.get("status") == "complete", "Both complete captures are required")
            captures[model] = captured
            analysis = campaign / (model + "_analysis")
            for filename in ("results.json", "predictions.npz", "manifest.json"):
                require((analysis / filename).is_file(), "Both complete analyses are required")
            manifest = read(analysis / "manifest.json")
            require(
                manifest.get("schema") == "transport-analysis-manifest-v1"
                and manifest.get("status") == "complete",
                "Both complete analyses are required",
            )
            manifests[model] = manifest
            bindings[str(analysis / "manifest.json")] = digest(analysis / "manifest.json")
        for field in ("authorization_sha256", "bank_sha256", "source_sha256", "test_fixture"):
            require(
                field in captures["llama"]
                and captures["llama"][field] == captures["qwen"].get(field),
                "Both-model capture identity differs: " + field,
            )
        reconstructed = {}
        for model in MODELS:
            rows, features, parameters, output_margins, strict, tokens, inputs = load_inputs(
                campaign, frozen_root, model, allow_fixture=allow_fixture
            )
            arrays = reconstruct_predictions(rows, features, parameters)
            del features
            metrics = reconstruct_metrics(rows, arrays, output_margins, strict, model, tokens)
            with (output / (model + "_reconstructed_predictions.npz")).open("xb") as stream:
                np.savez_compressed(stream, **arrays)
            write_new(output / (model + "_reconstructed_metrics.json"), metrics)
            reconstructed[model] = arrays, metrics
            merge_bindings(bindings, inputs)
        bound_files(bindings)
        frozen = {
            "schema": "transport-independent-reconstruction-seal-v1",
            "frozen_at": now(),
            "both_models_reconstructed": list(MODELS),
            "saved_analysis_artifacts_opened": 0,
            "source_sha256": {str(ROOT / p): digest(ROOT / p) for p in AUDIT_FILES},
            "input_sha256": bindings,
            "output_sha256": {p.name: digest(p) for p in sorted(output.glob("*_reconstructed_*"))},
        }
        write_new(output / "reconstruction_seal.json", frozen)
        receipt.update(
            status="comparing_saved_analysis",
            reconstruction_seal_sha256=digest(output / "reconstruction_seal.json"),
        )
        # The first saved predictions/result read is strictly after the both-model seal.
        receipt["models"] = {}
        for model in MODELS:
            arrays, metrics = reconstructed[model]
            receipt["models"][model] = compare_saved(
                campaign, frozen_root, model, arrays, metrics, manifests[model]
            )
        for result in receipt["models"].values():
            bound_files(result["analysis_artifact_sha256"])
        bound_files(bindings)
        bound_files(frozen["source_sha256"])
        require(
            digest(output / "reconstruction_seal.json") == receipt["reconstruction_seal_sha256"],
            "Reconstruction seal changed during comparison",
        )
        require(
            all(digest(output / name) == sha for name, sha in frozen["output_sha256"].items()),
            "Frozen reconstruction changed",
        )
        receipt.update(
            status="pass",
            finished_at=now(),
            input_sha256=bindings,
            source_sha256=frozen["source_sha256"],
            scope="All selected-feature frozen factor margins, strict-zero bits and rowwise folded verdicts; all arm condition and context class/quartet/histogram/nuisance summaries; all correction-only factor strata/context diagnostics; conditional and strict output comparator metrics; six fixed 48-context contrasts with 10000 paired whole-context draws. Offset remains A/B only. Captured first-token summaries are checked against aggregate arrays; full-vocabulary logits and semantic correctness are outside this numerical audit.",
        )
    except BaseException as error:
        receipt.update(
            status="failed_preserved",
            failed_at=now(),
            error_type=type(error).__name__,
            error=str(error),
        )
        write_new(output / "audit_receipt.json", receipt)
        raise
    write_new(output / "audit_receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--frozen-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.campaign, args.frozen_root, args.output)
    print(
        json.dumps({"status": result["status"], "receipt": str(args.output / "audit_receipt.json")})
    )


if __name__ == "__main__":
    main()
