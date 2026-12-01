"""Frozen-head transport analysis; no fitting, threshold or site selection."""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .format_adaptation_analysis import factor_metrics, verdict_metrics
from .format_adaptation_fit import fold_factors, transform, validate_bundle, validate_state
from .storage import atomic_json, atomic_npz, canonical_hash, file_sha256, read_json, utc_now

ARMS = ("A512", "Mixed512", "Ahalf256")
FORMATS = ("A", "B", "C")
CONDITIONS = ("correction_easy", "correction_hard", "one_step", "asserted")
SEED, DRAWS = 20261129, 10000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_rows(rows):
    require(isinstance(rows, list) and len(rows) == 14976, "Need all 14976 transport rows")
    require(
        all(isinstance(r.get("row_id"), str) and bool(r["row_id"].strip()) for r in rows),
        "Need nonempty string row identities",
    )
    require(len({r["row_id"] for r in rows}) == len(rows), "Duplicate transport row ID")
    groups = {r["group_id"] for r in rows}
    require(groups == {f"transport_{i:02d}" for i in range(48)}, "Wrong fresh context roster")
    cells = defaultdict(set)
    for row in rows:
        require(
            row.get("partition") == row.get("split") == "test" and row["renderer"] in FORMATS,
            "Invalid evaluation split or renderer",
        )
        validate_state(row)
        state = row["state"]
        if row["condition"] == "asserted":
            family, fields = "asserted", ("asserted", "world", "name_map")
        elif row["condition"] == "one_step":
            family, fields = "message", ("initial", "update", "receipt", "world", "name_map")
        else:
            family, fields = (
                "correction",
                ("initial", "update", "first_receipt", "receipt", "world", "name_map"),
            )
        key = (row["group_id"], row["renderer"], family)
        cell = tuple(state[f] for f in fields)
        require(cell not in cells[key], "Duplicate formal counterpart")
        cells[key].add(cell)
    for group, fmt, family in product(
        sorted(groups), FORMATS, ("asserted", "message", "correction")
    ):
        dimension = {"asserted": 3, "message": 5, "correction": 6}[family]
        require(
            cells[group, fmt, family] == set(product((0, 1), repeat=dimension)),
            "Incomplete full crossed test roster",
        )
    return sorted(groups)


def fixed_scores(rows, features, arrays):
    validate_rows(rows)
    features = np.asarray(features)
    require(features.ndim == 2 and len(features) == len(rows), "Wrong selected-feature shape")
    x = transform(features, arrays["mean"], arrays["scale"])
    result = {}
    for arm in ARMS:
        margins = x @ arrays[arm + "__coef"].T + arrays[arm + "__intercept"]
        require(
            margins.shape == (len(rows), 4) and np.isfinite(margins).all(),
            "Nonfinite frozen margins",
        )
        bits = (margins > 0).astype(np.int64)
        result[arm] = {
            "indices": np.arange(len(rows)),
            "factor_margins": margins,
            "factor_predictions": bits,
            "verdicts": fold_factors(bits),
        }
    ab = np.array([i for i, r in enumerate(rows) if r["renderer"] in ("A", "B")])
    margins = x[ab] @ arrays["Offset__coef"].T + arrays["Offset__intercept"]
    margins += (
        np.array([rows[i]["renderer"] == "B" for i in ab])[:, None] * arrays["Offset__B_offset"]
    )
    bits = (margins > 0).astype(np.int64)
    result["Offset_AB_only"] = {
        "indices": ab,
        "factor_margins": margins,
        "factor_predictions": bits,
        "verdicts": fold_factors(bits),
    }
    return result


def context_contrast(values, left, right):
    groups = sorted(values)
    require(len(groups) == 48, "Uncertainty requires all 48 paired contexts")
    a = np.array([values[g][left] for g in groups], dtype=np.float64)
    b = np.array([values[g][right] for g in groups], dtype=np.float64)
    require(
        np.isfinite(a).all()
        and np.isfinite(b).all()
        and np.isin(a * 8, np.arange(9)).all()
        and np.isin(b * 8, np.arange(9)).all(),
        "Need eight hard quartets per context",
    )
    delta = a - b
    samples = np.random.default_rng(SEED).integers(0, 48, (DRAWS, 48))
    return {
        "left": left,
        "right": right,
        "contexts": 48,
        "hard_quartets_per_condition": 384,
        "left_accuracy": float(a.mean()),
        "right_accuracy": float(b.mean()),
        "difference": float(delta.mean()),
        "conditional_percentile_interval_95": np.quantile(
            delta[samples].mean(axis=1), [0.025, 0.975]
        ).tolist(),
        "bootstrap_seed": SEED,
        "bootstrap_draws": DRAWS,
        "uncertainty_scope": "Paired whole authored contexts conditional on frozen instruments, checkpoints, templates and bank; not independent rows or a population of renderers",
        "groups": [
            {"group_id": g, "left": float(av), "right": float(bv), "difference": float(av - bv)}
            for g, av, bv in zip(groups, a, b, strict=True)
        ],
    }


def output_token_details(rows, tokens):
    require(
        set(tokens) == {"YES", "NO"} and tokens["YES"] != tokens["NO"],
        "Wrong answer token identities",
    )
    result = {}
    for fmt, condition in product(FORMATS, CONDITIONS):
        summaries = [
            r["output_logits"] for r in rows if r["renderer"] == fmt and r["condition"] == condition
        ]
        mass = np.array([np.exp(s["yes_logprob"]) + np.exp(s["no_logprob"]) for s in summaries])
        require(
            len(summaries) > 0
            and np.isfinite(mass).all()
            and (mass >= 0).all()
            and (mass <= 1 + 1e-12).all(),
            "Invalid candidate probability mass",
        )
        candidates = [s["argmax_token_id"] in (tokens["YES"], tokens["NO"]) for s in summaries]
        result[fmt + "/" + condition] = {
            "candidate_first_token_rate": float(np.mean(candidates)),
            "outside_candidate_first_tokens": len(summaries) - sum(candidates),
            "full_vocab_argmax_ties": sum(s["argmax_tie_count"] > 1 for s in summaries),
            "mean_candidate_token_mass": float(mass.mean()),
        }
    return result


def analyse_arrays(
    rows, scores, output_margins, strict_correct, *, model_key, answer_token_ids=None
):
    groups = validate_rows(rows)
    require(set(scores) == {*ARMS, "Offset_AB_only"}, "Missing or extra frozen arms")
    values, strict = np.asarray(output_margins), np.asarray(strict_correct)
    require(
        values.shape == strict.shape == (len(rows),)
        and np.isfinite(values).all()
        and strict.dtype == bool,
        "Invalid output comparator",
    )
    result = {"arms": {}, "factor_diagnostics": {}, "output_baseline": {}, "comparisons": {}}
    context_values = {g: {} for g in groups}
    for arm, score in scores.items():
        expected = [
            i
            for i, row in enumerate(rows)
            if arm != "Offset_AB_only" or row["renderer"] in ("A", "B")
        ]
        require(np.array_equal(score["indices"], expected), "Arm row roster/order differs")
        margins = np.asarray(score["factor_margins"])
        require(
            margins.shape == (len(expected), 4) and np.isfinite(margins).all(), "Invalid margins"
        )
        bits = (margins > 0).astype(np.int64)
        require(
            np.array_equal(bits, score["factor_predictions"])
            and np.array_equal(fold_factors(bits), score["verdicts"]),
            "Wrong bit decisions or supplied fold",
        )
        local = [rows[i] for i in expected]
        result["arms"][arm], result["factor_diagnostics"][arm] = {}, {}
        for fmt, condition in product(
            ("A", "B") if arm == "Offset_AB_only" else FORMATS, CONDITIONS
        ):
            indices = [
                i
                for i, r in enumerate(local)
                if r["renderer"] == fmt and r["condition"] == condition
            ]
            entries = []
            for group in groups:
                within = [i for i in indices if local[i]["group_id"] == group]
                metric = verdict_metrics([local[i] for i in within], score["verdicts"][within])
                entries.append({"group_id": group, **metric})
                if condition == "correction_hard":
                    context_values[group][arm + "/" + fmt] = metric["quartet_accuracy"]
            result["arms"][arm][fmt + "/" + condition] = {
                "aggregate": verdict_metrics(
                    [local[i] for i in indices], score["verdicts"][indices]
                ),
                "groups": entries,
                "scope": "correction-trained factor heads and supplied fold"
                if condition.startswith("correction_")
                else "out_of_training_construct_control",
            }
        for fmt, stratum in product(
            ("A", "B") if arm == "Offset_AB_only" else FORMATS,
            ("correction_all", "correction_easy", "correction_hard"),
        ):
            indices = [
                i
                for i, row in enumerate(local)
                if row["renderer"] == fmt
                and (
                    row["condition"].startswith("correction_")
                    if stratum == "correction_all"
                    else row["condition"] == stratum
                )
            ]
            result["factor_diagnostics"][arm][fmt + "/" + stratum] = {
                "aggregate": factor_metrics([local[i] for i in indices], margins[indices]),
                "groups": [
                    {
                        "group_id": group,
                        **factor_metrics(
                            [local[i] for i in indices if local[i]["group_id"] == group],
                            margins[[i for i in indices if local[i]["group_id"] == group]],
                        ),
                    }
                    for group in groups
                ],
            }
    values, strict = np.asarray(output_margins), np.asarray(strict_correct)
    require(
        values.shape == strict.shape == (len(rows),)
        and np.isfinite(values).all()
        and strict.dtype == bool,
        "Invalid output comparator",
    )
    for fmt, condition in product(FORMATS, CONDITIONS):
        indices = [
            i for i, r in enumerate(rows) if r["renderer"] == fmt and r["condition"] == condition
        ]
        subset = [rows[i] for i in indices]
        result["output_baseline"][fmt + "/" + condition] = {
            "conditional": verdict_metrics(
                subset, (values[indices] > 0).astype(int), values[indices]
            ),
            "strict_first_token": {
                "rows": len(indices),
                "correct": int(strict[indices].sum()),
                "accuracy": float(strict[indices].mean()),
            },
            "scope": "Same-forward output token; four-factor supervision and supplied fold differ from direct elicitation",
        }
    result["comparisons"]["C_Mixed_minus_A512"] = context_contrast(
        context_values, "Mixed512/C", "A512/C"
    )
    result["comparisons"]["C_Mixed_minus_A512"]["role"] = (
        "primary" if model_key == "llama" else "named_secondary_checkpoint"
    )
    result["comparisons"]["Mixed_C_minus_B"] = context_contrast(
        context_values, "Mixed512/C", "Mixed512/B"
    )
    for fmt in ("A", "B"):
        result["comparisons"][fmt + "_Mixed_minus_A512"] = context_contrast(
            context_values, "Mixed512/" + fmt, "A512/" + fmt
        )
        result["comparisons"][fmt + "_Mixed_minus_Offset"] = context_contrast(
            context_values, "Mixed512/" + fmt, "Offset_AB_only/" + fmt
        )
    result["offset_scope"] = "Defined only on A/B; no C offset assigned, fitted or selected"
    if answer_token_ids is not None:
        result["output_first_token_detail"] = output_token_details(rows, answer_token_ids)
    return result


def verify_capture_journals(capture, payload, manifest, features, margins, strict):
    """Bind every aggregate value to its authorized prepared input and journal."""
    from .fresh_readout_capture import _completed
    from .transport_capture import verify_authorization

    protocol_path = Path(manifest["protocol_path"])
    authorization = Path(manifest["authorization_path"])
    require(
        file_sha256(protocol_path) == manifest.get("protocol_sha256")
        and file_sha256(authorization) == manifest.get("authorization_sha256"),
        "Changed capture protocol or authorization",
    )
    protocol, _ = verify_authorization(protocol_path.parent, authorization)
    require(
        manifest.get("source_sha256") == protocol["source_sha256"]
        and manifest.get("bank_sha256") == protocol["bank_sha256"]
        and manifest.get("frozen_fit_sha256") == protocol["frozen_fit_sha256"]
        and manifest.get("completed_rows") == manifest.get("planned_rows") == len(payload["rows"]),
        "Capture manifest differs from authorized fixed inventory",
    )
    require(
        payload.get("answer_token_ids") == protocol["tokenizer"]["answer_token_ids"],
        "Output token IDs changed",
    )
    planned = protocol["planned_rows"]
    rows = payload["rows"]
    require(
        len(planned) == len(rows) and [r["row_id"] for r in planned] == [r["row_id"] for r in rows],
        "Missing or reordered prepared row",
    )
    journal = capture / "journal"
    require(
        journal.is_dir() and {p.name for p in journal.iterdir()} == {r["row_id"] for r in rows},
        "Missing or unexpected row journal",
    )
    site_index = protocol["sites"].index(protocol["site"])
    for index, (row, original) in enumerate(zip(rows, planned, strict=True)):
        require(
            all(row.get(k) == v for k, v in original.items()),
            "Captured input changed from preparation",
        )
        directory = journal / row["row_id"]
        record = _completed(directory, original, protocol, manifest["protocol_sha256"])
        require(
            record is not None and canonical_hash(record) == canonical_hash(row),
            "Aggregate row differs from completed journal",
        )
        with np.load(directory / "arrays.npz", allow_pickle=False) as saved:
            require(
                np.array_equal(saved["features"][site_index], features[index]),
                "Aggregate selected features differ from row journal",
            )
        target_token = payload["answer_token_ids"]["YES" if row["gold"] else "NO"]
        require(
            float(margins[index]) == row["output_logits"]["yes_minus_no"]
            and bool(strict[index]) == (row["output_logits"]["argmax_token_id"] == target_token),
            "Aggregate output score differs from row journal",
        )
    engineering = _completed(
        capture / "engineering", protocol["engineering_row"], protocol, manifest["protocol_sha256"]
    )
    require(
        engineering is not None and engineering["capture"]["hook_alignment_checked"] is True,
        "Missing excluded engineering alignment evidence",
    )
    return {
        "completed_rows_verified": len(rows),
        "selected_feature_rows_verified": len(rows),
        "output_rows_verified": len(rows),
        "prepared_protocol_sha256": manifest["protocol_sha256"],
        "authorization_sha256": manifest["authorization_sha256"],
    }


def analyse_capture(capture, frozen_fit, output):
    capture, frozen_fit, output = Path(capture), Path(frozen_fit), Path(output)
    require(not output.exists(), "Preserve previous analysis attempts")
    payload, manifest = (read_json(capture / name) for name in ("rows.json", "manifest.json"))
    require(
        payload.get("schema") == "transport-capture-rows-v1"
        and manifest.get("status") == "complete",
        "Require complete real capture",
    )
    require(payload.get("test_fixture") is False, "No fixture research outcomes")
    rows = payload["rows"]
    validate_rows(rows)
    settings, arrays = validate_bundle(frozen_fit)
    require(
        payload["model_key"] == settings["model_key"] and payload["site"] == settings["site"],
        "Wrong frozen instrument",
    )
    # Both capture files and instrument identities are checked before score arrays.
    for name, field in (("rows.json", "rows_sha256"), ("features.npz", "features_sha256")):
        require(
            file_sha256(capture / name) == manifest.get(field), "Changed capture artifact: " + name
        )
    with np.load(capture / "features.npz", allow_pickle=False) as archive:
        require(archive["row_ids"].tolist() == [r["row_id"] for r in rows], "Feature order differs")
        features, margins, strict = (
            archive[k].copy() for k in ("features", "output_margins", "strict_first_token_correct")
        )
    protocol = read_json(manifest["protocol_path"])
    require(
        Path(protocol["frozen_fit"]).resolve() == frozen_fit.resolve(),
        "Analysis must use the authorized frozen bundle",
    )
    journal_verification = verify_capture_journals(
        capture, payload, manifest, features, margins, strict
    )
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(
        output / "started.json", {"created_at": utc_now(), "scope": "Frozen analysis, no fits"}
    )
    with threadpool_limits(limits=4):
        scores = fixed_scores(rows, features, arrays)
        result = analyse_arrays(
            rows,
            scores,
            margins,
            strict,
            model_key=payload["model_key"],
            answer_token_ids=payload["answer_token_ids"],
        )
    saved = {"row_ids": np.array([r["row_id"] for r in rows])}
    for arm, score in scores.items():
        for name, value in score.items():
            saved[arm + "__" + name] = value
    atomic_npz(output / "predictions.npz", **saved)
    result.update(
        schema="belief-renderer-transport-analysis-v1",
        created_at=utc_now(),
        model_key=payload["model_key"],
        human_review_complete=False,
        research_status="prospectively_fixed_agent_audited_exploratory",
        test_fixture=False,
    )
    atomic_json(output / "results.json", result)
    atomic_json(
        output / "manifest.json",
        {
            "schema": "transport-analysis-manifest-v1",
            "status": "complete",
            "created_at": utc_now(),
            "input_sha256": {
                str(capture / n): file_sha256(capture / n)
                for n in ("rows.json", "features.npz", "manifest.json")
            },
            "frozen_fit_sha256": {
                str(frozen_fit / n): file_sha256(frozen_fit / n)
                for n in ("settings.json", "coefficients.npz", "fit_manifest.json")
            },
            "output_sha256": {
                n: file_sha256(output / n) for n in ("predictions.npz", "results.json")
            },
            "source_sha256": file_sha256(__file__),
            "classifier_fits": 0,
            "row_metadata_sha256": canonical_hash(rows),
            "journal_verification": journal_verification,
        },
    )
    return result
