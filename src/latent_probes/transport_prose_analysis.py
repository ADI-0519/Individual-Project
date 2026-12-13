"""Full-denominator prose metrics and named paired frozen-readout comparisons.

This analysis uses the retained parsed decisions. An independent raw-output
parser audit is a separate check. No probabilities, fits or model calls occur.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from .format_adaptation_fit import validate_state
from .storage import atomic_json, canonical_hash, file_sha256, read_json, utc_now

ROOT = Path(__file__).resolve().parents[2]
FACTORS = ("I", "M1", "B1", "B2")
FIELDS = ("initial", "update", "first_receipt", "receipt")
FORMATS = ("B", "C")
GROUPS = tuple(f"transport_{i:02d}" for i in range(48))
SEED, DRAWS = 20261129, 10000
SOURCE_FILES = (
    "src/latent_probes/transport_prose_analysis.py",
    "scripts/analyse_transport_prose.py",
    "tests/test_transport_prose_analysis.py",
    "src/latent_probes/format_adaptation_fit.py",
    "src/latent_probes/storage.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fold(bits):
    initial, message, first, replacement = bits
    return 1 - message if replacement else message if first else initial


def validate_parsed(row):
    parsed = row.get("parsed")
    require(
        isinstance(parsed, dict) and set(parsed) == {"valid", "factors", "verdict", "reason"},
        "Wrong parsed decision shape",
    )
    require(type(parsed["valid"]) is bool, "Validity must be boolean")
    if parsed["valid"]:
        bits = parsed["factors"]
        require(
            isinstance(bits, list)
            and len(bits) == 4
            and all(type(bit) is int and bit in (0, 1) for bit in bits),
            "Valid decision requires four binary integer factors",
        )
        require(
            type(parsed["verdict"]) is int
            and parsed["verdict"] == fold(bits)
            and parsed["reason"] is None,
            "Parsed verdict differs from the supplied fold",
        )
    else:
        require(
            parsed["factors"] is None
            and parsed["verdict"] is None
            and isinstance(parsed["reason"], str)
            and bool(parsed["reason"]),
            "Invalid decisions require null factors/verdict and a reason",
        )
    for flat, nested in (
        ("valid", "valid"),
        ("factor_predictions", "factors"),
        ("verdict", "verdict"),
        ("invalid_reason", "reason"),
    ):
        if flat in row:
            require(row[flat] == parsed[nested], "Flat and nested parsed decision differ")
    return parsed


def validate_rows(rows):
    require(isinstance(rows, list) and len(rows) == 3072, "Need all 3072 B/C hard prose rows")
    require(
        all(isinstance(r.get("row_id"), str) and bool(r["row_id"]) for r in rows)
        and len({r["row_id"] for r in rows}) == len(rows),
        "Missing or repeated prose row identity",
    )
    require({r.get("group_id") for r in rows} == set(GROUPS), "Wrong 48-context prose roster")
    cells = defaultdict(set)
    for row in rows:
        require(
            row.get("renderer") in FORMATS and row.get("condition") == "correction_hard",
            "Prose scope is B/C hard corrections only",
        )
        validate_state(row)
        parsed = validate_parsed(row)
        if "record" in row:
            require(
                not parsed["valid"] or row["record"]["finish_reason"] == "eos",
                "Capped generations cannot be valid decisions",
            )
        state = row["state"]
        cell = tuple(state[field] for field in (*FIELDS, "world", "name_map"))
        key = row["group_id"], row["renderer"]
        require(cell not in cells[key], "Repeated prose formal state")
        cells[key].add(cell)
    expected = {bits for bits in product((0, 1), repeat=6) if bits[0] != bits[1]}
    require(
        all(cells[group, renderer] == expected for group, renderer in product(GROUPS, FORMATS)),
        "Incomplete prose formal-state inventory",
    )


def metric(rows):
    """Count invalids as incorrect, never as predicted class zero."""
    require(bool(rows), "No rows for prose metric")
    verdicts = np.array(
        [r["parsed"]["verdict"] if r["parsed"]["valid"] else -1 for r in rows], dtype=np.int64
    )
    bits = np.array(
        [r["parsed"]["factors"] if r["parsed"]["valid"] else [-1] * 4 for r in rows], dtype=np.int64
    )
    gold = np.array([r["gold"] for r in rows], dtype=np.int64)
    targets = np.array([[r["state"][field] for field in FIELDS] for r in rows], dtype=np.int64)
    valid = np.array([r["parsed"]["valid"] for r in rows], dtype=bool)
    correct = valid & (verdicts == gold)
    factor_correct = valid[:, None] & (bits == targets)
    panels, nuisances = (
        defaultdict(dict),
        {name: defaultdict(dict) for name in ("world", "name_map")},
    )
    for index, row in enumerate(rows):
        s = row["state"]
        key = row["group_id"], row["renderer"], s["update"], s["world"], s["name_map"]
        cell = s["first_receipt"], s["receipt"]
        require(cell not in panels[key], "Duplicate prose receipt cell")
        panels[key][cell] = (bool(correct[index]), bool(valid[index]))
        for name in nuisances:
            key = (
                row["group_id"],
                row["renderer"],
                tuple(sorted((k, v) for k, v in s.items() if k != name)),
            )
            require(s[name] not in nuisances[name][key], "Duplicate prose nuisance counterpart")
            nuisances[name][key][s[name]] = (
                bool(valid[index]),
                int(verdicts[index]),
                bool(correct[index]),
                int(gold[index]),
            )
    require(
        all(set(panel) == set(product((0, 1), repeat=2)) for panel in panels.values()),
        "Incomplete prose receipt quartet",
    )
    histogram = Counter(sum(value[0] for value in panel.values()) for panel in panels.values())
    nuisance_metrics = {}
    for name, pairs in nuisances.items():
        require(
            all(set(pair) == {0, 1} and pair[0][3] == pair[1][3] for pair in pairs.values()),
            "Incomplete or target-changing prose nuisance pair",
        )
        both_valid = sum(pair[0][0] and pair[1][0] for pair in pairs.values())
        flips = sum(
            pair[0][0] and pair[1][0] and pair[0][1] != pair[1][1] for pair in pairs.values()
        )
        both_correct = sum(pair[0][2] and pair[1][2] for pair in pairs.values())
        nuisance_metrics[name] = {
            "pairs": len(pairs),
            "pairs_with_invalid": len(pairs) - both_valid,
            "both_valid_pairs": both_valid,
            "valid_pair_verdict_flips": flips,
            "valid_pair_verdict_flip_rate": flips / both_valid if both_valid else None,
            "valid_pair_verdict_flips_full_denominator_rate": flips / len(pairs),
            "both_correct": both_correct,
            "both_correct_full_denominator_rate": both_correct / len(pairs),
        }
    return {
        "rows": len(rows),
        "valid": int(valid.sum()),
        "invalid": int((~valid).sum()),
        "invalid_rate": float(np.mean(~valid)),
        "correct": int(correct.sum()),
        "row_accuracy": float(correct.mean()),
        "class_counts": {str(bit): int(np.sum(gold == bit)) for bit in (0, 1)},
        "class_recalls": {
            str(bit): float(correct[gold == bit].mean()) if np.any(gold == bit) else None
            for bit in (0, 1)
        },
        "factor_correct": {
            factor: int(factor_correct[:, i].sum()) for i, factor in enumerate(FACTORS)
        },
        "factor_accuracy": {
            factor: float(factor_correct[:, i].mean()) for i, factor in enumerate(FACTORS)
        },
        "all_four_correct": int(np.all(factor_correct, axis=1).sum()),
        "all_four_accuracy": float(np.all(factor_correct, axis=1).mean()),
        "quartets": len(panels),
        "complete_quartets": histogram[4],
        "quartet_accuracy": histogram[4] / len(panels),
        "quartets_with_invalid": sum(
            any(not value[1] for value in panel.values()) for panel in panels.values()
        ),
        "quartet_correct_cells_histogram": {str(i): histogram[i] for i in range(5)},
        "nuisance_pairs": nuisance_metrics,
    }


def join_latent(rows, latent_rows, row_ids, indices, predictions):
    """Join full latent score arrays through explicit row IDs and indices."""
    require(
        len(latent_rows) == 14976 and len({r["row_id"] for r in latent_rows}) == 14976,
        "Need complete unique latent row inventory",
    )
    require(
        len(row_ids) == 14976 and len(set(row_ids)) == 14976, "Wrong latent array row identities"
    )
    metadata = {r["row_id"]: r for r in latent_rows}
    require(set(row_ids) == set(metadata), "Latent array and metadata row IDs differ")
    indices, predictions = np.asarray(indices), np.asarray(predictions)
    require(
        indices.shape == predictions.shape == (14976,)
        and indices.dtype.kind in "iu"
        and predictions.dtype.kind in "iu"
        and set(indices.tolist()) == set(range(14976))
        and np.isin(predictions, (0, 1)).all(),
        "Invalid full Mixed512 score/index inventory",
    )
    by_id = {
        row_ids[int(index)]: int(value) for index, value in zip(indices, predictions, strict=True)
    }
    aligned = []
    for row in rows:
        require(row["row_id"] in metadata, "Prose row has no latent counterpart")
        other = metadata[row["row_id"]]
        require(
            all(
                other[field] == row[field]
                for field in ("group_id", "renderer", "condition", "gold", "state")
            ),
            "Prose/latent counterpart metadata differ",
        )
        aligned.append(by_id[row["row_id"]])
    return np.array(aligned, dtype=np.int64)


def paired_comparison(groups, latent, baseline):
    require(tuple(groups) == GROUPS, "Bootstrap needs all 48 fixed paired contexts")
    left, right = np.array(latent, dtype=float), np.array(baseline, dtype=float)
    require(
        left.shape == right.shape == (48,)
        and np.isfinite(left).all()
        and np.isfinite(right).all()
        and np.isin(left * 8, np.arange(9)).all()
        and np.isin(right * 8, np.arange(9)).all(),
        "Each context needs eight hard quartets",
    )
    delta = left - right
    samples = np.random.default_rng(SEED).integers(0, 48, (DRAWS, 48))
    return {
        "role": "named_descriptive_text_comparison; not a new primary or capacity-matched claim",
        "left": "Mixed512_latent",
        "right": "shared_selected_prose",
        "contexts": 48,
        "hard_quartets_per_condition": 384,
        "left_accuracy": float(left.mean()),
        "right_accuracy": float(right.mean()),
        "difference": float(delta.mean()),
        "conditional_percentile_interval_95": np.quantile(
            delta[samples].mean(axis=1), [0.025, 0.975]
        ).tolist(),
        "bootstrap_seed": SEED,
        "bootstrap_draws": DRAWS,
        "uncertainty_scope": "Whole paired authored contexts conditional on the frozen instruments, selected prose prompt, shared contexts and renderers; excludes fitting/selection uncertainty and is not a capacity-matched comparison",
        "groups": [
            {"group_id": group, "left": float(a), "right": float(b), "difference": float(a - b)}
            for group, a, b in zip(groups, left, right, strict=True)
        ],
    }


def analyse_arrays(rows, latent):
    validate_rows(rows)
    require(set(latent) == {"llama", "qwen"}, "Need both fixed checkpoint comparisons")
    baseline = {}
    for renderer in FORMATS:
        selected = [r for r in rows if r["renderer"] == renderer]
        baseline[renderer] = {
            "aggregate": metric(selected),
            "groups": [
                {"group_id": group, **metric([r for r in selected if r["group_id"] == group])}
                for group in GROUPS
            ],
        }
    comparisons, diagnostics = {}, {}
    for model, data in latent.items():
        predictions = join_latent(
            rows, data["rows"], data["row_ids"], data["indices"], data["predictions"]
        )
        for renderer in FORMATS:
            context = []
            correct, panels = 0, defaultdict(list)
            for row, value in zip(rows, predictions, strict=True):
                if row["renderer"] != renderer:
                    continue
                state = row["state"]
                key = row["group_id"], state["update"], state["world"], state["name_map"]
                panels[key].append(bool(value == row["gold"]))
                correct += int(value == row["gold"])
            require(
                len(panels) == 384 and all(len(panel) == 4 for panel in panels.values()),
                "Wrong matched latent quartet inventory",
            )
            for group in GROUPS:
                matches = [all(panel) for key, panel in panels.items() if key[0] == group]
                require(len(matches) == 8, "Wrong latent context panel count")
                context.append(sum(matches) / 8)
            prose_values = [group["quartet_accuracy"] for group in baseline[renderer]["groups"]]
            comparisons[model + "/" + renderer] = paired_comparison(GROUPS, context, prose_values)
            diagnostics[model + "/" + renderer] = {
                "rows": 1536,
                "correct": correct,
                "row_accuracy": correct / 1536,
                "quartets": 384,
                "complete_quartets": sum(all(panel) for panel in panels.values()),
            }
    return {
        "baseline": baseline,
        "comparisons": comparisons,
        "matched_latent": diagnostics,
        "shared_prose_baselines": 1,
        "factor_order": list(FACTORS),
        "invalid_policy": "Retained in every full denominator; sentinel -1 internally, never predicted class zero",
        "probability_metrics": "Not defined: generated four-bit strings provide no calibrated probabilities; no AUROC or Brier score computed",
    }


def check_bindings(bindings, *, relative=False):
    require(isinstance(bindings, dict) and bindings, "Missing analysis input bindings")
    for name, digest in bindings.items():
        path = (ROOT / name).resolve() if relative else Path(name)
        if relative:
            require(
                not Path(name).is_absolute() and path.is_relative_to(ROOT), "Unsafe source binding"
            )
        require(path.is_file() and file_sha256(path) == digest, "Changed analysis input: " + name)


def load_prose(directory):
    directory = Path(directory).resolve()
    payload, manifest = read_json(directory / "rows.json"), read_json(directory / "manifest.json")
    require(
        payload.get("schema") == "transport-prose-rows-v1"
        and payload.get("test_fixture") is False
        and payload.get("phase") == manifest.get("phase") == "fresh_BC_hard"
        and manifest.get("status") == "complete"
        and manifest.get("completed_rows") == manifest.get("planned_rows") == 3072,
        "Need complete real fresh B/C prose run",
    )
    require(
        file_sha256(directory / "rows.json") == manifest.get("rows_sha256"), "Prose rows changed"
    )
    protocol_path, authorization_path = (
        Path(manifest["protocol_path"]),
        Path(manifest["authorization_path"]),
    )
    require(
        file_sha256(protocol_path) == manifest["protocol_sha256"]
        and file_sha256(authorization_path) == manifest["authorization_sha256"],
        "Prose protocol or authorization changed",
    )
    protocol, authorization = read_json(protocol_path), read_json(authorization_path)
    require(
        protocol.get("schema") == "transport-prose-preparation-v1"
        and protocol.get("test_fixture") is False
        and protocol["bank_sha256"]
        == payload["bank_sha256"]
        == manifest["bank_sha256"]
        == authorization["bank_sha256"]
        and protocol["source_sha256"]
        == manifest["source_sha256"]
        == authorization["source_sha256"],
        "Prose bank/source identity differs",
    )
    require(
        protocol["policy_sha256"]
        == canonical_hash(protocol["policy"])
        == manifest["policy_sha256"],
        "Prose policy identity differs",
    )
    extra = authorization.get("prose", {})
    require(
        extra.get("prepared_protocol_sha256") == manifest["protocol_sha256"]
        and extra.get("qualification_result_sha256") == protocol["qualification_result_sha256"],
        "Prose run lacks matching authorization",
    )
    qualification_path = Path(protocol["qualification_result_path"])
    require(
        file_sha256(qualification_path) == protocol["qualification_result_sha256"],
        "Qualification result changed",
    )
    require(
        payload.get("qualification_result_sha256")
        == manifest.get("qualification_result_sha256")
        == protocol["qualification_result_sha256"],
        "Completed prose qualification hash metadata differs",
    )
    qualification = read_json(qualification_path)
    require(
        qualification.get("status") == "complete"
        and qualification.get("test_fixture") is False
        and qualification["selected_candidate"]
        == protocol["selected_candidate"]
        == manifest["selected_candidate"]
        == payload["selected_candidate"]
        and qualification["qualified"]
        is protocol["qualified"]
        is manifest["qualified"]
        is payload["qualified"]
        and qualification["policy_sha256"] == protocol["policy_sha256"],
        "Qualification selection metadata differs",
    )
    check_bindings(protocol["source_sha256"], relative=True)
    check_bindings(protocol["input_artifact_sha256"])
    check_bindings(protocol["historical_source_sha256"])
    check_bindings(authorization["review_receipt_sha256"], relative=True)
    rows = payload["rows"]
    validate_rows(rows)
    planned = protocol["planned_rows"]
    require(
        len(planned) == len(rows) and [r["row_id"] for r in planned] == [r["row_id"] for r in rows],
        "Prose prepared row inventory changed",
    )
    expected_journals = set()
    for row, original in zip(rows, planned, strict=True):
        require(
            all(row.get(key) == value for key, value in original.items()),
            "Completed prose row differs from exact plan",
        )
        journal_id = row["journal_id"]
        require(
            isinstance(journal_id, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", journal_id),
            "Unsafe prose journal ID",
        )
        expected_journals.add(journal_id)
        journal = directory / "journal" / journal_id
        require(
            not (journal / "failure.json").exists() and read_json(journal / "complete.json") == row,
            "Prose completed journal changed",
        )
        start = read_json(journal / "started.json")
        require(
            start.get("protocol_sha256") == manifest["protocol_sha256"] == row["protocol_sha256"]
            and start.get("journal_id") == journal_id
            and file_sha256(journal / "raw_generation.json") == row["raw_generation_sha256"],
            "Prose raw journal binding changed",
        )
        raw = read_json(journal / "raw_generation.json")
        require(
            raw["generation"] == row["record"] == row["generation"]
            and raw["raw_response"] == row["raw_response"] == row["record"]["text"]
            and row["record"]["prompt_token_ids"] == original["prompt_token_ids"]
            and 0 < len(row["record"]["generated_token_ids"]) <= original["max_new_tokens"],
            "Prose generation or token budget changed",
        )
    require(
        {p.name for p in (directory / "journal").iterdir()} == expected_journals,
        "Unexpected or missing prose journal",
    )
    return (
        rows,
        {
            "selected_candidate": qualification["selected_candidate"],
            "qualified": qualification["qualified"],
            "qualification_result_sha256": protocol["qualification_result_sha256"],
            "qualification_metrics": qualification["metrics"],
            "scope": "Selected on old A/B only; unqualified results retained; one shared comparator",
        },
        {
            str(p): file_sha256(p)
            for p in (
                directory / "rows.json",
                directory / "manifest.json",
                protocol_path,
                authorization_path,
                qualification_path,
            )
        },
    )


def load_latent(directory, model_key):
    directory = Path(directory).resolve()
    manifest, results = (
        read_json(directory / "manifest.json"),
        read_json(directory / "results.json"),
    )
    require(
        manifest.get("schema") == "transport-analysis-manifest-v1"
        and manifest.get("status") == "complete"
        and manifest.get("classifier_fits") == 0
        and results.get("model_key") == model_key
        and results.get("test_fixture") is False,
        "Need complete frozen real latent analysis",
    )
    check_bindings(manifest["input_sha256"])
    check_bindings(manifest["frozen_fit_sha256"])
    require(
        manifest["source_sha256"] == file_sha256(ROOT / "src/latent_probes/transport_analysis.py"),
        "Latent scoring source changed",
    )
    for name in ("predictions.npz", "results.json"):
        require(
            file_sha256(directory / name) == manifest["output_sha256"][name],
            "Latent analysis output changed",
        )
    row_paths = [Path(p) for p in manifest["input_sha256"] if Path(p).name == "rows.json"]
    require(len(row_paths) == 1, "Ambiguous latent capture row input")
    payload = read_json(row_paths[0])
    require(
        payload.get("schema") == "transport-capture-rows-v1"
        and payload.get("model_key") == model_key
        and payload.get("test_fixture") is False
        and canonical_hash(payload["rows"]) == manifest["row_metadata_sha256"],
        "Latent capture metadata changed",
    )
    with np.load(directory / "predictions.npz", allow_pickle=False) as arrays:
        data = {
            "rows": payload["rows"],
            "row_ids": arrays["row_ids"].tolist(),
            "indices": arrays["Mixed512__indices"].copy(),
            "predictions": arrays["Mixed512__verdicts"].copy(),
        }
    return data, {
        str(p): file_sha256(p)
        for p in (
            directory / "manifest.json",
            directory / "results.json",
            directory / "predictions.npz",
            row_paths[0],
        )
    }


def verify_latent_audit(latent_root, latent_audit):
    path = Path(latent_audit).resolve()
    path = path / "audit_receipt.json" if path.is_dir() else path
    receipt = read_json(path)
    require(
        receipt.get("schema") == "transport-independent-audit-v1"
        and receipt.get("status") == "pass"
        and receipt.get("test_fixture") is False
        and receipt.get("production_functions_imported") is False
        and receipt.get("model_calls") == receipt.get("classifier_fits") == 0
        and Path(receipt["campaign"]).resolve() == Path(latent_root).resolve()
        and set(receipt.get("models", {})) == {"llama", "qwen"},
        "Need passing independent audit of both exact latent analyses",
    )
    check_bindings(receipt["input_sha256"])
    check_bindings(receipt["source_sha256"])
    for model in ("llama", "qwen"):
        expected = {
            str((Path(latent_root) / (model + "_analysis") / name).resolve())
            for name in ("manifest.json", "predictions.npz", "results.json")
        }
        bindings = receipt["models"][model]["analysis_artifact_sha256"]
        require(set(bindings) == expected, "Independent latent audit artifact scope differs")
        check_bindings(bindings)
    seal_path = path.parent / "reconstruction_seal.json"
    require(
        file_sha256(seal_path) == receipt["reconstruction_seal_sha256"],
        "Independent latent reconstruction seal changed",
    )
    seal = read_json(seal_path)
    require(
        seal.get("schema") == "transport-independent-reconstruction-seal-v1"
        and seal.get("saved_analysis_artifacts_opened") == 0
        and set(seal["both_models_reconstructed"]) == {"llama", "qwen"},
        "Independent latent reconstruction ordering differs",
    )
    check_bindings(
        {str(path.parent / name): digest for name, digest in seal["output_sha256"].items()}
    )
    return {str(path): file_sha256(path), str(seal_path): file_sha256(seal_path)}


def analyse(prose_run, latent_root, output, *, latent_audit):
    """Analyse only completed runs; no fitting, generation or threshold selection."""
    output = Path(output).resolve()
    require(not output.exists(), "Preserve earlier prose analysis attempts")
    audit_bindings = verify_latent_audit(latent_root, latent_audit)
    rows, qualification, inputs = load_prose(prose_run)
    inputs.update(audit_bindings)
    latent = {}
    for key in ("llama", "qwen"):
        latent[key], bindings = load_latent(Path(latent_root) / (key + "_analysis"), key)
        inputs.update(bindings)
    sources = {str(ROOT / relative): file_sha256(ROOT / relative) for relative in SOURCE_FILES}
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(
        output / "started.json",
        {
            "schema": "transport-prose-analysis-start-v1",
            "created_at": utc_now(),
            "input_sha256": inputs,
            "source_sha256": sources,
        },
    )
    try:
        result = analyse_arrays(rows, latent)
        result.update(
            schema="transport-prose-analysis-v1",
            created_at=utc_now(),
            research_status="prospectively_fixed_agent_audited_exploratory",
            human_review_complete=False,
            test_fixture=False,
            qualification=qualification,
        )
        check_bindings(inputs)
        check_bindings(sources)
        atomic_json(output / "results.json", result)
        atomic_json(
            output / "manifest.json",
            {
                "schema": "transport-prose-analysis-manifest-v1",
                "status": "complete",
                "created_at": utc_now(),
                "input_sha256": inputs,
                "source_sha256": sources,
                "output_sha256": {"results.json": file_sha256(output / "results.json")},
                "model_calls": 0,
                "classifier_fits": 0,
            },
        )
        return result
    except BaseException as error:
        atomic_json(
            output / "failure.json",
            {"failed_at": utc_now(), "error_type": type(error).__name__, "error": str(error)},
        )
        raise
