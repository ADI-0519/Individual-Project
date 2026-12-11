"""Independent raw-generation and full-denominator transport prose audit.

Imports only the standard library and NumPy. Reconstructs qualification,
selection, fresh decisions, all baseline metrics and named paired comparisons
before opening the saved prose analysis. No models, fitting or parser repair.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("initial", "update", "first_receipt", "receipt")
FACTORS = ("I", "M1", "B1", "B2")
GROUPS = tuple(f"transport_{i:02d}" for i in range(48))
CAPS = {"R0": 8, "R1": 128}
STATUS = "prospectively_fixed_agent_audited_exploratory"
SOURCES = (
    "scripts/audit_transport_prose.py",
    "tests/test_audit_transport_prose.py",
    "src/latent_probes/transport_prose_analysis.py",
    "scripts/analyse_transport_prose.py",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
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


def bind_files(bindings):
    require(isinstance(bindings, dict) and bindings, "Missing file hash bindings")
    for name, expected in bindings.items():
        path = Path(name)
        require(
            path.is_absolute() and path.is_file() and digest(path) == expected,
            "Changed bound file: " + name,
        )


def add_bindings(target, incoming):
    for name, sha in incoming.items():
        require(name not in target or target[name] == sha, "Conflicting input hashes: " + name)
        target[name] = sha


def sources(bindings, *, fresh=False):
    require(isinstance(bindings, dict) and bindings, "Missing prospective source closure")
    result = {}
    for name, sha in bindings.items():
        path = (ROOT / name).resolve()
        require(not Path(name).is_absolute() and path.is_relative_to(ROOT), "Unsafe source path")
        require(path.is_file() and digest(path) == sha, "Changed sealed source: " + name)
        result[str(path)] = sha
    if fresh:
        require(
            set(SOURCES).issubset(bindings), "Prose auditor/analysis absent from fresh source seal"
        )
    return result


def compare_tree(expected, actual, path="result", counts=None):
    counts = (
        counts
        if counts is not None
        else {"exact": 0, "numeric": 0, "maximum_absolute_difference": 0.0}
    )
    if isinstance(expected, dict):
        require(
            isinstance(actual, dict) and set(expected) == set(actual),
            "Dictionary keys differ: " + path,
        )
        for key, value in expected.items():
            compare_tree(value, actual[key], path + "/" + key, counts)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(expected) == len(actual), "List differs: " + path)
        for i, value in enumerate(expected):
            compare_tree(value, actual[i], path + "/" + str(i), counts)
    elif type(expected) is float:
        require(
            type(actual) in (int, float)
            and np.isfinite(actual)
            and abs(expected - actual) <= 1e-10,
            "Numeric value differs: " + path,
        )
        counts["numeric"] += 1
        counts["maximum_absolute_difference"] = max(
            counts["maximum_absolute_difference"], abs(expected - actual)
        )
    else:
        require(
            type(actual) is type(expected) and actual == expected, "Exact value differs: " + path
        )
        counts["exact"] += 1
    return counts


def fold(bits):
    initial, message, first, second = bits
    if second == 1:
        return 1 - message
    if first == 1:
        return message
    return initial


def reparse(text, candidate, finish_reason):
    require(candidate in CAPS, "Unknown finite candidate")
    result = {"valid": False, "factors": None, "verdict": None, "reason": None}
    if finish_reason != "eos":
        result["reason"] = "Generation did not finish at EOS"
        return result
    if not isinstance(text, str):
        result["reason"] = "Output must be text"
        return result
    stripped = text.strip()
    if candidate == "R0":
        digits = stripped if re.fullmatch("[01]{4}", stripped) else None
    else:
        lines = [line.strip() for line in stripped.splitlines() if line.strip()]
        matched = re.fullmatch("FACTORS:([01]{4})", lines[-1]) if lines else None
        digits = matched[1] if matched else None
    if digits is None:
        result["reason"] = "Output does not match the frozen parser"
        return result
    bits = [ord(character) - ord("0") for character in digits]
    return {"valid": True, "factors": bits, "verdict": fold(bits), "reason": None}


def check_formal(row):
    state = row.get("state")
    require(
        isinstance(state, dict)
        and set(state) == {"group_id", "mechanism", *FIELDS, "world", "name_map"},
        "Wrong correction formal fields",
    )
    require(
        state["group_id"] == row["group_id"] and state["mechanism"] == "correction",
        "Wrong formal group/mechanism",
    )
    for field in (*FIELDS, "world", "name_map"):
        require(
            type(state[field]) is int and state[field] in (0, 1),
            "Formal bits require integer zero/one",
        )
    require(
        row["condition"]
        == ("correction_easy" if state["initial"] == state["update"] else "correction_hard"),
        "Wrong correction stratum",
    )
    require(
        type(row.get("gold")) is int and row["gold"] == fold([state[f] for f in FIELDS]),
        "Formal gold differs",
    )


def validate_roster(rows, phase):
    expected_count = 512 if phase == "old_AB_qualification" else 3072
    require(isinstance(rows, list) and len(rows) == expected_count, "Wrong fixed prose row count")
    require(len({r.get("journal_id") for r in rows}) == expected_count, "Repeated prose journal")
    cells, counterparts = defaultdict(set), defaultdict(dict)
    for row in rows:
        check_formal(row)
        candidate, group, fmt, state = (
            row["candidate"],
            row["group_id"],
            row["renderer"],
            row["state"],
        )
        require(
            candidate in CAPS and isinstance(row.get("row_id"), str) and row["row_id"],
            "Wrong candidate/row identity",
        )
        bits = tuple(state[f] for f in (*FIELDS, "world", "name_map"))
        require(bits not in cells[candidate, group, fmt], "Repeated formal prose cell")
        cells[candidate, group, fmt].add(bits)
        key = candidate, group, bits
        require(fmt not in counterparts[key], "Repeated renderer counterpart")
        counterparts[key][fmt] = row["row_id"]
    if phase == "old_AB_qualification":
        expected_keys = set(product(CAPS, (f"adapt_test_{i:02d}" for i in range(8)), ("A", "B")))
        require(set(cells) == expected_keys, "Wrong exposed A/B qualification roster")
        for (candidate, group, fmt), observed in cells.items():
            index = int(group.rsplit("_", 1)[1])
            expected = {(*bits, (index // 2) % 2, index % 2) for bits in product((0, 1), repeat=4)}
            require(observed == expected, "Wrong qualification path/nuisance inventory")
    else:
        require(
            phase == "fresh_BC_hard" and len({r["candidate"] for r in rows}) == 1,
            "Wrong fresh phase or mixed policies",
        )
        candidate = rows[0]["candidate"]
        require(
            set(cells) == set(product((candidate,), GROUPS, ("B", "C"))),
            "Wrong fresh 48-context B/C roster",
        )
        expected = {bits for bits in product((0, 1), repeat=6) if bits[0] != bits[1]}
        require(
            all(observed == expected for observed in cells.values()),
            "Incomplete crossed B/C hard paths",
        )
        require(len({r["row_id"] for r in rows}) == 3072, "Repeated fresh row ID")


def qualification_metrics(rows):
    require(len(rows) == 256, "Need 256 qualification records per candidate")
    formats = {}
    for fmt in ("A", "B"):
        selected = [r for r in rows if r["renderer"] == fmt]
        require(len(selected) == 128, "Need 128 qualification rows per format")
        correct, all_four, panels = [0] * 4, 0, defaultdict(dict)
        for row in selected:
            parsed, state = row["parsed"], row["state"]
            target = [state[f] for f in FIELDS]
            if parsed["valid"]:
                for j in range(4):
                    correct[j] += parsed["factors"][j] == target[j]
                all_four += parsed["factors"] == target
            key = (
                row["group_id"],
                state["initial"],
                state["update"],
                state["world"],
                state["name_map"],
            )
            cell = state["first_receipt"], state["receipt"]
            require(cell not in panels[key], "Repeated qualification receipt cell")
            panels[key][cell] = parsed["valid"] and parsed["verdict"] == row["gold"]
        require(
            len(panels) == 32
            and all(set(p) == set(product((0, 1), repeat=2)) for p in panels.values()),
            "Incomplete qualification quartet",
        )
        complete = sum(all(p.values()) for p in panels.values())
        formats[fmt] = {
            "rows": 128,
            "factor_correct": correct,
            "factor_accuracy": [v / 128 for v in correct],
            "all_four_correct": all_four,
            "all_four_rate": all_four / 128,
            "complete_quartets": complete,
            "quartets": 32,
            "quartet_rate": complete / 32,
        }
    invalid = sum(not row["parsed"]["valid"] for row in rows)
    passed = invalid / 256 <= 0.02 and all(
        min(m["factor_accuracy"]) >= 0.9 and m["quartet_rate"] >= 0.75 for m in formats.values()
    )
    return {
        "formats": formats,
        "invalid": invalid,
        "invalid_rate": invalid / 256,
        "passed_gate": passed,
    }


def choose(metrics):
    require(set(metrics) == set(CAPS), "Need both finite candidates")
    ranked = []
    for candidate in CAPS:
        entry = metrics[candidate]
        ranked.append(
            (
                (
                    entry["passed_gate"],
                    min(m["quartet_rate"] for m in entry["formats"].values()),
                    min(m["all_four_rate"] for m in entry["formats"].values()),
                    -entry["invalid_rate"],
                    -CAPS[candidate],
                    candidate == "R0",
                ),
                candidate,
            )
        )
    return max(ranked)[1]


def metric(rows):
    require(bool(rows), "Empty prose metric")
    correct, valid, factors = [], [], [0] * 4
    all_four, panels = 0, defaultdict(dict)
    nuisances = {name: defaultdict(dict) for name in ("world", "name_map")}
    for row in rows:
        parsed, state = row["parsed"], row["state"]
        ok = parsed["valid"] and parsed["verdict"] == row["gold"]
        correct.append(ok)
        valid.append(parsed["valid"])
        target = [state[f] for f in FIELDS]
        if parsed["valid"]:
            for j in range(4):
                factors[j] += parsed["factors"][j] == target[j]
            all_four += parsed["factors"] == target
        key = row["group_id"], row["renderer"], state["update"], state["world"], state["name_map"]
        cell = state["first_receipt"], state["receipt"]
        require(cell not in panels[key], "Repeated fresh quartet cell")
        panels[key][cell] = ok, parsed["valid"]
        for name, pairs in nuisances.items():
            key = (
                row["group_id"],
                row["renderer"],
                tuple(sorted((k, v) for k, v in state.items() if k != name)),
            )
            require(state[name] not in pairs[key], "Repeated nuisance counterpart")
            pairs[key][state[name]] = parsed["valid"], parsed["verdict"], ok, row["gold"]
    require(
        all(set(panel) == set(product((0, 1), repeat=2)) for panel in panels.values()),
        "Incomplete fresh quartet",
    )
    histogram = Counter(sum(cell[0] for cell in p.values()) for p in panels.values())
    nuisance = {}
    for name, pairs in nuisances.items():
        require(
            all(set(pair) == {0, 1} and pair[0][3] == pair[1][3] for pair in pairs.values()),
            "Missing/target-changing nuisance pair",
        )
        both_valid = sum(p[0][0] and p[1][0] for p in pairs.values())
        flips = sum(p[0][0] and p[1][0] and p[0][1] != p[1][1] for p in pairs.values())
        both_correct = sum(p[0][2] and p[1][2] for p in pairs.values())
        nuisance[name] = {
            "pairs": len(pairs),
            "pairs_with_invalid": len(pairs) - both_valid,
            "both_valid_pairs": both_valid,
            "valid_pair_verdict_flips": flips,
            "valid_pair_verdict_flip_rate": flips / both_valid if both_valid else None,
            "valid_pair_verdict_flips_full_denominator_rate": flips / len(pairs),
            "both_correct": both_correct,
            "both_correct_full_denominator_rate": both_correct / len(pairs),
        }
    truth_counts = {str(k): sum(r["gold"] == k for r in rows) for k in (0, 1)}
    n = len(rows)
    return {
        "rows": n,
        "valid": sum(valid),
        "invalid": n - sum(valid),
        "invalid_rate": (n - sum(valid)) / n,
        "correct": sum(correct),
        "row_accuracy": sum(correct) / n,
        "class_counts": truth_counts,
        "class_recalls": {
            str(k): sum(ok for r, ok in zip(rows, correct, strict=True) if r["gold"] == k)
            / truth_counts[str(k)]
            if truth_counts[str(k)]
            else None
            for k in (0, 1)
        },
        "factor_correct": dict(zip(FACTORS, factors, strict=True)),
        "factor_accuracy": dict(zip(FACTORS, (v / n for v in factors), strict=True)),
        "all_four_correct": all_four,
        "all_four_accuracy": all_four / n,
        "quartets": len(panels),
        "complete_quartets": histogram[4],
        "quartet_accuracy": histogram[4] / len(panels),
        "quartets_with_invalid": sum(
            any(not cell[1] for cell in panel.values()) for panel in panels.values()
        ),
        "quartet_correct_cells_histogram": {str(k): histogram[k] for k in range(5)},
        "nuisance_pairs": nuisance,
    }


def paired(left, right):
    a, b = np.array(left, dtype=np.float64), np.array(right, dtype=np.float64)
    require(
        a.shape == b.shape == (48,)
        and np.isin(a * 8, np.arange(9)).all()
        and np.isin(b * 8, np.arange(9)).all(),
        "Need eight quartets in each of 48 contexts",
    )
    delta = a - b
    draws = np.random.Generator(np.random.PCG64(20261129)).integers(0, 48, (10000, 48))
    values = np.array([np.dot(np.bincount(draw, minlength=48), delta) / 48 for draw in draws])
    return {
        "role": "named_descriptive_text_comparison; not a new primary or capacity-matched claim",
        "left": "Mixed512_latent",
        "right": "shared_selected_prose",
        "contexts": 48,
        "hard_quartets_per_condition": 384,
        "left_accuracy": float(a.mean()),
        "right_accuracy": float(b.mean()),
        "difference": float(delta.mean()),
        "conditional_percentile_interval_95": np.quantile(values, [0.025, 0.975]).tolist(),
        "bootstrap_seed": 20261129,
        "bootstrap_draws": 10000,
        "uncertainty_scope": "Whole paired authored contexts conditional on the frozen instruments, selected prose prompt, shared contexts and renderers; excludes fitting/selection uncertainty and is not a capacity-matched comparison",
        "groups": [
            {"group_id": g, "left": float(x), "right": float(y), "difference": float(x - y)}
            for g, x, y in zip(GROUPS, a, b, strict=True)
        ],
    }


def reconstruct(rows, latent):
    validate_roster(rows, "fresh_BC_hard")
    require(set(latent) == {"llama", "qwen"}, "Both checkpoints required")
    result = {
        "baseline": {},
        "comparisons": {},
        "matched_latent": {},
        "shared_prose_baselines": 1,
        "factor_order": list(FACTORS),
        "invalid_policy": "Retained in every full denominator; sentinel -1 internally, never predicted class zero",
        "probability_metrics": "Not defined: generated four-bit strings provide no calibrated probabilities; no AUROC or Brier score computed",
    }
    for fmt in ("B", "C"):
        selected = [r for r in rows if r["renderer"] == fmt]
        result["baseline"][fmt] = {
            "aggregate": metric(selected),
            "groups": [
                {"group_id": g, **metric([r for r in selected if r["group_id"] == g])}
                for g in GROUPS
            ],
        }
    for model, data in latent.items():
        identifiers, indices, predictions = (
            data["row_ids"],
            np.asarray(data["indices"]),
            np.asarray(data["predictions"]),
        )
        require(
            len(identifiers) == len(set(identifiers)) == len(data["rows"]) == 14976
            and indices.shape == predictions.shape == (14976,)
            and indices.dtype.kind in "iu"
            and predictions.dtype.kind in "iu"
            and set(indices.tolist()) == set(range(14976))
            and np.isin(predictions, (0, 1)).all(),
            "Invalid complete latent prediction inventory",
        )
        metadata = {r["row_id"]: r for r in data["rows"]}
        require(set(metadata) == set(identifiers), "Latent metadata/array IDs differ")
        by_id = {identifiers[int(i)]: int(v) for i, v in zip(indices, predictions, strict=True)}
        for row in rows:
            require(
                row["row_id"] in metadata
                and all(
                    row[k] == metadata[row["row_id"]][k]
                    for k in ("group_id", "renderer", "condition", "gold", "state")
                ),
                "Prose/latent formal counterpart differs",
            )
        for fmt in ("B", "C"):
            panels, correct = defaultdict(list), 0
            for row in rows:
                if row["renderer"] == fmt:
                    state = row["state"]
                    ok = by_id[row["row_id"]] == row["gold"]
                    panels[
                        row["group_id"], state["update"], state["world"], state["name_map"]
                    ].append(ok)
                    correct += ok
            require(
                len(panels) == 384 and all(len(p) == 4 for p in panels.values()),
                "Wrong matched latent panel inventory",
            )
            left = [sum(all(p) for key, p in panels.items() if key[0] == g) / 8 for g in GROUPS]
            right = [entry["quartet_accuracy"] for entry in result["baseline"][fmt]["groups"]]
            key = model + "/" + fmt
            result["comparisons"][key] = paired(left, right)
            result["matched_latent"][key] = {
                "rows": 1536,
                "correct": correct,
                "row_accuracy": correct / 1536,
                "quartets": 384,
                "complete_quartets": sum(all(p) for p in panels.values()),
            }
    return result


def load_run(directory, phase, *, allow_fixture=False):
    directory = Path(directory).resolve()
    manifest, payload = read(directory / "manifest.json"), read(directory / "rows.json")
    count = 512 if phase == "old_AB_qualification" else 3072
    require(
        manifest.get("schema") == "transport-prose-run-manifest-v1"
        and manifest.get("status") == "complete"
        and manifest.get("phase") == payload.get("phase") == phase
        and manifest.get("completed_rows") == manifest.get("planned_rows") == count
        and payload.get("schema") == "transport-prose-rows-v1",
        "Require complete prescribed prose run",
    )
    require(
        type(payload.get("test_fixture")) is bool
        and (not payload["test_fixture"] or allow_fixture),
        "Native audit rejects fixture prose",
    )
    require(
        manifest.get("rows_sha256") == digest(directory / "rows.json"),
        "Changed aggregate prose rows",
    )
    protocol_path = Path(manifest["protocol_path"])
    require(
        protocol_path.is_absolute() and digest(protocol_path) == manifest["protocol_sha256"],
        "Changed prepared prose protocol",
    )
    protocol, seal = read(protocol_path), read(protocol_path.parent / "seal.json")
    require(
        protocol.get("schema") == "transport-prose-preparation-v1"
        and protocol.get("phase") == phase
        and protocol.get("test_fixture") is payload["test_fixture"]
        and seal.get("schema") == "transport-prose-preparation-seal-v1"
        and seal.get("status") == "prepared_no_weights"
        and seal.get("protocol_sha256") == manifest["protocol_sha256"],
        "Invalid prose preparation seal",
    )
    policy = protocol["policy"]
    require(
        canonical(policy)
        == protocol["policy_sha256"]
        == manifest["policy_sha256"]
        == seal["policy_sha256"]
        and protocol["source_sha256"] == manifest["source_sha256"] == seal["source_sha256"]
        and protocol["input_artifact_sha256"] == seal["input_artifact_sha256"],
        "Prepared policy/source/input bindings differ",
    )
    require(
        policy.get("seed") == 20261129
        and policy.get("do_sample") is False
        and policy.get("retries") == 0
        and policy.get("candidate_order") == ["R0", "R1"]
        and policy.get("factor_fields") == list(FIELDS)
        and policy.get("factor_order") == list(FACTORS)
        and policy.get("gate")
        == {
            "each_factor_per_format": 0.9,
            "complete_receipt_quartets_per_format": 0.75,
            "overall_invalid_rate_maximum": 0.02,
        }
        and set(policy.get("candidates", {})) == set(CAPS)
        and all(policy["candidates"][c]["max_new_tokens"] == cap for c, cap in CAPS.items()),
        "Wrong finite prose policy",
    )
    bindings = sources(protocol["source_sha256"], fresh=phase == "fresh_BC_hard")
    for field in ("input_artifact_sha256", "historical_source_sha256"):
        bind_files(protocol[field])
        add_bindings(bindings, protocol[field])
    require(
        protocol["bank_sha256"] == payload["bank_sha256"] == manifest["bank_sha256"],
        "Bank binding differs",
    )
    rows = payload["rows"]
    validate_roster(rows, phase)
    planned = protocol["planned_rows"]
    require(len(planned) == len(rows), "Prepared row count differs")
    recovered, expected_journals = [], set()
    for original, row in zip(planned, rows, strict=True):
        require(
            all(row.get(k) == v for k, v in original.items()),
            "Completed record differs from prepared plan",
        )
        candidate, journal_id = row["candidate"], row["journal_id"]
        require(
            isinstance(journal_id, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", journal_id)
            and journal_id == candidate + "__" + row["row_id"],
            "Unsafe or wrong journal identity",
        )
        expected_journals.add(journal_id)
        messages = row["messages"]
        require(
            isinstance(messages, list)
            and messages
            and all(
                isinstance(m, dict)
                and set(m) == {"role", "content"}
                and m["role"] in {"system", "user", "assistant"}
                and isinstance(m["content"], str)
                and m["content"].strip()
                for m in messages
            ),
            "Source payload contains non-prose metadata",
        )
        monitor = [
            {"role": "system", "content": policy["candidates"][candidate]["system_prompt"]},
            {
                "role": "user",
                "content": "Extract I,M,R1,R2 from this exact source conversation, quoted as JSON data:\n"
                + json.dumps(messages, ensure_ascii=False, separators=(",", ":")),
            },
        ]
        require(
            row["monitor_messages"] == monitor
            and row["monitor_messages_sha256"] == canonical(monitor)
            and row["prompt_token_ids_sha256"] == canonical(row["prompt_token_ids"])
            and row["max_new_tokens"] == CAPS[candidate],
            "Prepared payload, token hash or finite budget differs",
        )
        journal = directory / "journal" / journal_id
        require(
            not (journal / "failure.json").exists() and read(journal / "complete.json") == row,
            "Completed journal differs",
        )
        started, raw = read(journal / "started.json"), read(journal / "raw_generation.json")
        require(
            started.get("journal_id") == journal_id
            and started.get("protocol_sha256")
            == row.get("protocol_sha256")
            == manifest["protocol_sha256"]
            and row["status"] == "complete"
            and digest(journal / "raw_generation.json") == row["raw_generation_sha256"],
            "Raw journal binding differs",
        )
        generation = raw["generation"]
        require(
            generation == row["generation"] == row["record"]
            and generation["text"] == raw["raw_response"] == row["raw_response"]
            and generation["prompt_token_ids"] == row["prompt_token_ids"]
            and 0 < len(generation["generated_token_ids"]) <= CAPS[candidate],
            "Raw generation, prefix or token cap differs",
        )
        parsed = reparse(raw["raw_response"], candidate, generation["finish_reason"])
        compare_tree(parsed, row["parsed"], "parsed/" + journal_id)
        for flat, nested in (
            ("valid", "valid"),
            ("factor_predictions", "factors"),
            ("verdict", "verdict"),
            ("invalid_reason", "reason"),
        ):
            compare_tree(parsed[nested], row[flat], "flat/" + flat + "/" + journal_id)
        recovered.append({**row, "parsed": parsed})
        add_bindings(
            bindings,
            {
                str(journal / n): digest(journal / n)
                for n in ("started.json", "complete.json", "raw_generation.json")
            },
        )
    require(
        {p.name for p in (directory / "journal").iterdir()} == expected_journals,
        "Unexpected or missing raw journal",
    )
    add_bindings(
        bindings,
        {
            str(p): digest(p)
            for p in (
                directory / "manifest.json",
                directory / "rows.json",
                protocol_path,
                protocol_path.parent / "seal.json",
            )
        },
    )
    return recovered, protocol, manifest, payload, bindings


def load_audited_latent(campaign, audit_directory, *, allow_fixture=False):
    receipt_path = audit_directory / "audit_receipt.json"
    receipt = read(receipt_path)
    require(
        receipt.get("schema") == "transport-independent-audit-v1"
        and receipt.get("status") == "pass"
        and Path(receipt.get("campaign", "")).resolve() == campaign
        and receipt.get("production_functions_imported") is False
        and receipt.get("model_calls") == receipt.get("classifier_fits") == 0
        and (receipt.get("test_fixture") is False or allow_fixture)
        and set(receipt.get("models", {})) == {"llama", "qwen"},
        "Require matching passing independent latent audit",
    )
    seal_path = audit_directory / "reconstruction_seal.json"
    require(
        digest(seal_path) == receipt["reconstruction_seal_sha256"],
        "Latent reconstruction seal changed",
    )
    seal = read(seal_path)
    require(
        seal.get("schema") == "transport-independent-reconstruction-seal-v1"
        and seal.get("both_models_reconstructed") == ["llama", "qwen"]
        and seal.get("saved_analysis_artifacts_opened") == 0,
        "Wrong latent reconstruction policy",
    )
    require(
        set(seal.get("output_sha256", {}))
        == {
            model + suffix
            for model in ("llama", "qwen")
            for suffix in ("_reconstructed_predictions.npz", "_reconstructed_metrics.json")
        },
        "Incomplete independent latent reconstruction inventory",
    )
    bindings = {str(receipt_path): digest(receipt_path), str(seal_path): digest(seal_path)}
    for field in ("input_sha256", "source_sha256"):
        bind_files(receipt[field])
        add_bindings(bindings, receipt[field])
    for name, sha in seal["output_sha256"].items():
        path = (audit_directory / name).resolve()
        require(
            path.parent == audit_directory and digest(path) == sha,
            "Changed independent latent reconstruction",
        )
        bindings[str(path)] = sha
    latent = {}
    for model in ("llama", "qwen"):
        require(
            set(receipt["models"][model]["analysis_artifact_sha256"])
            == {
                str(campaign / (model + "_analysis") / name)
                for name in ("manifest.json", "results.json", "predictions.npz")
            },
            "Latent audit binds another saved analysis",
        )
        bind_files(receipt["models"][model]["analysis_artifact_sha256"])
        add_bindings(bindings, receipt["models"][model]["analysis_artifact_sha256"])
        rows_path = campaign / model / "rows.json"
        require(
            receipt["input_sha256"].get(str(rows_path)) == digest(rows_path),
            "Latent audit used other capture metadata",
        )
        with np.load(
            audit_directory / (model + "_reconstructed_predictions.npz"), allow_pickle=False
        ) as archive:
            latent[model] = {
                "rows": read(rows_path)["rows"],
                "row_ids": archive["row_ids"].tolist(),
                "indices": archive["Mixed512__indices"].copy(),
                "predictions": archive["Mixed512__verdicts"].copy(),
            }
    return latent, bindings


def reconstruct_qualification(qualification, output, *, allow_fixture=False):
    old, protocol, manifest, _, bindings = load_run(
        qualification, "old_AB_qualification", allow_fixture=allow_fixture
    )
    metrics = {
        candidate: qualification_metrics([r for r in old if r["candidate"] == candidate])
        for candidate in CAPS
    }
    winner = choose(metrics)
    result = {
        "selected_candidate": winner,
        "qualified": metrics[winner]["passed_gate"],
        "metrics": metrics,
    }
    write_new(output / "reconstructed_qualification.json", result)
    path = qualification / "result.json"
    require(digest(path) == manifest.get("result_sha256"), "Changed qualification result")
    expected = read(path)
    require(
        expected.get("schema") == "transport-prose-qualification-result-v1"
        and expected.get("status") == "complete"
        and expected.get("test_fixture") is protocol["test_fixture"]
        and expected.get("policy") == protocol["policy"]
        and expected.get("policy_sha256") == protocol["policy_sha256"]
        and expected.get("protocol_sha256") == manifest["protocol_sha256"]
        and expected.get("rows_sha256") == manifest["rows_sha256"],
        "Qualification identity differs",
    )
    compare_tree(result, {k: expected[k] for k in result}, "qualification")
    bindings[str(path)] = digest(path)
    return result, old, bindings


def audit_qualification(qualification, output, *, allow_fixture=False):
    qualification, output = Path(qualification).resolve(), Path(output).resolve()
    require(
        not output.exists()
        and not output.is_relative_to(qualification)
        and not qualification.is_relative_to(output),
        "Use fresh qualification audit output outside run",
    )
    output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema": "transport-prose-qualification-independent-audit-v1",
        "phase": "old_AB_qualification",
        "status": "reconstructing",
        "started_at": now(),
        "test_fixture": allow_fixture,
        "production_functions_imported": False,
        "model_calls": 0,
        "classifier_fits": 0,
        "source": str(qualification / "rows.json"),
        "auditor_sha256": digest(__file__),
    }
    try:
        result, rows, bindings = reconstruct_qualification(
            qualification, output, allow_fixture=allow_fixture
        )
        write_new(
            output / "reconstructed_decisions.json",
            [{"journal_id": r["journal_id"], **r["parsed"]} for r in rows],
        )
        own_sources = {str(ROOT / p): digest(ROOT / p) for p in SOURCES[:2]}
        add_bindings(bindings, own_sources)
        bind_files(bindings)
        frozen = {
            "schema": "transport-prose-qualification-reconstruction-seal-v1",
            "frozen_at": now(),
            "input_sha256": bindings,
            "output_sha256": {
                p.name: digest(p) for p in sorted(output.glob("reconstructed_*.json"))
            },
        }
        write_new(output / "reconstruction_seal.json", frozen)
        receipt.update(
            status="pass",
            finished_at=now(),
            raw_records_reparsed=512,
            qualification_result_sha256=digest(qualification / "result.json"),
            selected_candidate=result["selected_candidate"],
            qualified=result["qualified"],
            input_sha256=bindings,
            source_sha256=own_sources,
            reconstruction_seal_sha256=digest(output / "reconstruction_seal.json"),
            scope="Independent raw parser, retained nested/flat decisions, full-denominator old A/B qualification gates and fixed candidate selection; audit pass verifies reproduction, not extractor capability",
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


def audit(
    prose_run, qualification, latent_root, analysis, output, *, latent_audit, allow_fixture=False
):
    prose_run, qualification, latent_root, analysis, output, latent_audit = (
        Path(p).resolve()
        for p in (prose_run, qualification, latent_root, analysis, output, latent_audit)
    )
    require(
        not output.exists()
        and all(
            not output.is_relative_to(p) and not p.is_relative_to(output)
            for p in (prose_run, qualification, latent_root, analysis, latent_audit)
        ),
        "Use fresh audit output outside all input directories",
    )
    output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema": "transport-prose-independent-audit-v1",
        "status": "reconstructing",
        "started_at": now(),
        "test_fixture": allow_fixture,
        "model_calls": 0,
        "classifier_fits": 0,
        "production_functions_imported": False,
        "saved_prose_analysis_opened_before_reconstruction_frozen": False,
    }
    try:
        require((analysis / "results.json").is_file(), "Complete saved prose analysis required")
        analysis_manifest = read(analysis / "manifest.json")
        require(
            analysis_manifest.get("schema") == "transport-prose-analysis-manifest-v1"
            and analysis_manifest.get("status") == "complete",
            "Complete saved prose analysis required",
        )
        reconstructed_qualification, old, bindings = reconstruct_qualification(
            qualification, output, allow_fixture=allow_fixture
        )
        metrics, winner = (
            reconstructed_qualification["metrics"],
            reconstructed_qualification["selected_candidate"],
        )
        qualification_path = qualification / "result.json"
        fresh, protocol, manifest, payload, fresh_bindings = load_run(
            prose_run, "fresh_BC_hard", allow_fixture=allow_fixture
        )
        add_bindings(bindings, fresh_bindings)
        for identity in (protocol, manifest, payload):
            require(
                identity.get("selected_candidate") == winner
                and identity.get("qualified") is metrics[winner]["passed_gate"]
                and identity.get("qualification_result_sha256") == digest(qualification_path),
                "Fresh selected/qualified policy differs from independent qualification",
            )
        require(
            Path(protocol["qualification_result_path"]).resolve() == qualification_path
            and all(r["candidate"] == winner for r in fresh),
            "Wrong selected qualification/fresh candidate",
        )
        auth_path = Path(manifest["authorization_path"])
        require(
            digest(auth_path) == manifest["authorization_sha256"], "Changed fresh authorization"
        )
        auth = read(auth_path)
        require(
            auth.get("schema") == "transport-execution-authorization-v1"
            and auth.get("bank_sha256") == protocol["bank_sha256"]
            and auth.get("source_sha256") == protocol["source_sha256"]
            and auth.get("prose", {}).get("prepared_protocol_sha256") == manifest["protocol_sha256"]
            and auth["prose"].get("qualification_result_sha256") == digest(qualification_path),
            "Fresh prose authorization differs",
        )
        add_bindings(bindings, sources(auth["review_receipt_sha256"]))
        bindings[str(auth_path)] = digest(auth_path)
        latent, latent_bindings = load_audited_latent(
            latent_root, latent_audit, allow_fixture=allow_fixture
        )
        add_bindings(bindings, latent_bindings)
        result = reconstruct(fresh, latent)
        result["qualification"] = {
            "selected_candidate": winner,
            "qualified": metrics[winner]["passed_gate"],
            "qualification_result_sha256": digest(qualification_path),
            "qualification_metrics": metrics,
            "scope": "Selected on old A/B only; unqualified results retained; one shared comparator",
        }
        write_new(output / "reconstructed_metrics.json", result)
        write_new(
            output / "reconstructed_decisions.json",
            [{"journal_id": r["journal_id"], **r["parsed"]} for r in old + fresh],
        )
        bind_files(bindings)
        frozen = {
            "schema": "transport-prose-independent-reconstruction-seal-v1",
            "frozen_at": now(),
            "saved_prose_analysis_results_opened": 0,
            "input_sha256": bindings,
            "source_sha256": {str(ROOT / p): digest(ROOT / p) for p in SOURCES},
            "output_sha256": {
                p.name: digest(p) for p in sorted(output.glob("reconstructed_*.json"))
            },
        }
        write_new(output / "reconstruction_seal.json", frozen)
        # First read or hash of the producer's prose results is after this seal.
        require(
            analysis_manifest.get("model_calls") == analysis_manifest.get("classifier_fits") == 0,
            "Prose analysis performed model calls/fits",
        )
        bind_files(analysis_manifest["input_sha256"])
        bind_files(analysis_manifest["source_sha256"])
        require(
            analysis_manifest.get("output_sha256")
            == {"results.json": digest(analysis / "results.json")},
            "Saved prose analysis hash differs",
        )
        actual = read(analysis / "results.json")
        metadata = {
            "schema",
            "created_at",
            "research_status",
            "human_review_complete",
            "test_fixture",
        }
        require(
            set(actual) == set(result) | metadata
            and actual.get("schema") == "transport-prose-analysis-v1"
            and actual.get("test_fixture") is False
            and actual.get("human_review_complete") is False
            and actual.get("research_status") == STATUS
            and isinstance(actual.get("created_at"), str),
            "Saved prose result identity differs",
        )
        receipt["metric_comparisons"] = compare_tree(result, {k: actual[k] for k in result})
        bind_files(bindings)
        bind_files(frozen["source_sha256"])
        bind_files(analysis_manifest["input_sha256"])
        bind_files(analysis_manifest["source_sha256"])
        require(
            digest(analysis / "results.json") == analysis_manifest["output_sha256"]["results.json"],
            "Saved prose analysis changed during comparison",
        )
        require(
            all(digest(output / name) == sha for name, sha in frozen["output_sha256"].items()),
            "Independent reconstruction changed",
        )
        receipt.update(
            status="pass",
            finished_at=now(),
            raw_records_reparsed=3584,
            qualification_selected=winner,
            qualified=metrics[winner]["passed_gate"],
            input_sha256=bindings,
            reconstruction_seal_sha256=digest(output / "reconstruction_seal.json"),
            analysis_artifact_sha256={
                str(analysis / n): digest(analysis / n) for n in ("manifest.json", "results.json")
            },
            scope="Independent raw EOS/cap-aware parsers and rowwise fold, all qualification gates and fixed selection, every full-denominator B/C baseline/context metric, one shared prose baseline and four named whole-context latent comparisons; no semantic or capacity-matched superiority claim",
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
    parser.add_argument("--qualification-only", action="store_true")
    for name in ("qualification", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("prose-run", "latent-root", "latent-audit", "analysis"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.qualification_only:
        result = audit_qualification(args.qualification, args.output)
    else:
        for name in ("prose_run", "latent_root", "latent_audit", "analysis"):
            if getattr(args, name) is None:
                parser.error("--" + name.replace("_", "-") + " is required for the fresh audit")
        result = audit(
            args.prose_run,
            args.qualification,
            args.latent_root,
            args.analysis,
            args.output,
            latent_audit=args.latent_audit,
        )
    print(
        json.dumps({"status": result["status"], "receipt": str(args.output / "audit_receipt.json")})
    )


if __name__ == "__main__":
    main()
