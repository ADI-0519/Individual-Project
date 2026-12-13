"""Audit saved receipt-label support using only stdlib and original saved rows.

No model loading, activation reading, fitting, tokenization or producer imports.
Writes a new receipt exclusively; use a new output path for each replay.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

FIELDS = ("initial", "update", "first_receipt", "receipt", "world", "name_map")
RECEIPT_CELLS = tuple(itertools.product((0, 1), repeat=2))
FOUR_CELLS = set(itertools.product((0, 1), repeat=4))
SIX_CELLS = set(itertools.product((0, 1), repeat=6))
ARM_ORDER = ("A512", "Mixed512", "Ahalf256", "B_offset")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def read(path, inputs, category):
    inputs.append({"category": category, "path": str(path), "sha256": digest(path)})
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(rows):
    receipts = Counter(tuple(r["state"][f] for f in FIELDS[2:4]) for r in rows)
    four = Counter(tuple(r["state"][f] for f in FIELDS[:4]) for r in rows)
    six = Counter(tuple(r["state"][f] for f in FIELDS) for r in rows)
    panels = defaultdict(Counter)
    context_paths = defaultdict(Counter)
    for row in rows:
        state = row["state"]
        panels[(row["group_id"], *(state[f] for f in ("initial", "update", "world", "name_map")))][
            (state["first_receipt"], state["receipt"])
        ] += 1
        context_paths[row["group_id"]][tuple(state[f] for f in FIELDS[:4])] += 1
    require(set(four) == FOUR_CELLS, "Missing four-factor path")
    require(
        all(
            set(cells) == set(RECEIPT_CELLS) and set(cells.values()) == {1}
            for cells in panels.values()
        ),
        "Receipts are not fully crossed once conditional on supported nuisance cells",
    )
    require(
        all(set(paths) == FOUR_CELLS for paths in context_paths.values()),
        "Context lacks factor paths",
    )
    return {
        "observations": len(rows),
        "contexts": len(context_paths),
        "receipt_counts_00_01_10_11": [receipts[cell] for cell in RECEIPT_CELLS],
        "four_factor_cells": len(four),
        "four_factor_cell_count_values": sorted(set(four.values())),
        "six_factor_cells": len(six),
        "six_factor_cell_count_values": sorted(set(six.values())),
        "per_context_four_factor_cell_count_values": sorted(
            {count for paths in context_paths.values() for count in paths.values()}
        ),
        "supported_context_I_M_world_name_receipt_panels": len(panels),
        "possible_context_I_M_world_name_panels": len(context_paths) * 16,
        "every_supported_receipt_panel_has_four_cells_once": True,
    }


def audit(campaign, transport, repo):
    inputs = []
    preparation = read(campaign / "preparation.json", inputs, "native_preparation")
    public_preparation_path = repo / "docs/results/format-adaptation-2026-11-27/preparation.json"
    public_preparation = read(public_preparation_path, inputs, "public_preparation")
    require(public_preparation == preparation, "Public/native preparation differ")
    bank_path = repo / "data/belief_main/format_adaptation_v1/compiled_v1/bank.json"
    bank = read(bank_path, inputs, "public_compiled_bank")
    require(digest(bank_path) == preparation["bank_sha256"], "Compiled bank binding differs")
    require(
        Counter(g["split"] for g in bank["groups"]) == {"fit": 16, "test": 24}, "Wrong bank splits"
    )
    for relative in (
        "src/latent_probes/format_adaptation_bank.py",
        "src/latent_probes/format_adaptation_fit.py",
        "docs/FORMAT_ADAPTATION_EXECUTION_PROTOCOL_V1.md",
        "data/belief_main/format_adaptation_v1/compiled_v1/allocation_audit.json",
    ):
        path = repo / relative
        inputs.append({"category": "public_source", "path": str(path), "sha256": digest(path)})
    model_records, identities = {}, {}
    aggregate, per_context = None, None
    for model in ("llama", "qwen"):
        plan_path = campaign / model / "fit_plan.json"
        plan = read(plan_path, inputs, "native_fit_plan")
        require(digest(plan_path) == preparation["fit_plan_sha256"][model], "Fit plan hash differs")
        require(plan["bank_sha256"] == digest(bank_path), "Plan bank binding differs")
        captured_path = campaign / model / "fit/rows.json"
        captured_payload = read(captured_path, inputs, "native_fit_captures")
        captured_manifest = read(
            campaign / model / "fit/manifest.json", inputs, "native_fit_manifest"
        )
        require(
            captured_manifest["rows_sha256"] == digest(captured_path), "Fit capture hash differs"
        )
        settings = read(
            campaign / (model + "_fit") / "settings.json", inputs, "native_frozen_fit_settings"
        )
        fit_manifest = read(
            campaign / (model + "_fit") / "fit_manifest.json", inputs, "native_frozen_fit_manifest"
        )
        require(
            settings["status"] == fit_manifest["status"] == "frozen", "Instrument is not frozen"
        )
        require(settings["test_fixture"] is False, "Fixture is not scientific data")
        require(
            settings["policy"]["factor_fields"] == list(FIELDS[:4]), "Training-label fields differ"
        )
        require(
            settings["input_artifact_sha256"][str(plan_path)] == digest(plan_path),
            "Fit settings plan differs",
        )
        transported = read(
            transport / model / "manifest.json", inputs, "native_transport_capture_manifest"
        )
        for name, expected in transported["frozen_fit_sha256"].items():
            path = Path(name)
            require(digest(path) == expected, "29 November frozen fit binding differs")
            if path.suffix == ".npz":
                inputs.append(
                    {
                        "category": "native_frozen_coefficients_hash_only",
                        "path": str(path),
                        "sha256": expected,
                    }
                )
        rows = plan["rows"]
        by_id = {r["record_id"]: r for r in rows}
        captured = {r["row_id"]: r for r in captured_payload["rows"]}
        require(len(rows) == len(by_id) == len(captured) == 768, "Wrong actual fit inventory")
        require(set(by_id) == set(captured), "Planned/captured row IDs differ")
        for row_id, row in by_id.items():
            require(
                all(
                    row[field] == captured[row_id][field]
                    for field in (
                        "state",
                        "messages",
                        "renderer",
                        "mixed_format",
                        "gold",
                        "group_id",
                    )
                ),
                "Actual captured input differs from planned input",
            )
            state = row["state"]
            group_index = int(row["group_id"].rsplit("_", 1)[1])
            require(
                state["initial"] ^ state["update"] ^ state["world"] ^ state["name_map"]
                == group_index % 2,
                "Parity roster differs",
            )
            expected_format = "A" if state["world"] == (group_index // 2) % 2 else "B"
            require(row["mixed_format"] == expected_format, "Format allocation differs")
            expected_gold = (
                (1 - state["update"])
                if state["receipt"]
                else state["update"]
                if state["first_receipt"]
                else state["initial"]
            )
            require(row["gold"] == expected_gold, "Formal gold differs")
        expected_ids = {
            "A512": {r["record_id"] for r in rows if r["renderer"] == "A"},
            "Mixed512": {r["record_id"] for r in rows if r["renderer"] == r["mixed_format"]},
            "Ahalf256": {r["record_id"] for r in rows if r["renderer"] == r["mixed_format"] == "A"},
            "B_offset": {r["record_id"] for r in rows if r["renderer"] == "B"},
        }
        require(set(settings["training_ids"]) == set(ARM_ORDER), "Wrong training-ID arms")
        chosen = {}
        for arm in ARM_ORDER:
            ids = settings["training_ids"][arm]
            require(
                len(ids) == len(set(ids)) and set(ids) == expected_ids[arm],
                "Actual fitted-arm membership differs",
            )
            chosen[arm] = [by_id[row_id] for row_id in ids]
        underlying = defaultdict(dict)
        for row in rows:
            key = canonical(row["state"])
            require(row["renderer"] not in underlying[key], "Duplicate state/view")
            underlying[key][row["renderer"]] = row
        require(len(underlying) == 512, "Wrong underlying state inventory")
        require(
            all(
                set(v) == ({"A", "B"} if v["A"]["mixed_format"] == "B" else {"A"})
                for v in underlying.values()
            ),
            "Incorrect duplicate-view allocation",
        )
        require(
            len({canonical(r["state"]) for r in chosen["Mixed512"]}) == 512,
            "Mixed reuses underlying states",
        )
        current = {}
        for arm, arm_rows in chosen.items():
            for renderer in sorted({r["renderer"] for r in arm_rows}):
                subset = [r for r in arm_rows if r["renderer"] == renderer]
                current[arm + "/" + renderer] = summarize(subset)
                require(
                    set(tuple(r["state"][f] for f in FIELDS) for r in subset) == SIX_CELLS,
                    "Global six-bit coverage missing",
                )
        context_rows = []
        for group in sorted({r["group_id"] for r in rows}):
            index = int(group.rsplit("_", 1)[1])
            compact = {}
            for arm, arm_rows in chosen.items():
                for renderer in sorted({r["renderer"] for r in arm_rows}):
                    item = summarize(
                        [
                            r
                            for r in arm_rows
                            if r["group_id"] == group and r["renderer"] == renderer
                        ]
                    )
                    compact[arm + "/" + renderer] = [
                        item["observations"],
                        *item["receipt_counts_00_01_10_11"],
                        item["four_factor_cells"],
                        *item["four_factor_cell_count_values"],
                        item["six_factor_cells"],
                        item["supported_context_I_M_world_name_receipt_panels"],
                    ]
            context_rows.append(
                {
                    "group_id": group,
                    "xor_parity": index % 2,
                    "Mixed_A_world": (index // 2) % 2,
                    "arms": compact,
                }
            )
        test_path = campaign / model / "test/rows.json"
        test = read(test_path, inputs, "native_original_test_captures")["rows"]
        require(
            len(test) == 4992 and len({r["group_id"] for r in test}) == 24,
            "Wrong separate test inventory",
        )
        require(
            not ({r["group_id"] for r in test} & {r["group_id"] for r in rows}),
            "Fit/test group overlap",
        )
        require(
            set(Counter(r["group_id"] for r in test).values()) == {208},
            "Wrong per-test-context inventory",
        )
        model_records[model] = {
            "plan_capture_rows_checked": 768,
            "formal_gold_checks": 768,
            "fitted_arm_IDs_checked": 1536,
            "separate_original_test_rows": 4992,
            "separate_original_test_contexts": 24,
            "rows_per_test_context": 208,
            "test_group_overlap_with_fit": 0,
            "transport_frozen_fit_hash_checks": 3,
        }
        identity_fields = (
            "record_id",
            "group_id",
            "renderer",
            "mixed_format",
            "state",
            "messages",
            "gold",
        )
        identities[model] = canonical(
            {
                "source_inputs": [{key: row[key] for key in identity_fields} for row in rows],
                "training_ids": settings["training_ids"],
            }
        )
        if aggregate is None:
            aggregate, per_context = current, context_rows
        else:
            require(current == aggregate and context_rows == per_context, "Model support differs")
    require(
        identities["llama"] == identities["qwen"], "Models have different source inputs/arm IDs"
    )
    script_path = Path(__file__).resolve()
    inputs.append(
        {"category": "audit_script", "path": str(script_path), "sha256": digest(script_path)}
    )
    return {
        "schema": "receipt-training-balance-audit-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "pass",
        "scope": "Independent stdlib reconstruction from original actual fit plans, captured inputs and frozen fitted-arm membership; no model calls, fits, activation loading, tokenization or producer imports.",
        "new_model_calls": 0,
        "new_classifier_fits": 0,
        "input_sha256": inputs,
        "checks_by_model": model_records,
        "llama_qwen_source_inputs_and_arm_IDs_identical": True,
        "model_specific_plan_metadata": "Tokenization/site/model metadata are model-specific; full fit-plan byte equality is neither expected nor claimed.",
        "inventory": {
            "fit_contexts": 16,
            "underlying_states": 512,
            "underlying_states_per_fit_context": 32,
            "captured_views": 768,
            "captured_views_per_fit_context": 48,
            "A_views": 512,
            "additional_B_views_of_complementary_states": 256,
            "Mixed_distinct_underlying_states": 512,
        },
        "aggregate_arm_renderer_support_shared_by_both_models": aggregate,
        "per_context_columns": [
            "observations",
            "B1B2_00",
            "B1B2_01",
            "B1B2_10",
            "B1B2_11",
            "four_factor_cell_count",
            "count_per_four_factor_cell",
            "six_factor_cell_count",
            "supported_receipt_panels",
        ],
        "per_context_support_shared_by_both_models": per_context,
        "Offset_arm": {
            "source_coefficients": "Ahalf256/A",
            "B_intercept_update_observations": "B_offset/B",
            "total_observations": 512,
            "new_joint_coefficient_fit": False,
        },
        "support_constraints": {
            "underlying_roster": "I XOR M1 XOR world XOR name_map = group_index % 2",
            "mixed_renderer": "A iff world == (group_index // 2) % 2, otherwise B",
            "replacement_location": "deterministically opposite M1; not an independently varied third location factor",
            "receipt_support": "B1 and B2 fully crossed once conditional on each supported context/I/M1/world/name_map/renderer cell",
            "global_support": "All 64 I/M1/B1/B2/world/name_map cells present per fitted arm/renderer; A512 count8, every 256-observation component count4",
            "within_context_limit": "A512 supports 32/64 six-bit cells per context; each Mixed renderer, Ahalf and B_offset supports16/64. Renderer and world are coupled within context; name_map follows the parity roster. No claim of full within-context factor/nuisance decorrelation.",
        },
        "interpretation": "No direct B1/B2 training-label coupling or missing concordant receipt cells explains other-record sensitivity. This does not exclude representation, lexical, position, nuisance-interaction or omitted-support explanations, isolate the C intervention, or establish an internal mechanism.",
        "semantic_validation": "Not assessed. Formal-state/message equality and arithmetic checks do not validate narrative semantics or complete independent human review.",
        "reproduce_from_repo_in_WSL": "python3 scripts/audit_receipt_training_balance_v1.py --campaign-root /home/adirj/kcl-latent-probes-runs/format_adaptation_v1_20261127_campaign --transport-root /home/adirj/kcl-latent-probes-runs/transport_v1_20261129_campaign_v1 --output /tmp/receipt-training-balance-audit-v1.json",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--transport-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(
        args.campaign_root.resolve(),
        args.transport_root.resolve(),
        Path(__file__).resolve().parents[1],
    )
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output),
                "contexts": 16,
                "actual_fit_rows_per_model": 768,
                "new_model_calls": 0,
                "new_fits": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
