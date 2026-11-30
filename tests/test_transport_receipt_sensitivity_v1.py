"""Hand-derived receipt contrasts and a full stdlib-only factorial fixture."""

from __future__ import annotations

import copy
import gzip
import json
import math
import struct
import zipfile
from itertools import product

import pytest

from scripts import diagnose_transport_receipt_sensitivity_v1 as diagnostic


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, allow_nan=False).encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if str(path).endswith(".gz") else raw)


def npy(dtype, shape, values):
    header = repr({"descr": dtype, "fortran_order": False, "shape": shape}).encode("latin1")
    header += b" " * ((64 - (10 + len(header) + 1) % 64) % 64) + b"\n"
    if dtype in ("<f8", ">f8", "<i8", ">i8"):
        data = struct.pack(dtype[0] + ("d" if dtype[1:] == "f8" else "q") * len(values), *values)
    else:
        width = int(dtype[2:])
        data = b"".join(
            value.ljust(width, "\x00").encode("utf-32-le" if dtype[0] == "<" else "utf-32-be")
            for value in values
        )
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + data


def rows_fixture():
    rows = []
    for group, fmt in product(diagnostic.GROUPS, diagnostic.FORMATS):
        for i, m, first, second, world, names in product((0, 1), repeat=6):
            condition = "correction_easy" if i == m else "correction_hard"
            state = {
                "group_id": group,
                "mechanism": "correction",
                "initial": i,
                "update": m,
                "first_receipt": first,
                "receipt": second,
                "world": world,
                "name_map": names,
            }
            rows.append(
                {
                    "row_id": f"{group}__{condition}_{fmt}__i{i}_u{m}_b{second}_b1{first}_w{world}_map{names}",
                    "group_id": group,
                    "renderer": fmt,
                    "partition": "test",
                    "split": "test",
                    "condition": condition,
                    "state": state,
                    "gold": 1 - m if second else m if first else i,
                }
            )
        for i, m, second, world, names in product((0, 1), repeat=5):
            state = {
                "group_id": group,
                "mechanism": "message",
                "initial": i,
                "update": m,
                "first_receipt": None,
                "receipt": second,
                "world": world,
                "name_map": names,
            }
            rows.append(
                {
                    "row_id": f"{group}__one_step_{fmt}__i{i}_u{m}_b{second}_w{world}_map{names}",
                    "group_id": group,
                    "renderer": fmt,
                    "partition": "test",
                    "split": "test",
                    "condition": "one_step",
                    "state": state,
                    "gold": m if second else i,
                }
            )
        for value, world, names in product((0, 1), repeat=3):
            rows.append(
                {
                    "row_id": f"{group}__asserted_{fmt}__e{value}_w{world}_map{names}",
                    "group_id": group,
                    "renderer": fmt,
                    "partition": "test",
                    "split": "test",
                    "condition": "asserted",
                    "gold": value,
                    "state": {
                        "group_id": group,
                        "mechanism": "asserted",
                        "asserted": value,
                        "world": world,
                        "name_map": names,
                    },
                }
            )
    return rows


def score_fixture(rows, model_scale=1):
    scores = {}
    for arm in diagnostic.ARMS:
        scale = {"A512": 1, "Mixed512": 2, "Ahalf256": 0.5, "Offset_AB_only": 0.5}[
            arm
        ] * model_scale
        mapped = {}
        for index, row in enumerate(rows):
            fmt, state = row["renderer"], row["state"]
            if arm == "Offset_AB_only" and fmt == "C":
                continue
            i, m = state.get("initial", 0), state.get("update", 0)
            first, second = state.get("first_receipt") or 0, state.get("receipt", 0)
            base = (
                int(row["group_id"].rsplit("_", 1)[1]) * 0.01
                + 0.3 * i
                + 0.2 * m
                + 0.1 * state["world"]
                + 0.05 * state["name_map"]
            )
            if fmt == "A":
                b1, b2 = base + 2 * first, base + 4 * second
            elif fmt == "B":
                b1 = base + first + 1.5 * second + 0.25 * first * second
                b2 = base + 0.5 * first + 2 * second - 0.5 * first * second
            else:
                b1 = base + (0.2 if i == m else -0.2) * first + 3 * second
                b2 = base + 5 * first
            offset = 0.25 if arm == "Offset_AB_only" and fmt == "B" else 0
            mapped[index] = tuple(
                scale * value + offset for value in (2 * i - 1, 2 * m - 1, b1, b2)
            )
        scores[arm] = mapped
    return scores


def write_scores(path, rows, scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    width = max(len(r["row_id"]) for r in rows)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "row_ids.npy", npy("<U" + str(width), (len(rows),), [r["row_id"] for r in rows])
        )
        for arm, mapped in scores.items():
            indices = list(mapped)
            margins = [v for index in indices for v in mapped[index]]
            bits = [int(value > 0) for value in margins]
            verdicts = []
            for row in range(len(indices)):
                i, m, first, second = bits[row * 4 : row * 4 + 4]
                verdicts.append(1 - m if second else m if first else i)
            for name, dtype, shape, values in (
                ("indices", "<i8", (len(indices),), indices),
                ("factor_margins", "<f8", (len(indices), 4), margins),
                ("factor_predictions", "<i8", (len(indices), 4), bits),
                ("verdicts", "<i8", (len(indices),), verdicts),
            ):
                archive.writestr(arm + "__" + name + ".npy", npy(dtype, shape, values))


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    base = tmp_path_factory.mktemp("receipt_sensitivity_full_factorial")
    bundle = base / "bundle"
    rows = rows_fixture()
    groups = [
        {
            "group_id": group,
            "sender": "Sender " + str(i),
            "reader": "Reader " + str(i),
            "locations": ["location alpha " + str(i), "location beta " + str(i)],
        }
        for i, group in enumerate(diagnostic.GROUPS)
    ]
    bank = base / "compiled_bank.json"
    put(
        bank,
        {
            "schema": "belief-renderer-transport-bank-v1",
            "human_review_complete": False,
            "model_observations": 0,
            "groups": groups,
        },
    )
    members = {}
    for model, multiplier in (("llama", 1), ("qwen", 1.25)):
        path = bundle / "data" / model / "rows.json.gz"
        put(path, rows)
        scores = bundle / "data" / model / "predictions.npz"
        write_scores(scores, rows, score_fixture(rows, multiplier))
        for item in (path, scores):
            members[item.relative_to(bundle).as_posix()] = {
                "bytes": item.stat().st_size,
                "sha256": diagnostic.digest(item),
            }
    references = bundle / "evidence/native-references.json.gz"
    put(
        references,
        {
            "state": {"status": "complete_audited"},
            "prose_audit_receipt": {"status": "pass"},
            "latent_audit_receipt": {
                "status": "pass",
                "input_sha256": {
                    "/native/data/belief_main/transport_v1/compiled_v1/bank.json": diagnostic.digest(
                        bank
                    )
                },
            },
        },
    )
    members["evidence/native-references.json.gz"] = {
        "bytes": references.stat().st_size,
        "sha256": diagnostic.digest(references),
    }
    put(
        bundle / "manifest.json",
        {
            "schema": "transport-saved-score-replay-bundle-v1",
            "test_fixture": True,
            "new_model_calls": 0,
            "classifier_fits": 0,
            "members": members,
        },
    )
    return {
        "base": base,
        "bundle": bundle,
        "bank": bank,
        "rows": rows,
        "groups": {g["group_id"]: g for g in groups},
    }


def test_all_four_cell_conditional_edges_rank_and_swap_are_hand_counted():
    cells = {(0, 0): 1.0, (0, 1): 4.0, (1, 0): 3.0, (1, 1): 7.0}
    first = diagnostic.receipt_effects(cells, "B1")
    assert first["own_edges"] == (2, 3) and first["other_edges"] == (3, 4)
    assert first["own_mean"] == 2.5 and first["other_mean"] == 3.5
    assert first["interaction"] == 1 and first["discordant_own_minus_other"] == -1
    second = diagnostic.receipt_effects(cells, "B2")
    assert second["own_edges"] == (3, 4) and second["other_edges"] == (2, 3)
    assert second["discordant_own_minus_other"] == 1
    own = diagnostic.rank_summary([first], "own")
    other = diagnostic.rank_summary([first], "other")
    assert own["within_panel_pairwise_rank_fraction_half_credit_ties"] == 0.75
    assert other["within_panel_pairwise_rank_fraction_half_credit_ties"] == 1
    assert own["strict_complete_separation_panels"] == 0
    assert other["strict_complete_separation_panels"] == 1


def test_signed_counts_do_not_treat_negative_own_response_as_correct_role_tracking():
    value = diagnostic.receipt_effects(
        {(0, 0): 0.0, (0, 1): -5.0, (1, 0): -2.0, (1, 1): -7.0}, "B1"
    )
    assert value["discordant_own_minus_other"] == 3
    assert diagnostic.describe(value["own_edges"])["positive"] == 0
    assert diagnostic.describe(value["own_edges"])["negative"] == 2
    assert diagnostic.describe(value["own_edges"])["mean_absolute"] == 2
    with pytest.raises(ValueError, match="all four"):
        diagnostic.receipt_effects({(0, 0): 0.0}, "B1")


@pytest.mark.parametrize("dtype", ["<f8", ">f8", "<i8", ">i8"])
def test_stdlib_npy_numeric_endianness(dtype):
    shape, actual_dtype, values = diagnostic.npy_values(npy(dtype, (2,), [1, -2]))
    assert shape == (2,) and actual_dtype == dtype[1:] and list(values) == [1, -2]


def test_stdlib_npy_unicode_and_forbidden_pickle_dtype():
    assert diagnostic.npy_values(npy("<U5", (2,), ["alpha", "beta"]))[2] == ["alpha", "beta"]
    header = repr({"descr": "|O", "fortran_order": False, "shape": (1,)}).encode() + b"\n"
    raw = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + b"not a pickle"
    with pytest.raises(ValueError, match="Object"):
        diagnostic.npy_values(raw)
    with pytest.raises(ValueError, match="byte count"):
        diagnostic.npy_values(npy("<f8", (2,), [1, 2])[:-1])


def test_complete_14976_safe_arrays_and_paired_roster(fixture):
    identities = diagnostic.validate_rows(fixture["rows"])
    assert len(identities) == 14976
    arrays, checked = diagnostic.load_scores(
        fixture["bundle"] / "data/llama/predictions.npz", fixture["rows"]
    )
    assert checked == 219648
    assert set(arrays) == set(diagnostic.ARMS)
    assert len(arrays["Offset_AB_only"]) == 9984
    assert all(fixture["rows"][i]["renderer"] != "C" for i in arrays["Offset_AB_only"])


def test_full_factorial_analysis_retains_strata_actor_mapping_and_intercept_control(fixture):
    result, retained = diagnostic.analyse_model(
        fixture["rows"], score_fixture(fixture["rows"]), fixture["groups"]
    )
    assert "C" not in result["arms"]["Offset_AB_only"]
    for fmt in diagnostic.FORMATS:
        all_values = result["arms"]["Mixed512"][fmt]["all_correction"]["B1"]
        assert all_values["receipt_panels"] == 768 and all_values["rows"] == 3072
        assert all_values["pooled_pairs_per_own_or_other"] == 1536
        assert len(all_values["contexts_paired"]) == 48
        assert all(v["receipt_panels"] == 16 for v in all_values["contexts_paired"])
        for stratum in ("correction_easy", "correction_hard"):
            assert result["arms"]["Mixed512"][fmt][stratum]["B1"]["receipt_panels"] == 384
    values = result["arms"]["Mixed512"]["C"]
    assert values["all_correction"]["B1"]["own_record_edges"]["pooled"]["mean"] == pytest.approx(0)
    assert values["all_correction"]["B1"]["other_record_edges"]["pooled"]["mean"] == pytest.approx(
        6
    )
    assert values["correction_easy"]["B1"]["own_record_edges"]["pooled"]["mean"] == pytest.approx(
        0.4
    )
    assert values["correction_hard"]["B1"]["own_record_edges"]["pooled"]["mean"] == pytest.approx(
        -0.4
    )
    assert values["all_correction"]["B2"]["other_record_edges"]["pooled"]["mean"] == pytest.approx(
        10
    )
    control = result["Offset_Ahalf_intercept_invariance_control"]
    assert control["elementary_contrasts_checked"] == 18432 and control["passed"] is True
    assert control["maximum_absolute_difference"] < 1e-12
    example = next(r for r in retained if r["group_id"] == "transport_00" and r["name_map"] == 1)
    assert example["sender"] == "Sender 0" and example["reader"] == "Reader 0"
    assert example["queried_physical_location"] == "location alpha 0"
    assert example["receipt_cell_order"] == [[0, 0], [0, 1], [1, 0], [1, 1]]


def test_array_adjacency_is_irrelevant_and_offset_nonconstant_change_is_rejected(fixture):
    rows = list(reversed(fixture["rows"]))
    original = score_fixture(fixture["rows"])
    n = len(rows)
    reordered = {
        arm: {n - 1 - i: scores for i, scores in values.items()} for arm, values in original.items()
    }
    a, _ = diagnostic.analyse_model(fixture["rows"], original, fixture["groups"])
    b, _ = diagnostic.analyse_model(rows, reordered, fixture["groups"])
    assert a == b
    index = next(
        i
        for i, row in enumerate(fixture["rows"])
        if row["renderer"] == "B" and row["condition"].startswith("correction_")
    )
    changed = list(original["Offset_AB_only"][index])
    changed[2] += 0.1
    original["Offset_AB_only"][index] = tuple(changed)
    with pytest.raises(ValueError, match="intercept-invariance"):
        diagnostic.analyse_model(fixture["rows"], original, fixture["groups"])


def test_case_id_receipt_meaning_and_complete_paths_checked(fixture):
    rows = copy.deepcopy(fixture["rows"])
    rows[0]["state"]["first_receipt"] = 1
    with pytest.raises(ValueError, match="case ID"):
        diagnostic.validate_rows(rows)
    rows = copy.deepcopy(fixture["rows"])
    rows[0]["state"]["world"] = False
    with pytest.raises(ValueError, match="bit types"):
        diagnostic.validate_rows(rows)


def test_bound_compiled_bank_and_complete_bundle_required(fixture, tmp_path):
    with pytest.raises(ValueError, match="completed Nov29"):
        diagnostic.verify_bundle(fixture["bundle"])
    groups, sha = diagnostic.verify_bank(fixture["bank"], fixture["bundle"])
    assert len(groups) == 48 and sha == diagnostic.digest(fixture["bank"])
    altered = tmp_path / "altered_bank.json"
    altered.write_bytes(fixture["bank"].read_bytes() + b" ")
    with pytest.raises(ValueError, match="differs from completed"):
        diagnostic.verify_bank(altered, fixture["bundle"])


def test_new_exploratory_report_is_complete_and_preserves_inputs(fixture, tmp_path):
    before = diagnostic.digest(fixture["bundle"] / "manifest.json")
    output = tmp_path / "new_exploratory_v1"
    result = diagnostic.run(
        fixture["bundle"], output, bank=fixture["bank"], allow_test_fixture=True
    )
    assert result["post_hoc"] is result["descriptive_only"] is True
    assert (
        result["new_model_calls"] == result["classifier_fits"] == result["thresholds_selected"] == 0
    )
    assert result["current_qualification_outputs_read"] is False
    assert diagnostic.read_json(output / "manifest.json")["status"] == "complete"
    assert set(diagnostic.read_json(output / "paired_cells.json.gz")) == {"llama", "qwen"}
    assert "not interventions on an internal circuit" in (output / "README.md").read_text()
    assert before == diagnostic.digest(fixture["bundle"] / "manifest.json")
    with pytest.raises(ValueError, match="fresh exploratory"):
        diagnostic.run(fixture["bundle"], output, bank=fixture["bank"], allow_test_fixture=True)
    assert math.isfinite(
        result["models"]["llama"]["arms"]["Mixed512"]["C"]["all_correction"]["B1"][
            "discordant_own_minus_other"
        ]["mean"]
    )
