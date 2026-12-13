"""Post hoc matched receipt-margin sensitivity on completed Nov29 transport.

Standard-library only, no fitting, threshold choice, model calls or current
qualification inputs. The complete four receipt cells are mandatory. This is
an exploratory frozen-readout diagnostic, not a causal or fresh confirmation.
"""

from __future__ import annotations

import argparse
import array
import ast
import gzip
import hashlib
import json
import math
import re
import struct
import sys
import zipfile
from collections import defaultdict
from datetime import UTC, datetime
from itertools import product
from pathlib import Path, PurePosixPath

MODELS = ("llama", "qwen")
ARMS = ("A512", "Mixed512", "Ahalf256", "Offset_AB_only")
FORMATS = ("A", "B", "C")
GROUPS = tuple(f"transport_{i:02d}" for i in range(48))
FIELDS = ("initial", "update", "first_receipt", "receipt")
CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))
SCOPE = (
    "Exploratory post hoc descriptive own-record versus other-record sensitivity "
    "of frozen receipt-head margins on the completed 29 November transport bank. "
    "All four receipt cells are matched on context, I, M, world and name map. "
    "No fitting, calibration, threshold tuning, inference or fresh confirmation; "
    "no mechanistic, causal or general format-population claim."
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def write_json_new(path, value):
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    with Path(path).open("xb") as stream:
        stream.write(gzip.compress(raw, mtime=0) if str(path).endswith(".gz") else raw)


def npy_values(raw):
    """Read only simple C-order float64/int64/fixed Unicode NPY arrays, no pickle."""
    require(raw[:6] == b"\x93NUMPY" and len(raw) >= 10, "Invalid NPY magic/header")
    version = raw[6:8]
    require(version in (b"\x01\x00", b"\x02\x00", b"\x03\x00"), "Unsupported NPY version")
    start = 10 if version == b"\x01\x00" else 12
    require(len(raw) >= start, "Truncated NPY header")
    length = struct.unpack("<H" if start == 10 else "<I", raw[8:start])[0]
    require(length <= 65536 and start + length <= len(raw), "Invalid NPY header length")
    header = ast.literal_eval(
        raw[start : start + length].decode("utf-8" if version == b"\x03\x00" else "latin1")
    )
    require(
        isinstance(header, dict)
        and set(header) == {"descr", "fortran_order", "shape"}
        and header["fortran_order"] is False
        and isinstance(header["shape"], tuple)
        and 1 <= len(header["shape"]) <= 2
        and all(type(n) is int and n >= 0 for n in header["shape"]),
        "Wrong NPY shape/order/header",
    )
    shape, dtype, data = header["shape"], header["descr"], raw[start + length :]
    count = math.prod(shape)
    if dtype in ("<f8", ">f8", "<i8", ">i8"):
        require(len(data) == count * 8, "NPY data byte count differs")
        values = array.array("d" if dtype[1:] == "f8" else "q")
        values.frombytes(data)
        require(values.itemsize == 8, "Platform lacks required 64-bit array type")
        if (dtype[0] == "<") != (sys.byteorder == "little"):
            values.byteswap()
        return shape, dtype[1:], values
    match = re.fullmatch(r"([<>])U([1-9][0-9]*)", dtype) if isinstance(dtype, str) else None
    require(match is not None, "Object, structured or unsupported NPY dtype is forbidden")
    width = int(match[2]) * 4
    require(len(shape) == 1 and len(data) == count * width, "Wrong Unicode NPY byte inventory")
    encoding = "utf-32-le" if match[1] == "<" else "utf-32-be"
    values = [
        data[i * width : (i + 1) * width].decode(encoding).rstrip("\x00") for i in range(count)
    ]
    return shape, "unicode", values


def load_scores(path, rows):
    expected = {"row_ids"} | {
        arm + "__" + field
        for arm in ARMS
        for field in ("indices", "factor_margins", "factor_predictions", "verdicts")
    }
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(
            len(names) == len(set(names)) and set(names) == {name + ".npy" for name in expected},
            "Wrong safe prediction NPZ inventory",
        )
        arrays = {name: npy_values(archive.read(name + ".npy")) for name in expected}
    shape, dtype, ids = arrays["row_ids"]
    require(
        shape == (len(rows),) and dtype == "unicode" and ids == [r["row_id"] for r in rows],
        "Saved prediction row IDs/order differ",
    )
    result = {}
    checked = 0
    for arm in ARMS:
        wanted = [
            i
            for i, row in enumerate(rows)
            if arm != "Offset_AB_only" or row["renderer"] in ("A", "B")
        ]
        si, di, indices = arrays[arm + "__indices"]
        sm, dm, margins = arrays[arm + "__factor_margins"]
        sb, db, bits = arrays[arm + "__factor_predictions"]
        sv, dv, verdicts = arrays[arm + "__verdicts"]
        require(
            si == sv == (len(wanted),)
            and sm == sb == (len(wanted), 4)
            and di == db == dv == "i8"
            and dm == "f8"
            and list(indices) == wanted,
            "Saved arm shape/indices/dtype differ",
        )
        require(all(math.isfinite(v) for v in margins), "Nonfinite frozen margin")
        mapped = {}
        for local, original in enumerate(indices):
            scores = tuple(margins[4 * local : 4 * local + 4])
            decisions = tuple(bits[4 * local : 4 * local + 4])
            require(
                decisions == tuple(int(v > 0) for v in scores), "Saved strict-zero decisions differ"
            )
            i, m, first, second = decisions
            require(
                verdicts[local] == (1 - m if second else m if first else i),
                "Saved factor fold differs",
            )
            mapped[original] = scores
        result[arm] = mapped
        checked += len(wanted) * 4
    return result, checked


def validate_rows(rows):
    require(
        isinstance(rows, list)
        and len(rows) == 14976
        and len({r.get("row_id") for r in rows}) == 14976
        and all(isinstance(r.get("row_id"), str) and r["row_id"] for r in rows),
        "Need exact unique 14976-row completed roster",
    )
    require({r.get("group_id") for r in rows} == set(GROUPS), "Wrong fixed 48-context roster")
    cells, counterparts = defaultdict(set), defaultdict(dict)
    for row in rows:
        require(
            row.get("renderer") in FORMATS and row.get("partition") == row.get("split") == "test",
            "Wrong renderer/split",
        )
        state, condition = row.get("state"), row.get("condition")
        require(
            isinstance(state, dict) and state.get("group_id") == row["group_id"],
            "Missing or wrong formal state",
        )
        if condition == "asserted":
            require(
                set(state) == {"group_id", "mechanism", "asserted", "world", "name_map"}
                and state["mechanism"] == "asserted",
                "Wrong asserted state",
            )
            fields, family, gold = ("asserted", "world", "name_map"), "asserted", state["asserted"]
        else:
            require(
                set(state) == {"group_id", "mechanism", *FIELDS, "world", "name_map"},
                "Wrong correction/message fields",
            )
            if condition == "one_step":
                require(
                    state["mechanism"] == "message" and state["first_receipt"] is None,
                    "Wrong one-step factors",
                )
                fields, family = ("initial", "update", "receipt", "world", "name_map"), "message"
                gold = state["update"] if state["receipt"] else state["initial"]
            else:
                require(
                    condition in ("correction_easy", "correction_hard")
                    and state["mechanism"] == "correction"
                    and condition
                    == (
                        "correction_easy"
                        if state["initial"] == state["update"]
                        else "correction_hard"
                    ),
                    "Wrong correction condition",
                )
                fields, family = (*FIELDS, "world", "name_map"), "correction"
                gold = (
                    1 - state["update"]
                    if state["receipt"]
                    else state["update"]
                    if state["first_receipt"]
                    else state["initial"]
                )
        require(
            all(type(state[f]) is int and state[f] in (0, 1) for f in fields),
            "Formal bit types differ",
        )
        require(type(row.get("gold")) is int and row["gold"] == gold, "Formal gold differs")
        if condition == "asserted":
            encoded = f"e{state['asserted']}_w{state['world']}_map{state['name_map']}"
        else:
            encoded = f"i{state['initial']}_u{state['update']}_b{state['receipt']}"
            if condition.startswith("correction_"):
                encoded += f"_b1{state['first_receipt']}"
            encoded += f"_w{state['world']}_map{state['name_map']}"
        require(
            row["row_id"] == f"{row['group_id']}__{condition}_{row['renderer']}__{encoded}",
            "Encoded case ID and formal receipt/state fields differ",
        )
        key = row["group_id"], row["renderer"], family
        cell = tuple(state[f] for f in fields)
        require(cell not in cells[key], "Duplicate formal cell")
        cells[key].add(cell)
        identity = row["group_id"], condition, tuple(sorted(state.items()))
        require(row["renderer"] not in counterparts[identity], "Duplicate format counterpart")
        counterparts[identity][row["renderer"]] = row["gold"]
    for group, fmt, family in product(GROUPS, FORMATS, ("asserted", "message", "correction")):
        require(
            cells[group, fmt, family]
            == set(product((0, 1), repeat={"asserted": 3, "message": 5, "correction": 6}[family])),
            "Incomplete crossed formal roster",
        )
    require(
        len(counterparts) == 4992
        and all(
            set(pair) == set(FORMATS) and len(set(pair.values())) == 1
            for pair in counterparts.values()
        ),
        "Missing or target-changing format counterpart",
    )
    return {
        row["row_id"]: tuple(
            (key, row[key]) for key in ("renderer", "condition", "group_id", "state", "gold")
        )
        for row in rows
    }


def quantile(values, probability):
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def describe(values):
    require(
        bool(values) and all(math.isfinite(v) for v in values), "Invalid paired contrast values"
    )
    return {
        "count": len(values),
        "mean": math.fsum(values) / len(values),
        "mean_absolute": math.fsum(abs(v) for v in values) / len(values),
        "quantiles_10_50_90": [quantile(values, p) for p in (0.1, 0.5, 0.9)],
        "positive": sum(v > 0 for v in values),
        "negative": sum(v < 0 for v in values),
        "exact_zero": sum(v == 0 for v in values),
    }


def receipt_effects(cells, head):
    require(
        set(cells) == set(CELLS)
        and head in ("B1", "B2")
        and all(math.isfinite(v) for v in cells.values()),
        "Need all four finite receipt cells",
    )
    h00, h01, h10, h11 = (cells[cell] for cell in CELLS)
    first_edges, second_edges = (h10 - h00, h11 - h01), (h01 - h00, h11 - h10)
    own, other = (first_edges, second_edges) if head == "B1" else (second_edges, first_edges)
    own_mean, other_mean = math.fsum(own) / 2, math.fsum(other) / 2
    discordant = h10 - h01 if head == "B1" else h01 - h10
    require(
        math.isclose(own_mean - other_mean, discordant, rel_tol=1e-12, abs_tol=1e-12),
        "Receipt contrast algebra differs",
    )
    positive_own, negative_own = (
        ((h10, h11), (h00, h01)) if head == "B1" else ((h01, h11), (h00, h10))
    )
    positive_other, negative_other = (
        ((h01, h11), (h00, h10)) if head == "B1" else ((h10, h11), (h00, h01))
    )
    return {
        "own_edges": own,
        "other_edges": other,
        "own_mean": own_mean,
        "other_mean": other_mean,
        "discordant_own_minus_other": discordant,
        "absolute_own_minus_other": math.fsum(abs(v) for v in own) / 2
        - math.fsum(abs(v) for v in other) / 2,
        "interaction": math.fsum((h11, -h10, -h01, h00)),
        "own_rank_differences": tuple(a - b for a, b in product(positive_own, negative_own)),
        "other_rank_differences": tuple(a - b for a, b in product(positive_other, negative_other)),
    }


def rank_summary(effects, role):
    differences = [v for effect in effects for v in effect[role + "_rank_differences"]]
    counts = {
        "positive": sum(v > 0 for v in differences),
        "negative": sum(v < 0 for v in differences),
        "exact_zero": sum(v == 0 for v in differences),
    }
    return {
        "within_panel_pairwise_comparisons": len(differences),
        **counts,
        "within_panel_pairwise_rank_fraction_half_credit_ties": (
            counts["positive"] + 0.5 * counts["exact_zero"]
        )
        / len(differences),
        "strict_complete_separation_panels": sum(
            all(v > 0 for v in effect[role + "_rank_differences"]) for effect in effects
        ),
        "both_conditional_edges_positive_panels": sum(
            all(v > 0 for v in effect[role + "_edges"]) for effect in effects
        ),
    }


def head_summary(panels, head):
    effects = [receipt_effects(cells, head) for _, cells in panels]
    context = []
    for group in GROUPS:
        local = [(key, cells) for key, cells in panels if key[0] == group]
        values = [receipt_effects(cells, head) for _, cells in local]
        require(len(local) in (8, 16), "Wrong matched panels per context")
        context.append(
            {
                "group_id": group,
                "receipt_panels": len(local),
                "cell_margin_means": {
                    str(a) + str(b): math.fsum(cells[a, b] for _, cells in local) / len(local)
                    for a, b in CELLS
                },
                **{
                    name: math.fsum(v[name] for v in values) / len(values)
                    for name in (
                        "own_mean",
                        "other_mean",
                        "discordant_own_minus_other",
                        "absolute_own_minus_other",
                        "interaction",
                    )
                },
            }
        )
    require(len(panels) in (384, 768), "Wrong receipt panel census")
    return {
        "contexts": 48,
        "receipt_panels": len(panels),
        "rows": len(panels) * 4,
        "conditional_pairs_per_edge": len(panels),
        "pooled_pairs_per_own_or_other": len(panels) * 2,
        "cell_margin_means": {
            str(a) + str(b): math.fsum(cells[a, b] for _, cells in panels) / len(panels)
            for a, b in CELLS
        },
        "own_record_edges": {
            "other_bit_0": describe([e["own_edges"][0] for e in effects]),
            "other_bit_1": describe([e["own_edges"][1] for e in effects]),
            "pooled": describe([v for e in effects for v in e["own_edges"]]),
        },
        "other_record_edges": {
            "own_bit_0": describe([e["other_edges"][0] for e in effects]),
            "own_bit_1": describe([e["other_edges"][1] for e in effects]),
            "pooled": describe([v for e in effects for v in e["other_edges"]]),
        },
        "all_four_cell_rank_diagnostics": {
            role: rank_summary(effects, role) for role in ("own", "other")
        },
        "discordant_own_minus_other": describe([e["discordant_own_minus_other"] for e in effects]),
        "absolute_own_minus_other": describe([e["absolute_own_minus_other"] for e in effects]),
        "interaction": describe([e["interaction"] for e in effects]),
        "contexts_paired": context,
    }


def analyse_model(rows, scores, groups):
    results, retained = {}, []
    for arm in ARMS:
        results[arm] = {}
        for fmt in ("A", "B") if arm == "Offset_AB_only" else FORMATS:
            heads = {name: defaultdict(dict) for name in ("B1", "B2")}
            for original, margins in scores[arm].items():
                row = rows[original]
                if row["renderer"] != fmt or not row["condition"].startswith("correction_"):
                    continue
                state = row["state"]
                key = (
                    row["group_id"],
                    state["initial"],
                    state["update"],
                    state["world"],
                    state["name_map"],
                )
                cell = state["first_receipt"], state["receipt"]
                for head, column in (("B1", 2), ("B2", 3)):
                    require(cell not in heads[head][key], "Repeated receipt path")
                    heads[head][key][cell] = margins[column]
            require(
                all(
                    len(panels) == 768
                    and all(set(cells) == set(CELLS) for cells in panels.values())
                    for panels in heads.values()
                ),
                "Incomplete all-four receipt pairing",
            )
            results[arm][fmt] = {}
            for stratum in ("all_correction", "correction_easy", "correction_hard"):
                result = {}
                for head, panels in heads.items():
                    chosen = [
                        (key, cells)
                        for key, cells in sorted(panels.items())
                        if stratum == "all_correction"
                        or (key[1] == key[2]) == (stratum == "correction_easy")
                    ]
                    result[head] = head_summary(chosen, head)
                results[arm][fmt][stratum] = result
            for key, cells in sorted(heads["B1"].items()):
                group = groups[key[0]]
                places = group["locations"][::-1] if key[4] else group["locations"]
                retained.append(
                    {
                        "arm": arm,
                        "renderer": fmt,
                        "group_id": key[0],
                        "initial": key[1],
                        "update": key[2],
                        "world": key[3],
                        "name_map": key[4],
                        "sender": group["sender"],
                        "reader": group["reader"],
                        "queried_physical_location": places[1],
                        "initial_shared_location": places[key[1]],
                        "first_report_location": places[key[2]],
                        "replacement_report_location": places[1 - key[2]],
                        "private_world_location": places[key[3]],
                        "receipt_cell_order": [list(cell) for cell in CELLS],
                        "first_receipt_semantics": "Sender-accepted 09:07 record of reader fully reading the 09:05 first report",
                        "second_receipt_semantics": "Sender-accepted 09:12 record of reader fully reading the 09:10 replacement report",
                        "B1_cells_00_01_10_11": [cells[cell] for cell in CELLS],
                        "B2_cells_00_01_10_11": [heads["B2"][key][cell] for cell in CELLS],
                    }
                )
    changes = {}
    for arm, formats in results.items():
        changes[arm] = {}
        for left, right in (("B", "A"), ("C", "A"), ("C", "B")):
            if left not in formats or right not in formats:
                continue
            changes[arm][left + "_minus_" + right] = {}
            for stratum in ("all_correction", "correction_easy", "correction_hard"):
                changes[arm][left + "_minus_" + right][stratum] = {}
                for head in ("B1", "B2"):
                    a = formats[left][stratum][head]["contexts_paired"]
                    b = formats[right][stratum][head]["contexts_paired"]
                    require(
                        [v["group_id"] for v in a] == [v["group_id"] for v in b] == list(GROUPS),
                        "Unmatched format contexts",
                    )
                    changes[arm][left + "_minus_" + right][stratum][head] = {
                        name: describe([x[name] - y[name] for x, y in zip(a, b, strict=True)])
                        for name in (
                            "own_mean",
                            "other_mean",
                            "discordant_own_minus_other",
                            "absolute_own_minus_other",
                            "interaction",
                        )
                    }
    invariant = []
    for fmt in ("A", "B"):
        for head in ("B1", "B2"):
            original = {
                (r["group_id"], r["initial"], r["update"], r["world"], r["name_map"]): r[
                    head + "_cells_00_01_10_11"
                ]
                for r in retained
                if r["arm"] == "Ahalf256" and r["renderer"] == fmt
            }
            adjusted = {
                (r["group_id"], r["initial"], r["update"], r["world"], r["name_map"]): r[
                    head + "_cells_00_01_10_11"
                ]
                for r in retained
                if r["arm"] == "Offset_AB_only" and r["renderer"] == fmt
            }
            require(
                set(original) == set(adjusted) and len(original) == 768,
                "Offset/A-half receipt panels differ",
            )
            for key in original:
                a = receipt_effects(dict(zip(CELLS, original[key], strict=True)), head)
                b = receipt_effects(dict(zip(CELLS, adjusted[key], strict=True)), head)
                for field in ("own_edges", "other_edges"):
                    invariant.extend(abs(x - y) for x, y in zip(a[field], b[field], strict=True))
                invariant.extend(
                    abs(a[field] - b[field])
                    for field in ("discordant_own_minus_other", "interaction")
                )
    require(
        len(invariant) == 18432 and max(invariant) <= 1e-12,
        "Offset intercept-invariance control failed",
    )
    return {
        "arms": results,
        "paired_context_format_changes": changes,
        "Offset_Ahalf_intercept_invariance_control": {
            "elementary_contrasts_checked": len(invariant),
            "maximum_absolute_difference": max(invariant),
            "arithmetic_identity_tolerance": 1e-12,
            "passed": True,
            "scope": "Within-renderer edge/swap/interaction equality only; no scientific zero-effect tolerance",
        },
    }, retained


def verify_bundle(bundle, *, allow_test_fixture=False):
    bundle = Path(bundle).resolve()
    manifest = read_json(bundle / "manifest.json")
    require(
        manifest.get("schema") == "transport-saved-score-replay-bundle-v1"
        and type(manifest.get("test_fixture")) is bool
        and (not manifest["test_fixture"] or allow_test_fixture)
        and manifest.get("new_model_calls") == manifest.get("classifier_fits") == 0,
        "Only completed Nov29 transport score bundles are accepted",
    )
    bindings = {"manifest.json": digest(bundle / "manifest.json")}
    for model in MODELS:
        for name in ("rows.json.gz", "predictions.npz"):
            relative = "data/" + model + "/" + name
            safe = PurePosixPath(relative)
            require(
                not safe.is_absolute() and ".." not in safe.parts, "Unsafe completed input path"
            )
            path = bundle / relative
            record = manifest.get("members", {}).get(relative, {})
            require(
                not path.is_symlink()
                and path.resolve().is_relative_to(bundle)
                and path.is_file()
                and path.stat().st_size == record.get("bytes")
                and digest(path) == record.get("sha256"),
                "Changed or missing completed score input: " + relative,
            )
            bindings[relative] = record["sha256"]
    relative = "evidence/native-references.json.gz"
    path = bundle / relative
    record = manifest.get("members", {}).get(relative, {})
    require(
        not path.is_symlink()
        and path.resolve().is_relative_to(bundle)
        and path.is_file()
        and path.stat().st_size == record.get("bytes")
        and digest(path) == record.get("sha256"),
        "Changed native completion/reference evidence",
    )
    native = read_json(path)
    require(
        native.get("state", {}).get("status") == "complete_audited"
        and native.get("latent_audit_receipt", {}).get("status")
        == native.get("prose_audit_receipt", {}).get("status")
        == "pass",
        "Require completed and independently audited Nov29 evidence",
    )
    bindings[relative] = record["sha256"]
    return bundle, bindings


def verify_bank(bank_path, bundle):
    native = read_json(bundle / "evidence/native-references.json.gz")
    banks = [
        sha
        for name, sha in native["latent_audit_receipt"]["input_sha256"].items()
        if name.replace("\\", "/").endswith("/transport_v1/compiled_v1/bank.json")
    ]
    require(
        len(banks) == 1 and digest(bank_path) == banks[0],
        "Compiled actor/location bank differs from completed native audit",
    )
    bank = read_json(bank_path)
    require(
        bank.get("schema") == "belief-renderer-transport-bank-v1"
        and bank.get("human_review_complete") is False
        and bank.get("model_observations") == 0
        and isinstance(bank.get("groups"), list)
        and [g["group_id"] for g in bank["groups"]] == list(GROUPS),
        "Wrong bound compiled context bank",
    )
    groups = {g["group_id"]: g for g in bank["groups"]}
    for group in groups.values():
        require(
            all(
                isinstance(group.get(role), str) and group[role].strip()
                for role in ("sender", "reader")
            )
            and group["sender"] != group["reader"]
            and isinstance(group.get("locations"), list)
            and len(group["locations"]) == 2
            and all(isinstance(place, str) and place.strip() for place in group["locations"])
            and len(set(group["locations"])) == 2,
            "Ambiguous actor or physical-location mapping",
        )
    return groups, banks[0]


def markdown(result):
    lines = [
        "# Exploratory receipt-head sensitivity, v1",
        "",
        SCOPE,
        "",
        "Scores are raw frozen logistic margins. Signed own-record effects should be positive under the head's original orientation; other-record effects should be zero for an invariant own-record readout. These are descriptive functional responses of the fixed readout, not interventions on an internal circuit.",
        "",
        "All-correction analysis includes independent I/M combinations. Easy and hard strata are retained separately because I=M in easy cases and I=1−M in hard cases.",
        "",
        "## Mixed512 matched effects",
        "",
        "Means below use all four receipt cells. All correction: 768 receipt panels / 3,072 rows per format; hard: 384 panels / 1,536 rows. Each head has two own and two other conditional edges per panel.",
        "",
        "| Model | Stratum | Format | Head | Signed own effect | Signed other effect | Own−other discordant contrast | Mean absolute own / other | Interaction |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in MODELS:
        for stratum in ("all_correction", "correction_easy", "correction_hard"):
            for fmt, head in product(FORMATS, ("B1", "B2")):
                values = result["models"][model]["arms"]["Mixed512"][fmt][stratum][head]
                own, other = (
                    values["own_record_edges"]["pooled"],
                    values["other_record_edges"]["pooled"],
                )
                lines.append(
                    f"| {model} | {stratum} | {fmt} | {head} | {own['mean']:.6f} | {other['mean']:.6f} | {values['discordant_own_minus_other']['mean']:.6f} | {own['mean_absolute']:.6f} / {other['mean_absolute']:.6f} | {values['interaction']['mean']:.6f} |"
                )
    lines += [
        "",
        "## Mixed512 directions and four-cell rank controls",
        "",
        "Signs use exact zero, with no outcome-chosen epsilon. Rank fractions compare the two own-positive cells against the two own-negative cells within each matched panel (four comparisons); ties get half credit. These ranks are invariant to a positive scale or intercept change within that panel. A positive own-minus-other contrast alone is insufficient when both effects point in the wrong direction.",
        "",
        "| Model | Stratum | Format | Head | Own edges + / 0 / − | Other edges + / 0 / − | Own / other four-cell rank fraction | Discordant + / 0 / − |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for model, stratum, fmt, head in product(
        MODELS, ("all_correction", "correction_easy", "correction_hard"), FORMATS, ("B1", "B2")
    ):
        values = result["models"][model]["arms"]["Mixed512"][fmt][stratum][head]
        own = values["own_record_edges"]["pooled"]
        other = values["other_record_edges"]["pooled"]
        discordant = values["discordant_own_minus_other"]
        rank = values["all_four_cell_rank_diagnostics"]
        lines.append(
            f"| {model} | {stratum} | {fmt} | {head} | {own['positive']} / {own['exact_zero']} / {own['negative']} | {other['positive']} / {other['exact_zero']} / {other['negative']} | {rank['own']['within_panel_pairwise_rank_fraction_half_credit_ties']:.6f} / {rank['other']['within_panel_pairwise_rank_fraction_half_credit_ties']:.6f} | {discordant['positive']} / {discordant['exact_zero']} / {discordant['negative']} |"
        )
    lines += [
        "",
        "## Mixed512 conditional signed edge means",
        "",
        "Each condition keeps the other record fixed. This exposes interactions that a pooled mean can conceal.",
        "",
        "| Model | Stratum | Format | Head | Own given other 0 / 1 | Other given own 0 / 1 |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for model, stratum, fmt, head in product(
        MODELS, ("all_correction", "correction_easy", "correction_hard"), FORMATS, ("B1", "B2")
    ):
        values = result["models"][model]["arms"]["Mixed512"][fmt][stratum][head]
        own, other = values["own_record_edges"], values["other_record_edges"]
        lines.append(
            f"| {model} | {stratum} | {fmt} | {head} | {own['other_bit_0']['mean']:.6f} / {own['other_bit_1']['mean']:.6f} | {other['own_bit_0']['mean']:.6f} / {other['own_bit_1']['mean']:.6f} |"
        )
    lines += [
        "",
        "## Exact contrasts and controls",
        "",
        "Let h00,h01,h10,h11 be a head's margins with (first-reading bit, replacement-reading bit) equal to 00,01,10,11, holding context, I, M, world, names and renderer fixed.",
        "",
        "- B1 own: h10−h00 and h11−h01; other: h01−h00 and h11−h10.",
        "- B2 own: h01−h00 and h11−h10; other: h10−h00 and h11−h01.",
        "- Interaction: h11−h10−h01+h00. Discordant own-minus-other is h10−h01 for B1 and h01−h10 for B2; it preserves the number of read reports. Both 00 and 11 cells remain mandatory and reported.",
        "- Every conditional edge, its signed and absolute distribution, all four cell means, 48 context summaries and paired context format changes are retained in results.json.gz. Every matched receipt cell is retained in paired_cells.json.gz.",
        "- All original score rows, strict-zero bits and folds are checked for consistency. Offset remains A/B only. The same formal roster is checked across checkpoints and renderers.",
        "- Encoded case IDs are checked against the compiled formal fields, including the legacy ID's b=second receipt and b1=first receipt. Named sender/reader roles and physical locations are resolved from the exact compiled bank hash bound by the completed native audit; these mappings are retained with every paired panel. This is not independent human semantic validation.",
        "",
        "## Limits",
        "",
        "This analysis was designed after inspecting completed Nov29 results. It is exploratory and descriptive, with no new primary, significance test, confidence interval, fit, threshold or model call. C jointly changes order, archive layout, instructions and query wording. An effect on the other record cannot isolate order or prove role rebinding, internal representation geometry, information loss or a causal mechanism. I/M, world and names are held fixed within every pair, but the stimulus intervention is on the rendered text and its downstream fixed readout. Raw margin scales are not calibrated across heads, arms or checkpoints. A future isolated layout-by-order study requires separately frozen contrasts, fresh contexts and qualified behavioral controls. Current Nov30 qualification outputs were not inputs.",
        "",
        "The full numerical artifact contains A512, Mixed512, Ahalf256 and the defined A/B Offset arm. Completed inputs and producer artifacts were not modified.",
        "",
    ]
    for model in MODELS:
        control = result["models"][model]["Offset_Ahalf_intercept_invariance_control"]
        lines.append(
            f"Offset/Ahalf256 within-renderer control ({model}): {control['elementary_contrasts_checked']:,} edge/swap/interaction values checked; maximum absolute difference {control['maximum_absolute_difference']:.6g}. The 1e−12 arithmetic identity tolerance is separate from the exact-zero scientific sign counts."
        )
    lines.append("")
    return "\n".join(lines)


def run(bundle, output, *, bank, allow_test_fixture=False):
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    require(
        not output.exists()
        and not output.is_relative_to(bundle)
        and not bundle.is_relative_to(output),
        "Use a fresh exploratory directory outside completed inputs",
    )
    bundle, bindings = verify_bundle(bundle, allow_test_fixture=allow_test_fixture)
    bank = Path(bank).resolve()
    groups, bank_sha = verify_bank(bank, bundle)
    output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve()
    started = {
        "schema": "transport-receipt-sensitivity-start-v1",
        "started_at": datetime.now(UTC).isoformat(),
        "scope": SCOPE,
        "source_sha256": digest(source),
        "completed_input_sha256": bindings,
        "compiled_bank_sha256": bank_sha,
        "new_model_calls": 0,
        "classifier_fits": 0,
    }
    write_json_new(output / "started.json", started)
    try:
        result = {
            "schema": "transport-receipt-sensitivity-v1",
            "scope": SCOPE,
            "post_hoc": True,
            "descriptive_only": True,
            "models": {},
            "controls": {},
            "new_model_calls": 0,
            "classifier_fits": 0,
            "thresholds_selected": 0,
            "current_qualification_outputs_read": False,
        }
        retained, reference = {}, None
        for model in MODELS:
            payload = read_json(bundle / "data" / model / "rows.json.gz")
            rows = payload["rows"] if isinstance(payload, dict) else payload
            identities = validate_rows(rows)
            require(
                reference is None or identities == reference,
                "Cross-checkpoint formal metadata differs",
            )
            reference = identities
            scores, checked = load_scores(bundle / "data" / model / "predictions.npz", rows)
            result["models"][model], retained[model] = analyse_model(rows, scores, groups)
            result["controls"][model] = {
                "full_rows_checked": len(rows),
                "factor_margins_checked": checked,
                "all_four_receipt_panels_per_main_arm_format": 768,
                "hard_or_easy_receipt_panels_per_format": 384,
                "contexts": 48,
                "all_correction_base_panels_per_context": 16,
                "hard_or_easy_base_panels_per_context": 8,
                "all_format_counterparts_complete": True,
                "all_receipt_cells_complete": True,
                "encoded_ID_state_bijection_checked": True,
                "bound_named_actor_location_mapping_checked": True,
                "Offset_C_defined": False,
            }
        _, final_bindings = verify_bundle(bundle, allow_test_fixture=allow_test_fixture)
        require(
            final_bindings == bindings
            and digest(source) == started["source_sha256"]
            and digest(bank) == bank_sha,
            "Diagnostic source/input changed",
        )
        write_json_new(output / "results.json.gz", result)
        write_json_new(output / "paired_cells.json.gz", retained)
        with (output / "README.md").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(markdown(result))
        manifest = {
            "schema": "transport-receipt-sensitivity-manifest-v1",
            "status": "complete",
            "created_at": datetime.now(UTC).isoformat(),
            "post_hoc": True,
            "scope": SCOPE,
            "source_sha256": started["source_sha256"],
            "completed_bundle_manifest_sha256": bindings["manifest.json"],
            "completed_input_sha256": bindings,
            "compiled_bank_sha256": bank_sha,
            "output_sha256": {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()},
            "new_model_calls": 0,
            "classifier_fits": 0,
            "thresholds_selected": 0,
            "current_qualification_outputs_read": False,
        }
        write_json_new(output / "manifest.json", manifest)
        return result
    except BaseException as error:
        write_json_new(
            output / "failure.json",
            {"status": "failed_preserved", "error_type": type(error).__name__, "error": str(error)},
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.bundle, args.output, bank=args.bank)
    print(
        json.dumps(
            {"status": "complete", "post_hoc": True, "report": str(args.output / "README.md")}
        )
    )


if __name__ == "__main__":
    main()
