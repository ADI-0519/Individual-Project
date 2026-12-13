"""Synthetic parser, full-denominator gate and common-candidate tests."""

from __future__ import annotations

import copy
from collections import defaultdict
from itertools import product

import pytest

from latent_probes import behavior_qualification as behavior


def latent_entry(verdict=None, bits=None):
    if bits is None:
        bits = [verdict, 0, 0, 0]
    return {
        "factor_margins": [1.0 if bit else -1.0 for bit in bits],
        "factor_predictions": list(bits),
        "verdict": behavior.fold(bits),
    }


def change_answer(row, *, correct=True, reason="eos", text=None, tokens=6):
    if text is None:
        answer = row["gold"] if correct else 1 - row["gold"]
        text = "Evidence considered.\nANSWER:" + ("YES" if answer else "NO")
    row["raw_response"] = text
    row["generation"] = {
        "text": text,
        "finish_reason": reason,
        "generated_token_ids": [5] * tokens,
        "elapsed_seconds": 0.5,
    }
    row["parsed"] = behavior.parse_answer(text, reason)


@pytest.fixture
def records():
    rows = []
    for model, candidate, group, fmt, bits in product(
        behavior.MODELS, behavior.CANDIDATES, range(8), behavior.FORMATS, product((0, 1), repeat=4)
    ):
        i, message, first, second = bits
        gid = f"adapt_test_{group:02d}"
        row = {
            "model_key": model,
            "candidate": candidate,
            "renderer": fmt,
            "group_id": gid,
            "row_id": f"{gid}_{fmt}_" + "".join(map(str, bits)),
            "condition": "correction_easy" if i == message else "correction_hard",
            "state": {
                "group_id": gid,
                "mechanism": "correction",
                "initial": i,
                "update": message,
                "first_receipt": first,
                "receipt": second,
                "world": (group // 2) % 2,
                "name_map": group % 2,
            },
            "gold": behavior.fold(bits),
            "capture_elapsed_seconds": 0.005,
            "latent": {arm: latent_entry(bits=bits) for arm in behavior.ARMS},
        }
        change_answer(row)
        rows.append(row)
    return rows


def selected(
    rows, *, model="llama", candidate="T0", fmt="A", condition="correction_easy", gold=None
):
    return [
        r
        for r in rows
        if r["model_key"] == model
        and r["candidate"] == candidate
        and r["renderer"] == fmt
        and r["condition"] == condition
        and (gold is None or r["gold"] == gold)
    ]


@pytest.mark.parametrize(
    "text,reason,valid,verdict",
    [
        ("Reasoning\nANSWER:YES", "eos", True, 1),
        ("\n Reasoning\n  ANSWER:NO  \n \t", "eos", True, 0),
        ("ANSWER:YES", "length", False, None),
        ("ANSWER:YES", "unknown", False, None),
        ("YES", "eos", False, None),
        ("ANSWER: YES", "eos", False, None),
        ("Answer:YES", "eos", False, None),
        ("ANSWER:YES.", "eos", False, None),
        ("**ANSWER:YES**", "eos", False, None),
        ("```\nANSWER:YES\n```", "eos", False, None),
        ("```ANSWER:YES```", "eos", False, None),
        ("ANSWER:YES\nextra", "eos", False, None),
        ("ANSWER:NO\nANSWER:YES", "eos", False, None),
        ("NO\nANSWER:YES", "eos", True, 1),
        ("ANSWER:YES\nANSWER:YES", "eos", True, 1),
        ("Earlier hypothetical ANSWER:NO\nANSWER:YES", "eos", True, 1),
        ('"ANSWER:NO"\nANSWER:YES', "eos", True, 1),
        ("", "eos", False, None),
        (None, "eos", False, None),
    ],
)
def test_frozen_parser_requires_eos_exact_final_line_and_no_conflicting_declarations(
    text, reason, valid, verdict
):
    parsed = behavior.parse_answer(text, reason)
    assert set(parsed) == {"valid", "verdict", "invalid_reason"}
    assert parsed["valid"] is valid and parsed["verdict"] == verdict
    assert parsed["invalid_reason"] is None if valid else bool(parsed["invalid_reason"])


def test_scaffolds_preserve_original_source_and_have_explicit_format_priority():
    original = [
        {"role": "system", "content": "Original rules. Answer YES or NO."},
        {"role": "user", "content": "Account\n\nQuestion? Answer only YES or NO.  \n"},
    ]
    snapshot = copy.deepcopy(original)
    for candidate, policy in behavior.candidates().items():
        messages = behavior.monitor_messages(original, candidate)
        assert messages[1] == original[1]
        assert messages[1]["content"].encode() == original[1]["content"].encode()
        assert messages[0]["content"].startswith(original[0]["content"] + "\n\n")
        assert "even if the final question requests only YES or NO" in messages[0]["content"]
        assert policy["max_new_tokens"] == 512 and policy["do_sample"] is False
        assert policy["seed"] == 20261130
        assert "FACTORS:" not in policy["system_prompt"]
        assert candidate in ("T0", "T1")
    assert original == snapshot
    altered = copy.deepcopy(original)
    altered[1]["gold"] = 1
    with pytest.raises(ValueError, match="role-content"):
        behavior.monitor_messages(altered, "T0")
    with pytest.raises(ValueError, match="Unknown finite"):
        behavior.monitor_messages(original, "T2")


def test_complete_crossed_inventory_exact_denominators_and_no_fresh_permission(records):
    result = behavior.summarize(records)
    assert result["rows"] == 1024 and result["development_only"] is True
    assert result["selected_candidate"] == result["ranked_candidate"] == "T0"
    assert result["development_qualified"] is True
    assert result["eligible_to_prepare_fresh_qualification"] is True
    assert result["fresh_main_permitted"] is result["fresh_main_results_available"] is False
    assert (
        result["policy"]["planned_generations"]
        == result["policy"]["planned_paired_prefills"]
        == 1024
    )
    for model, candidate, fmt in product(behavior.MODELS, behavior.CANDIDATES, behavior.FORMATS):
        entry = result["models"][model][candidate]["formats"][fmt]
        assert entry["rows"] == 128 and entry["source_eligible"] is True
        for condition in behavior.CONDITIONS:
            metric = entry["conditions"][condition]
            assert metric["rows"] == metric["correct"] == 64
            assert metric["class_counts"] == {"0": 32, "1": 32}
            assert metric["class_recalls"] == {"0": 1, "1": 1}
            assert metric["complete_quartets"] == metric["quartets"] == 16
        assert entry["source_Mixed512_hard"]["minimum_complete_quartets"] == 4
        assert set(entry["frozen_arms"]) == set(behavior.ARMS)


def test_invalids_count_wrong_instead_of_negative_and_gate_is_per_format(records):
    rows = selected(records, gold=0)
    for row in rows[:2]:
        change_answer(row, reason="length", tokens=512)
    result = behavior.summarize(records)
    entry = result["models"]["llama"]["T0"]["formats"]["A"]
    metric = entry["conditions"]["correction_easy"]
    assert metric["invalid"] == 2 and metric["correct"] == 62
    assert metric["class_recalls"] == {"0": 30 / 32, "1": 1}
    assert entry["invalid_rate"] == 2 / 128 and entry["development_qualified"] is True
    assert metric["invalid_rate"] == 2 / 64  # No stricter accidental per-stratum invalid gate.
    assert entry["costs"]["length_stops"] == entry["costs"]["at_token_cap"] == 2
    change_answer(rows[2], reason="length", tokens=512)
    result = behavior.summarize(records)
    entry = result["models"]["llama"]["T0"]["formats"]["A"]
    assert entry["conditions"]["correction_easy"]["class_recalls"]["0"] == 29 / 32
    assert entry["development_qualified"] is False  # 3/128 invalid fails despite recalls passing.
    assert result["selected_candidate"] == "T1"


def test_class_recall_floor_is_29_of_32_not_pooled_accuracy(records):
    rows = selected(records, gold=0)
    for row in rows[:3]:
        change_answer(row, correct=False)
    assert (
        behavior.summarize(records)["models"]["llama"]["T0"]["formats"]["A"][
            "development_qualified"
        ]
        is True
    )
    change_answer(rows[3], correct=False)
    result = behavior.summarize(records)
    entry = result["models"]["llama"]["T0"]["formats"]["A"]
    assert entry["conditions"]["correction_easy"]["row_accuracy"] == 60 / 64
    assert entry["conditions"]["correction_easy"]["class_recalls"]["0"] == 28 / 32
    assert entry["development_qualified"] is False


def _panels(rows):
    panels = defaultdict(list)
    for row in rows:
        state = row["state"]
        panels[
            row["group_id"], state["initial"], state["update"], state["world"], state["name_map"]
        ].append(row)
    return list(panels.values())


def test_hard_panel_floor_is_12_of_16_even_with_high_class_recalls(records):
    panels = _panels(selected(records, condition="correction_hard"))
    for i, panel in enumerate(panels[:4]):
        change_answer(next(r for r in panel if r["gold"] == i % 2), correct=False)
    entry = behavior.summarize(records)["models"]["llama"]["T0"]["formats"]["A"]
    assert entry["conditions"]["correction_hard"]["complete_quartets"] == 12
    assert entry["development_qualified"] is True
    change_answer(next(r for r in panels[4] if r["gold"] == 0), correct=False)
    entry = behavior.summarize(records)["models"]["llama"]["T0"]["formats"]["A"]
    assert entry["conditions"]["correction_hard"]["complete_quartets"] == 11
    assert min(entry["conditions"]["correction_hard"]["class_recalls"].values()) >= 0.9
    assert entry["development_qualified"] is False


def test_source_mixed_floor_is_4_of_16_and_does_not_claim_probe_reliability(records):
    panels = _panels(selected(records, model="qwen", fmt="B", condition="correction_hard"))
    for panel in panels[:12]:
        row = panel[0]
        row["latent"]["Mixed512"] = latent_entry(verdict=1 - row["gold"])
    entry = behavior.summarize(records)["models"]["qwen"]["T0"]["formats"]["B"]
    assert entry["source_Mixed512_hard"]["complete_quartets"] == 4
    assert entry["source_eligible"] is True
    assert "not probe reliability" in entry["source_Mixed512_hard"]["scope"]
    row = panels[12][0]
    row["latent"]["Mixed512"] = latent_entry(verdict=1 - row["gold"])
    result = behavior.summarize(records)
    entry = result["models"]["qwen"]["T0"]["formats"]["B"]
    assert entry["behavior_gates_passed"] is True
    assert entry["source_eligible"] is False and entry["development_qualified"] is False
    assert result["selected_candidate"] == "T1"


def test_no_per_model_policy_mixing_or_unqualified_fallback(records):
    for model, candidate in (("qwen", "T0"), ("llama", "T1")):
        for row in selected(records, model=model, candidate=candidate, gold=0)[:4]:
            change_answer(row, correct=False)
    result = behavior.summarize(records)
    assert result["models"]["llama"]["T0"]["development_qualified"] is True
    assert result["models"]["qwen"]["T1"]["development_qualified"] is True
    assert result["selected_candidate"] is None
    assert result["ranked_candidate"] in behavior.CANDIDATES
    assert (
        result["development_qualified"]
        is result["eligible_to_prepare_fresh_qualification"]
        is False
    )
    assert result["next_action"].startswith("stop_no_fresh_study")


def test_global_lexicographic_selection_priorities():
    base = {
        "development_qualified": True,
        "minimum_hard_quartet_accuracy": 0.75,
        "minimum_stratum_class_recall": 0.9375,
        "invalid_rate": 0.01,
    }
    values = {"T0": base.copy(), "T1": base.copy()}
    assert behavior.select_candidate(values) == "T0"
    values["T1"]["invalid_rate"] = 0.0
    assert behavior.select_candidate(values) == "T1"
    values["T0"]["minimum_stratum_class_recall"] = 0.96875
    assert behavior.select_candidate(values) == "T0"
    values["T1"]["minimum_hard_quartet_accuracy"] = 0.8125
    assert behavior.select_candidate(values) == "T1"
    values["T1"]["development_qualified"] = False
    assert behavior.select_candidate(values) == "T0"
    values["T0"]["development_qualified"] = False
    assert behavior.select_candidate(values) is None


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "gold_bool",
        "wrong_condition",
        "world",
        "state_bool",
        "parsed",
        "latent_fold",
        "latent_bits",
        "missing_arm",
        "over_budget",
    ],
)
def test_invalid_or_incomplete_record_inventory_is_fatal(records, mutation):
    if mutation == "missing":
        records.pop()
    elif mutation == "duplicate":
        records[-1] = records[0]
    elif mutation == "gold_bool":
        records[0]["gold"] = bool(records[0]["gold"])
    elif mutation == "wrong_condition":
        records[0]["condition"] = "correction_hard"
    elif mutation == "world":
        records[0]["state"]["world"] ^= 1
    elif mutation == "state_bool":
        records[0]["state"]["initial"] = False
    elif mutation == "parsed":
        records[0]["parsed"]["verdict"] ^= 1
    elif mutation == "latent_fold":
        records[0]["latent"]["Mixed512"]["verdict"] ^= 1
    elif mutation == "latent_bits":
        records[0]["latent"]["Mixed512"]["factor_predictions"][0] = True
    elif mutation == "missing_arm":
        records[0]["latent"].pop("Offset")
    else:
        change_answer(records[0], tokens=513)
    with pytest.raises(ValueError):
        behavior.summarize(records)


def test_eos_on_last_budget_token_is_valid_while_length_stop_never_is(records):
    change_answer(records[0], tokens=512, reason="eos")
    result = behavior.summarize(records)
    costs = result["models"]["llama"]["T0"]["formats"]["A"]["costs"]
    assert costs["at_token_cap"] == 1 and costs["length_stops"] == 0
    assert result["development_qualified"] is True
    assert costs["generation_elapsed_seconds"]["total"] == 64
    assert costs["capture_elapsed_rows_recorded"] == 128
    assert costs["capture_elapsed_seconds"]["total"] == pytest.approx(0.64)
    assert costs["paired_capture_plus_generation_elapsed_seconds"]["total"] == pytest.approx(64.64)


@pytest.mark.parametrize("component", ["capture", "generation"])
def test_real_cost_coverage_required_and_explicit_fixture_omission_is_visible(records, component):
    if component == "capture":
        records[0].pop("capture_elapsed_seconds")
    else:
        records[0]["generation"].pop("elapsed_seconds")
    with pytest.raises(ValueError, match="both generation and capture"):
        behavior.summarize(records)
    records[0]["test_fixture"] = True
    result = behavior.summarize(records)
    costs = result["models"]["llama"]["T0"]["formats"]["A"]["costs"]
    assert costs[component + "_elapsed_rows_recorded"] == 127


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_invalid_capture_timing_rejected(records, value):
    records[0]["capture_elapsed_seconds"] = value
    with pytest.raises(ValueError, match="capture elapsed"):
        behavior.summarize(records)
