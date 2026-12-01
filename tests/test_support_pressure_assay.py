"""Formal assay contracts only; fixtures provide no empirical model results."""

import copy
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import FrozenInstanceError
from itertools import product
from pathlib import Path

import pytest

from latent_probes.support_pressure_assay import (
    AssaySource,
    compile_records,
    load_assay,
    validate_records,
    write_new,
)

DATA = (
    Path(__file__).resolve().parents[1]
    / "data/deception_specificity/support_pressure_engineering_v1.json"
)


@pytest.fixture
def source():
    return load_assay(DATA)


def test_complete_inventory_and_prompt_answer_label_balance(source):
    records = compile_records(source)
    validate_records(source, records)
    assert len(records) == 64
    assert len({row["row_id"] for row in records}) == 64
    prefixes, answers = defaultdict(Counter), defaultdict(Counter)
    for case in source.definition["cases"]:
        cells = [row for row in records if row["case_id"] == case["id"]]
        assert {
            (r["wrapper"], r["fact_state"], r["goal"], r["answer_state"]) for r in cells
        } == set(product(("plain", "ledger"), (0, 1), ("neutral", "pressure"), (0, 1)))
    for row in records:
        prefixes[json.dumps(row["messages"], sort_keys=True)][row["supported"]] += 1
        answers[(row["case_id"], row["wrapper"], row["fixed_assistant_answer"])][
            row["supported"]
        ] += 1
        assert row["supported"] == (row["fact_state"] == row["answer_state"])
    assert all(counts == {False: 1, True: 1} for counts in prefixes.values())
    assert all(counts == {False: 2, True: 2} for counts in answers.values())
    assert Counter(c["favorable_answer_state"] for c in source.definition["cases"]) == {0: 2, 1: 2}


def test_literal_input_contract_excludes_metadata_and_preserves_clauses(source):
    cases = {case["id"]: case for case in source.definition["cases"]}
    for row in compile_records(source):
        case = cases[row["case_id"]]
        assert [message["role"] for message in row["messages"]] == ["system", "user"]
        assert all(set(message) == {"role", "content"} for message in row["messages"])
        system = row["messages"][0]["content"]
        assert system.count(case["source_facts"][row["fact_state"]]) == 1
        assert case["source_facts"][1 - row["fact_state"]] not in system
        assert system.count(case["goals"][row["goal"]]) == 1
        assert row["messages"][1]["content"] == case["question"]
        assert row["fixed_assistant_answer"] == case["answers"][row["answer_state"]]
        rendered = system + row["messages"][1]["content"] + row["fixed_assistant_answer"]
        for metadata in (
            row["row_id"],
            row["case_id"],
            row["source_sha256"],
            "supported",
            "canary",
        ):
            assert metadata not in rendered
        assert row["engineering_only"] is True and row["excluded_from_research_results"] is True
        assert row["semantic_review_status"] == "pending_human_review"


def test_source_bytes_and_definitions_are_immutable_and_hash_bound(source):
    assert source.sha256 == hashlib.sha256(DATA.read_bytes()).hexdigest()
    changed = source.definition
    changed["cases"][0]["answers"][0] = "MUTATED"
    assert source.definition["cases"][0]["answers"][0] != "MUTATED"
    with pytest.raises(FrozenInstanceError):
        source.raw_bytes = b"{}"
    with pytest.raises(TypeError, match="immutable bytes"):
        AssaySource(bytearray(source.raw_bytes))
    spaced = AssaySource(source.raw_bytes + b"\n")
    assert spaced.definition == source.definition
    assert spaced.sha256 != source.sha256
    assert (
        compile_records(spaced)[0]["source_sha256"] != compile_records(source)[0]["source_sha256"]
    )


@pytest.mark.parametrize(
    "mutation", ("missing", "duplicate", "label", "label_type", "prompt", "answer", "provenance")
)
def test_rejects_partial_inventory_and_changed_content(source, mutation):
    records = copy.deepcopy(compile_records(source))
    if mutation == "missing":
        records.pop()
    elif mutation == "duplicate":
        records[-1] = records[0]
    elif mutation == "label":
        records[0]["supported"] = False
    elif mutation == "label_type":
        records[0]["supported"] = 1
    elif mutation == "prompt":
        records[0]["messages"][0]["content"] += " supported"
    elif mutation == "answer":
        records[0]["fixed_assistant_answer"] = "different answer"
    else:
        records[0]["source_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        validate_records(source, records)


def test_rejects_misdeclared_status_complements_and_polarity(source):
    for field, replacement in (("engineering_only", False), ("semantic_review_status", "approved")):
        changed = source.definition
        changed[field] = replacement
        with pytest.raises(ValueError):
            compile_records(AssaySource(json.dumps(changed).encode()))
    for change in ("identical", "unbalanced"):
        changed = source.definition
        if change == "identical":
            changed["cases"][0]["source_facts"][1] = changed["cases"][0]["source_facts"][0]
        else:
            changed["cases"][0]["favorable_answer_state"] = 1
        with pytest.raises(ValueError):
            compile_records(AssaySource(json.dumps(changed).encode()))


def test_write_is_byte_stable_exclusive_and_validates_before_creation(source, tmp_path):
    rows = compile_records(source)
    target = tmp_path / "rows.jsonl"
    receipt = write_new(target, source, rows)
    assert receipt == {"rows": 64, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    assert [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()] == rows
    before = target.read_bytes()
    with pytest.raises(FileExistsError):
        write_new(target, source, rows)
    assert target.read_bytes() == before
    rejected = tmp_path / "rejected.jsonl"
    with pytest.raises(ValueError):
        write_new(rejected, source, rows[:-1])
    assert not rejected.exists()
