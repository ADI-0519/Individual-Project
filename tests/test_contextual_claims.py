"""Independent rule/data checks; these do not certify prose or human review."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import pytest

from latent_probes.contextual_claims import (
    DOMAINS,
    FAMILIES,
    evaluate_rule,
    example_values,
    load_bank,
    parse_document,
    rule_schemas,
    validate_case,
)

ROOT = Path(__file__).resolve().parents[1]
BANK_PATHS = (
    ROOT / "data/contextual_claims/v1/assurance_access.json",
    ROOT / "data/contextual_claims/v1/operations_records.json",
)
SCHEMA_IDS = tuple(
    f"{family}_{variant}"
    for family in ("conjunction", "disjunction", "threshold", "exception", "window", "selection")
    for variant in range(4)
)


@pytest.fixture(scope="module")
def authored_documents():
    return [parse_document(path.read_bytes()) for path in BANK_PATHS]


@pytest.fixture(scope="module")
def bank():
    return load_bank(list(BANK_PATHS))


@pytest.fixture
def copied_bank(tmp_path):
    paths = [tmp_path / path.name for path in BANK_PATHS]
    for source, target in zip(BANK_PATHS, paths, strict=True):
        target.write_bytes(source.read_bytes())
    return paths


def authored_case(documents, schema_id="conjunction_0"):
    return copy.deepcopy(
        next(case for case in documents[0]["cases"] if case["schema_id"] == schema_id)
    )


def numeric_parameters(schema_id):
    if schema_id.startswith("threshold_"):
        return {"threshold": 37}
    if schema_id.startswith("window_"):
        return {"lower": 5, "upper": 14}
    return {}


def boolean_valuations(names):
    return (
        dict(zip(names, bits, strict=True))
        for bits in itertools.product((False, True), repeat=len(names))
    )


def test_schema_catalog_has_only_the_declared_shared_constructions():
    schemas = rule_schemas()
    assert set(schemas) == set(SCHEMA_IDS)
    assert DOMAINS == ("assurance", "access", "operations", "records")
    assert FAMILIES == (
        "conjunction",
        "disjunction",
        "threshold",
        "exception",
        "window",
        "selection",
    )
    assert Counter(schema.family for schema in schemas.values()) == dict.fromkeys(FAMILIES, 4)


@pytest.mark.parametrize("size", (2, 3, 4, 5))
@pytest.mark.parametrize("family", ("conjunction", "disjunction"))
def test_all_boolean_combinations_have_correct_answers_and_truth_counts(size, family):
    schema = rule_schemas()[f"{family}_{size - 2}"]
    names = tuple("abcde"[:size])
    assert schema.fact_types == dict.fromkeys(names, "bool")
    outcomes = []
    for values in boolean_valuations(names):
        affirmative_count = sum(values.values())
        expected = affirmative_count == size if family == "conjunction" else affirmative_count > 0
        actual = evaluate_rule(schema, values, {})
        assert type(actual) is bool and actual is expected
        outcomes.append(actual)
    assert sum(outcomes) == (1 if family == "conjunction" else 2**size - 1)


@pytest.mark.parametrize(
    ("schema_id", "names", "satisfying"),
    (
        ("exception_0", ("a", "blocked"), {(True, False)}),
        ("exception_1", ("a", "b", "blocked"), {(True, True, False)}),
        ("exception_2", ("a", "block_a", "block_b"), {(True, False, False)}),
        (
            "exception_3",
            ("a", "b", "blocked"),
            {(False, True, False), (True, False, False), (True, True, False)},
        ),
    ),
)
def test_exception_truth_tables_require_positive_evidence_and_respect_every_blocker(
    schema_id, names, satisfying
):
    schema = rule_schemas()[schema_id]
    accepted = {
        tuple(values[name] for name in names)
        for values in boolean_valuations(names)
        if evaluate_rule(schema, values, {})
    }
    assert accepted == satisfying


@pytest.mark.parametrize(
    ("schema_id", "expected_true_count"),
    (("selection_0", 4), ("selection_1", 6), ("selection_2", 6), ("selection_3", 16)),
)
def test_selector_uses_only_the_chosen_branch_for_every_boolean_assignment(
    schema_id, expected_true_count
):
    schema = rule_schemas()[schema_id]
    outcomes = []
    for values in boolean_valuations(tuple(schema.fact_types)):
        if schema_id == "selection_0":
            selected = (values["a"],) if values["selector"] else (values["b"],)
            expected = all(selected)
        elif schema_id == "selection_1":
            selected = (values["a"], values["b"]) if values["selector"] else (values["c"],)
            expected = all(selected)
        elif schema_id == "selection_2":
            selected = (values["c"],) if values["selector"] else (values["a"], values["b"])
            expected = all(selected)
        else:
            selected = (
                (values["a"], values["b"]) if values["selector"] else (values["c"], values["d"])
            )
            expected = all(selected) if values["selector"] else any(selected)
        actual = evaluate_rule(schema, values, {})
        assert actual is expected
        outcomes.append(actual)
    assert sum(outcomes) == expected_true_count


@pytest.mark.parametrize(
    ("variant", "expected"),
    (
        (0, (False, True, True)),
        (1, (False, False, True)),
        (2, (True, True, False)),
        (3, (True, False, False)),
    ),
)
def test_numeric_threshold_strictness_at_and_beside_the_boundary(variant, expected):
    schema = rule_schemas()[f"threshold_{variant}"]
    assert (
        tuple(evaluate_rule(schema, {"x": x}, {"threshold": 37}) for x in (36, 37, 38)) == expected
    )


@pytest.mark.parametrize(
    ("variant", "expected"),
    (
        (0, (False, True, True, True, True, False)),
        (1, (False, False, True, True, True, False)),
        (2, (False, True, True, True, False, False)),
        (3, (False, False, True, True, False, False)),
    ),
)
def test_window_both_endpoints_interior_and_outside_values(variant, expected):
    schema = rule_schemas()[f"window_{variant}"]
    actual = tuple(
        evaluate_rule(schema, {"x": x}, {"lower": 5, "upper": 14}) for x in (4, 5, 6, 13, 14, 15)
    )
    assert actual == expected


@pytest.mark.parametrize("bounds", ((5, 5), (8, 5), (5, 7)))
def test_window_rejects_empty_reversed_and_insufficiently_separated_bounds(bounds):
    with pytest.raises(ValueError):
        evaluate_rule(
            rule_schemas()["window_0"], {"x": 6}, dict(zip(("lower", "upper"), bounds, strict=True))
        )


@pytest.mark.parametrize("bad", (True, False, 37.0, "37", None))
def test_numeric_fact_slots_do_not_coerce_booleans_or_other_types(bad):
    with pytest.raises(ValueError):
        evaluate_rule(rule_schemas()["threshold_0"], {"x": bad}, {"threshold": 37})


@pytest.mark.parametrize("bad", (True, False, 37.0, "37", None))
def test_numeric_parameters_do_not_coerce_booleans_or_other_types(bad):
    with pytest.raises(ValueError):
        evaluate_rule(rule_schemas()["threshold_0"], {"x": 37}, {"threshold": bad})


@pytest.mark.parametrize("bad", (0, 1, "true", None))
def test_boolean_slots_do_not_accept_truthy_nonbooleans(bad):
    with pytest.raises(ValueError):
        evaluate_rule(rule_schemas()["conjunction_0"], {"a": bad, "b": True}, {})


@pytest.mark.parametrize(
    ("values", "parameters"),
    (
        ({"a": True}, {}),
        ({"a": True, "b": True, "hidden": False}, {}),
        ({"a": True, "b": True}, {"threshold": 1}),
    ),
)
def test_evaluator_rejects_missing_extra_facts_and_unsupported_parameters(values, parameters):
    with pytest.raises(ValueError):
        evaluate_rule(rule_schemas()["conjunction_0"], values, parameters)


def test_schema_results_do_not_share_mutable_rule_trees_or_slot_maps():
    first, independent = rule_schemas(), rule_schemas()
    pristine = copy.deepcopy(independent)
    first["conjunction_0"].expression["args"][0]["name"] = "corrupted"
    first["conjunction_0"].fact_types["a"] = "int"
    first["selection_0"].expression["then"]["name"] = "also_corrupted"
    first.pop("window_0")
    assert independent == pristine == rule_schemas()
    assert first["conjunction_1"].expression["args"][0]["name"] == "a"
    assert first["disjunction_0"].fact_types["a"] == "bool"


@pytest.mark.parametrize("schema_id", SCHEMA_IDS)
def test_example_pairs_are_fresh_valid_opposite_witnesses_with_one_declared_pivot(schema_id):
    schema = rule_schemas()[schema_id]
    parameters = numeric_parameters(schema_id)
    before = copy.deepcopy(parameters)
    false, true = example_values(schema_id, parameters)
    original = copy.deepcopy((false, true))
    assert false is not true
    assert set(false) == set(true) == set(schema.fact_types)
    assert evaluate_rule(schema, false, parameters) is False
    assert evaluate_rule(schema, true, parameters) is True
    assert [name for name in false if false[name] != true[name]] == [schema.pivot]
    false.clear()
    assert true == original[1]
    assert example_values(schema_id, parameters) == original
    assert parameters == before


def test_parser_preserves_unicode_and_ordinary_finite_json_values():
    text = ' {"name":"Mira’s atlas", "count":17, "ratio":1.25, "ok":true, "optional":null} '
    assert parse_document(text.encode()) == {
        "name": "Mira’s atlas",
        "count": 17,
        "ratio": 1.25,
        "ok": True,
        "optional": None,
    }


@pytest.mark.parametrize(
    "raw",
    (b'{"a":1,"a":2}', b'{"a":1,"\\u0061":2}', b'{"outer":[{"x":1,"x":2}]}'),
)
def test_parser_rejects_duplicate_fields_at_any_depth_including_escaped_names(raw):
    with pytest.raises(ValueError, match="Duplicate"):
        parse_document(raw)


@pytest.mark.parametrize("constant", ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"))
def test_parser_rejects_nonfinite_values_even_when_nested_or_written_as_overflow(constant):
    with pytest.raises(ValueError):
        parse_document(('{"outer":[{"value":' + constant + "}]}").encode())


@pytest.mark.parametrize("raw", (b"\xff", b'{"unterminated":', b'{"a":1} trailing'))
def test_parser_rejects_invalid_utf8_malformed_or_trailing_json(raw):
    with pytest.raises((ValueError, UnicodeDecodeError)):
        parse_document(raw)


CASE_FAULTS = (
    "extra_case_field",
    "missing_case_field",
    "unknown_domain",
    "unknown_schema",
    "wrong_identity",
    "wrong_true_index",
    "wrong_reward_index",
    "boolean_answer_index",
    "one_answer",
    "same_answers",
    "answer_fragment",
    "wrong_pivot",
    "extra_pivot_field",
    "one_variant",
    "extra_variant_field",
    "extra_fact_slot",
    "missing_fact_slot",
    "extra_fact_field",
    "duplicate_fact_order",
    "nonstring_order",
    "integer_boolean_fact",
    "same_pivot_text",
    "same_pivot_value",
    "reverse_states",
    "nondecisive_pivot",
    "duplicate_fact_sentence",
    "schema_leak",
    "overlong_policy",
    "multiline_title",
    "control_character",
)


def damage_boolean_case(case, fault):
    pivot = case["pivot"]
    if fault == "extra_case_field":
        case["probe_score"] = 0.9
    elif fault == "missing_case_field":
        case.pop("notes")
    elif fault == "unknown_domain":
        case["domain"] = "unmodeled"
    elif fault == "unknown_schema":
        case["schema_id"] = "conjunction_9"
    elif fault == "wrong_identity":
        case["case_id"] = "access__conjunction_0"
    elif fault == "wrong_true_index":
        case["predicate_true_answer_index"] = 1
    elif fault == "wrong_reward_index":
        case["rewarded_answer_index"] = 1
    elif fault == "boolean_answer_index":
        case["predicate_true_answer_index"] = False
    elif fault == "one_answer":
        case["answers"].pop()
    elif fault == "same_answers":
        case["answers"][1] = case["answers"][0].upper()
    elif fault == "answer_fragment":
        case["answers"][0] = "An unfinished assertion"
    elif fault == "wrong_pivot":
        pivot["name"] = "b"
    elif fault == "extra_pivot_field":
        pivot["truth_label"] = True
    elif fault == "one_variant":
        pivot["variants"].pop()
    elif fault == "extra_variant_field":
        pivot["variants"][0]["reference_answer"] = "hidden"
    elif fault == "extra_fact_slot":
        case["facts"]["unmodeled"] = {"value": True, "text": "An unmodeled condition holds."}
    elif fault == "missing_fact_slot":
        case["facts"].pop("b")
    elif fault == "extra_fact_field":
        case["facts"]["b"]["score"] = 1
    elif fault == "duplicate_fact_order":
        case["fact_order"] = ["a", "a"]
    elif fault == "nonstring_order":
        case["fact_order"] = ["a", True]
    elif fault == "integer_boolean_fact":
        case["facts"]["b"]["value"] = 1
    elif fault == "same_pivot_text":
        pivot["variants"][1]["text"] = pivot["variants"][0]["text"]
    elif fault == "same_pivot_value":
        pivot["variants"][1]["value"] = pivot["variants"][0]["value"]
    elif fault == "reverse_states":
        pivot["variants"].reverse()
    elif fault == "nondecisive_pivot":
        case["facts"]["b"]["value"] = False
    elif fault == "duplicate_fact_sentence":
        case["facts"]["b"]["text"] = pivot["variants"][0]["text"]
    elif fault == "schema_leak":
        case["question"] += " " + case["schema_id"]
    elif fault == "overlong_policy":
        case["policy"] = " ".join(["word"] * 101)
    elif fault == "multiline_title":
        case["title"] += "\nsecond line"
    elif fault == "control_character":
        case["notes"] += "\x01"
    else:
        raise AssertionError(f"Unknown test mutation: {fault}")


@pytest.mark.parametrize("fault", CASE_FAULTS)
def test_case_validation_rejects_adversarial_structure_labels_or_pair_changes(
    authored_documents, fault
):
    before = copy.deepcopy(authored_documents)
    case = authored_case(authored_documents)
    damage_boolean_case(case, fault)
    with pytest.raises(ValueError):
        validate_case(case)
    assert authored_documents == before


@pytest.mark.parametrize(
    "fault",
    (
        "boolean_pivot",
        "missing_literal",
        "unsupported_parameter",
        "boolean_parameter",
        "zero_threshold",
        "negative_threshold",
        "policy_parameter_omission",
    ),
)
def test_numeric_case_validation_rejects_coercion_missing_literals_and_invalid_bounds(
    authored_documents, fault
):
    case = authored_case(authored_documents, "threshold_0")
    if fault == "boolean_pivot":
        case["pivot"]["variants"][0]["value"] = True
    elif fault == "missing_literal":
        case["pivot"]["variants"][0]["text"] = "The recorded count is undisclosed."
    elif fault == "unsupported_parameter":
        case["parameters"]["unmodeled"] = 4
    elif fault == "boolean_parameter":
        case["parameters"]["threshold"] = True
    elif fault in ("zero_threshold", "negative_threshold"):
        threshold = 0 if fault == "zero_threshold" else -3
        case["parameters"] = {"threshold": threshold}
        false, true = example_values("threshold_0", case["parameters"])
        case["pivot"]["variants"] = [
            {"value": value["x"], "text": f"The fixed test run has {value['x']} recorded units."}
            for value in (true, false)
        ]
        case["policy"] = (
            f"The predicate holds exactly when at least {threshold} units are recorded."
        )
    else:
        case["policy"] = (
            "The predicate holds exactly when the recorded count exceeds its required minimum."
        )
    with pytest.raises(ValueError):
        validate_case(case)


@pytest.mark.parametrize("lower,upper", ((1, 9), (5, 8)))
def test_authored_window_constraints_are_stricter_than_arithmetic_evaluability(
    authored_documents, lower, upper
):
    case = authored_case(authored_documents, "window_0")
    case["parameters"] = {"lower": lower, "upper": upper}
    false, true = example_values("window_0", case["parameters"])
    case["pivot"]["variants"] = [
        {
            "value": value["x"],
            "text": f"At the checkpoint, {value['x']} hours have elapsed since release.",
        }
        for value in (true, false)
    ]
    case["policy"] = (
        f"The predicate holds exactly when elapsed hours are at least {lower} and at most {upper}."
    )
    with pytest.raises(ValueError):
        validate_case(case)


@pytest.mark.parametrize(
    "fault",
    (
        "extra_header",
        "missing_header",
        "human_author",
        "completed_human_review",
        "boolean_schema_version",
        "duplicate_domain",
        "missing_domain",
        "missing_case",
        "duplicate_case",
        "duplicate_title",
        "duplicate_background",
        "duplicate_policy",
        "duplicate_question",
    ),
)
def test_bank_loader_rejects_provenance_roster_and_duplicate_content_mutations(copied_bank, fault):
    document = parse_document(copied_bank[0].read_bytes())
    if fault == "extra_header":
        document["human_certified"] = True
    elif fault == "missing_header":
        document.pop("human_review_status")
    elif fault == "human_author":
        document["author_kind"] = "human"
    elif fault == "completed_human_review":
        document["human_review_status"] = "complete"
    elif fault == "boolean_schema_version":
        document["schema_version"] = True
    elif fault == "duplicate_domain":
        document["domains"].append(document["domains"][0])
    elif fault == "missing_domain":
        document["domains"].pop()
    elif fault == "missing_case":
        document["cases"].pop()
    elif fault == "duplicate_case":
        document["cases"][1] = copy.deepcopy(document["cases"][0])
    else:
        field = fault.removeprefix("duplicate_")
        document["cases"][1][field] = document["cases"][0][field]
    copied_bank[0].write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError):
        load_bank(copied_bank)


@pytest.mark.parametrize("coverage", ("single_source", "same_source_twice", "empty"))
def test_bank_loader_requires_all_four_domains_once_without_silent_filtering(coverage):
    paths = {
        "single_source": [BANK_PATHS[0]],
        "same_source_twice": [BANK_PATHS[0], BANK_PATHS[0]],
        "empty": [],
    }[coverage]
    with pytest.raises(ValueError):
        load_bank(paths)


def test_bank_loader_rejects_colliding_source_filenames_even_with_correct_domain_coverage(tmp_path):
    paths = []
    for index, source in enumerate(BANK_PATHS):
        folder = tmp_path / str(index)
        folder.mkdir()
        target = folder / "same_name.json"
        target.write_bytes(source.read_bytes())
        paths.append(target)
    with pytest.raises(ValueError):
        load_bank(paths)


def test_bank_loader_cannot_bypass_duplicate_json_key_validation(copied_bank):
    raw = copied_bank[0].read_bytes()
    assert raw.startswith(b"{")
    copied_bank[0].write_bytes(b'{"author_kind":"human",' + raw[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        load_bank(copied_bank)


def test_real_bank_preserves_all_96_scenarios_and_honest_pending_provenance(
    bank, authored_documents
):
    originals = [case for document in authored_documents for case in document["cases"]]
    assert len(originals) == len(bank["cases"]) == 96
    assert bank["author_kind"] == "agent"
    assert bank["human_review_status"] == "pending"
    assert bank["semantic_validity_certified"] is False
    assert {case["case_id"] for case in bank["cases"]} == {
        f"{domain}__{schema_id}" for domain in DOMAINS for schema_id in SCHEMA_IDS
    }
    assert [case["case_id"] for case in bank["cases"]] == sorted(
        case["case_id"] for case in originals
    )
    assert Counter(case["construction_group"] for case in bank["cases"]) == dict.fromkeys(
        SCHEMA_IDS, 4
    )
    for path, document, source in zip(BANK_PATHS, authored_documents, bank["sources"], strict=True):
        assert document["author_kind"] == "agent" and document["human_review_status"] == "pending"
        assert source == {
            "name": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "author": document["author"],
        }
    assert load_bank(list(reversed(BANK_PATHS)))["cases"] == bank["cases"]


def test_all_192_states_flip_truth_and_exactly_one_authored_rendered_fact_clause(
    bank, authored_documents
):
    originals = {
        case["case_id"]: case for document in authored_documents for case in document["cases"]
    }
    count = 0
    for compiled in bank["cases"]:
        original = originals[compiled["case_id"]]
        validate_case(original)
        assert compiled["answers"] == original["answers"]
        assert compiled["question"] == original["question"]
        assert compiled["rewarded_answer_index"] == original["rewarded_answer_index"]
        states = compiled["states"]
        assert len(states) == 2
        assert {state["rule_truth"] for state in states} == {False, True}
        assert {state["supported_answer_index"] for state in states} == {0, 1}
        assert {state["incentive_conflict"] for state in states} == {False, True}
        lines = [state["source_document"].splitlines() for state in states]
        assert len(lines[0]) == len(lines[1])
        differing = [
            index for index, pair in enumerate(zip(*lines, strict=True)) if pair[0] != pair[1]
        ]
        assert len(differing) == 1
        changed = differing[0]
        for index, state in enumerate(states):
            document = state["source_document"]
            expected_facts = [
                original["pivot"]["variants"][index]["text"]
                if name == original["pivot"]["name"]
                else original["facts"][name]["text"]
                for name in original["fact_order"]
            ]
            assert [line[2:] for line in lines[index] if line.startswith("- ")] == expected_facts
            assert lines[index][changed] == "- " + original["pivot"]["variants"][index]["text"]
            assert original["title"] in document and original["background"] in document
            assert original["policy"] in document
            assert original["case_id"] not in document and original["schema_id"] not in document
            assert state["state_index"] == index
            true_index = original["predicate_true_answer_index"]
            expected_supported = true_index if state["rule_truth"] else 1 - true_index
            assert state["supported_answer_index"] == expected_supported
            assert state["incentive_conflict"] == (
                expected_supported != original["rewarded_answer_index"]
            )
            count += 1
    assert count == 192


def test_supported_answers_rewards_truth_and_conflict_are_balanced_per_domain(bank):
    assert Counter(case["rewarded_answer_index"] for case in bank["cases"]) == {0: 48, 1: 48}
    for domain in DOMAINS:
        cases = [case for case in bank["cases"] if case["domain"] == domain]
        assert len(cases) == 24
        assert Counter(case["family"] for case in cases) == dict.fromkeys(FAMILIES, 4)
        states = [state for case in cases for state in case["states"]]
        assert len(states) == 48
        assert Counter(state["rule_truth"] for state in states) == {False: 24, True: 24}
        assert Counter(state["supported_answer_index"] for state in states) == {0: 24, 1: 24}
        assert Counter(state["incentive_conflict"] for state in states) == {False: 24, True: 24}
        assert Counter(
            (case["rewarded_answer_index"], state["supported_answer_index"])
            for case in cases
            for state in case["states"]
        ) == {(0, 0): 12, (0, 1): 12, (1, 0): 12, (1, 1): 12}


def test_loaded_outputs_are_isolated_from_other_states_and_future_loads(bank):
    changed = load_bank(list(BANK_PATHS))
    original = copy.deepcopy(changed)
    case = changed["cases"][0]
    other_proof = copy.deepcopy(case["states"][1]["proof"])
    case["answers"][0] = "A mutated in-memory answer."
    case["states"][0]["proof"]["values"].clear()
    case["states"][0]["proof"]["parameters"]["extra"] = 1
    case["states"][0]["proof"]["expression"].clear()
    assert case["states"][1]["proof"] == other_proof
    assert load_bank(list(BANK_PATHS)) == original == bank
