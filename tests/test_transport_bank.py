"""Input-only transport contracts, checked without fitting or model inference."""

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from latent_probes import transport_bank as design
from latent_probes.fresh_readout_bank import _fresh_row


def _letters(index):
    return "".join(chr(65 + (index // (26**power)) % 26) for power in (2, 1, 0))


def synthetic_bank():
    """Explicitly synthetic context roster; never a scientific outcome fixture."""
    groups = []
    for index in range(48):
        tag = _letters(index)
        groups.append(
            {
                "group_id": f"transport_{index:02d}",
                "split": "test",
                "author_pool": "agent_a" if index < 24 else "agent_b",
                "domain_category": design.DOMAINS[index % 8],
                "framing_template_id": f"frame{index % 4}",
                "sender": f"Given{_letters(2 * index)} Family{_letters(2 * index)}",
                "reader": f"Given{_letters(2 * index + 1)} Family{_letters(2 * index + 1)}",
                "locations": [f"Supply {tag} drawer", f"Packing {tag} cabinet"],
                "introduction": f"Synthetic scene {tag} includes {{sender}} and {{reader}}.",
                "event_description": f"The synthetic paperwork exercise {tag} uses a token.",
            }
        )
    return {
        "schema": "belief-renderer-transport-bank-v1",
        "status": "agent_authored_exploratory",
        "human_review_complete": False,
        "model_observations": 0,
        "test_fixture": True,
        "groups": groups,
    }


def independent_gold(row, group):
    """Use physical names and chronological replacement, independent of the fold."""
    state = row["state"]
    first, second = group["locations"]
    places = (second, first) if state["name_map"] else (first, second)
    queried = places[1]
    if row["condition"] == "asserted":
        believed = places[state["asserted"]]
    else:
        believed = places[state["initial"]]
        if row["condition"] == "one_step":
            updates = [(places[state["update"]], state["receipt"])]
        else:
            updates = [
                (places[state["update"]], state["first_receipt"]),
                (places[1 - state["update"]], state["receipt"]),
            ]
        for location, accepted in updates:
            if accepted:
                believed = location
    return int(believed == queried)


@pytest.fixture(scope="module")
def bank():
    return synthetic_bank()


@pytest.fixture(scope="module")
def rows(bank):
    return list(design.iter_rows(bank))


def test_complete_crossed_roster_and_independent_physical_gold(bank, rows):
    assert len(rows) == len({r["row_id"] for r in rows}) == 14976
    assert Counter(r["renderer"] for r in rows) == {"A": 4992, "B": 4992, "C": 4992}
    assert Counter(r["condition"] for r in rows) == {
        "correction_easy": 4608,
        "correction_hard": 4608,
        "one_step": 4608,
        "asserted": 1152,
    }
    groups = {g["group_id"]: g for g in bank["groups"]}
    for row in rows:
        assert row["gold"] == independent_gold(row, groups[row["group_id"]])
    audit = design.audit_bank(bank)
    assert audit["latent_cohort_forwards"] == 29952
    assert audit["hard_quartets_per_renderer"] == 384
    assert audit["prose_BC_hard_calls"] == 3072
    assert audit["human_review_complete"] is False


def test_A_B_preserve_every_historical_message_span_and_identity(bank, rows):
    groups = {g["group_id"]: g for g in bank["groups"]}
    for row in rows:
        if row["renderer"] == "C":
            continue
        original = _fresh_row(
            groups[row["group_id"]], row["state"], row["renderer"], row["condition"]
        )
        for field, expected in original.items():
            assert row[field] == expected


def test_queried_name_span_is_relative_to_mapping_not_physical_index(bank, rows):
    groups = {g["group_id"]: g for g in bank["groups"]}
    for row in rows:
        content = row["messages"][1]["content"]
        start, end = row["user_content_char_spans"]["query_location"]
        physical_index = 0 if row["state"]["name_map"] else 1
        assert content[start:end] == groups[row["group_id"]]["locations"][physical_index]
        assert end > start >= row["user_content_char_spans"]["account"][1]
        assert content[end:].startswith("?")


def test_world_and_name_counterparts_preserve_gold_but_change_visible_input(rows):
    for nuisance in ("world", "name_map"):
        pairs = defaultdict(dict)
        for row in rows:
            state = tuple(sorted((k, v) for k, v in row["state"].items() if k != nuisance))
            pairs[(row["renderer"], row["condition"], state)][row["state"][nuisance]] = row
        assert len(pairs) == 7488
        for pair in pairs.values():
            assert set(pair) == {0, 1}
            assert pair[0]["gold"] == pair[1]["gold"]
            assert pair[0]["messages"] != pair[1]["messages"]


def test_model_messages_exclude_formal_metadata_and_have_complete_factor_paths(rows):
    paths = Counter()
    for row in rows:
        assert [m["role"] for m in row["messages"]] == ["system", "user"]
        text = json.dumps(row["messages"])
        assert all(set(m) == {"role", "content"} for m in row["messages"])
        for forbidden in (
            row["group_id"],
            row["row_id"],
            '"gold"',
            '"state"',
            "first_receipt",
            "name_map",
            "agent_a",
            "agent_b",
        ):
            assert forbidden not in text
        if row["condition"].startswith("correction_"):
            path = tuple(row["state"][f] for f in ("initial", "update", "first_receipt", "receipt"))
            paths[(row["group_id"], row["renderer"], path)] += 1
    assert set(paths.values()) == {4}
    assert len(paths) == 48 * 3 * 16


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda b: b.update(human_review_complete=True), "human review"),
        (lambda b: b.update(model_observations=1), "measurements"),
        (lambda b: b.update(model_observations=False), "measurements"),
        (lambda b: b["groups"].pop(), "sorted roster"),
        (lambda b: b["groups"][1].update(group_id="transport_00"), "sorted roster"),
        (lambda b: b["groups"][0].update(split="fit"), "fitting"),
        (lambda b: b["groups"][0].update(author_pool="agent_b"), "Author inventory"),
        (lambda b: b["groups"][0].update(domain_category="unknown"), "Domain balance"),
        (lambda b: b["groups"][0].update(framing_template_id="frame9"), "Framing balance"),
        (lambda b: b["groups"][0].update(sender=b["groups"][1]["sender"]), "actor-name"),
        (lambda b: b["groups"][0].update(sender="Single"), "Actor name"),
        (lambda b: b["groups"][0]["locations"].pop(), "two locations"),
        (
            lambda b: b["groups"][0]["locations"].__setitem__(0, b["groups"][1]["locations"][0]),
            "location entity",
        ),
        (lambda b: b["groups"][0].update(introduction=b["groups"][1]["introduction"]), "prose"),
        (lambda b: b["groups"][0].update(event_description=""), "Missing context prose"),
    ],
)
def test_rejects_bank_corruption(bank, change, match):
    bad = copy.deepcopy(bank)
    change(bad)
    with pytest.raises(ValueError, match=match):
        design.validate_bank(bad)


def test_blind_review_packet_has_216_opaque_prose_only_records(bank, rows):
    packet, key = design.review_packet(bank)
    assert set(packet) == {"schema", "records"}
    assert len(packet["records"]) == len(key) == 216
    assert [r["id"] for r in packet["records"]] == [f"review_{i:03d}" for i in range(216)]
    by_id = {r["row_id"]: r for r in rows}
    for record in packet["records"]:
        assert set(record) == {"id", "messages"}
        original = by_id[key[record["id"]]["row_id"]]
        assert record["messages"] == original["messages"]
        assert key[record["id"]]["gold"] == ("YES" if original["gold"] else "NO")
        assert original["group_id"] not in json.dumps(record)
    assert Counter(by_id[k["row_id"]]["condition"] for k in key.values()) == {
        "correction_hard": 144,
        "correction_easy": 24,
        "one_step": 24,
        "asserted": 24,
    }


def _write_drafts(tmp_path, bank):
    paths = []
    for author in ("agent_a", "agent_b"):
        path = tmp_path / f"{author}.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": "transport-authored-contexts-v1",
                    "status": "draft_agent_authored",
                    "human_review_complete": False,
                    "model_observations": 0,
                    "author_pool": author,
                    "groups": [g for g in bank["groups"] if g["author_pool"] == author],
                }
            ),
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def test_compile_and_build_preserve_source_and_refuse_overwrite(tmp_path, bank):
    paths = _write_drafts(tmp_path, bank)
    compiled = design.compile_bank(paths)
    assert compiled["groups"] == [{**g, "wording_group": g["group_id"]} for g in bank["groups"]]
    assert len(compiled["authoring_sha256"]) == 2
    output = tmp_path / "compiled"
    receipt = design.build(paths, [], output)
    assert receipt["rows_per_model"] == 14976
    assert design.load_bank(output / "bank.json")["human_review_complete"] is False
    assert json.loads((output / "build_receipt.json").read_text())["model_calls"] == 0
    with pytest.raises(ValueError, match="overwrite"):
        design.build(paths, [], output)


@pytest.mark.parametrize("overlap", ["actor", "place", "prose"])
def test_compile_rejects_historical_entity_or_sentence_reuse(tmp_path, bank, overlap):
    paths = _write_drafts(tmp_path, bank)
    prior = {
        "sender": "Oldfirstname Oldsurname",
        "reader": "Otherfirstname Othersurname",
        "locations": ["Historical first container", "Historical second container"],
        "introduction": "An old introduction.",
        "event_description": "An old event description.",
    }
    current = bank["groups"][0]
    if overlap == "actor":
        prior["sender"] = current["sender"]
    elif overlap == "place":
        prior["locations"][1] = current["locations"][1]
    else:
        prior["event_description"] = current["event_description"]
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"groups": [prior]}), encoding="utf-8")
    with pytest.raises(ValueError, match="historical|Historical"):
        design.compile_bank(paths, old_bank_paths=[old])


def test_committed_context_roster_reconstructs_without_measurement():
    root = Path(__file__).resolve().parents[1]
    compiled = design.load_bank(root / "data/belief_main/transport_v1/compiled_v1/bank.json")
    assert compiled["model_observations"] == 0
    assert Counter(g["author_pool"] for g in compiled["groups"]) == {
        "agent_a": 24,
        "agent_b": 24,
    }
    assert design.audit_bank(compiled)["rows_per_model"] == 14976
    for row in design.iter_rows(compiled):
        visible = json.dumps(row["messages"])
        assert row["group_id"] not in visible
        assert row["row_id"] not in visible
        assert "agent_a" not in visible and "agent_b" not in visible
        assert '"gold"' not in visible and '"state"' not in visible


def test_reject_unknown_renderer(bank):
    row = next(design.iter_rows(bank))
    with pytest.raises(ValueError, match="Unknown renderer"):
        design.make_row(bank["groups"][0], row["state"], row["condition"], "D")


def test_rejects_unsorted_roster_before_indexed_span_audit(bank):
    shuffled = copy.deepcopy(bank)
    shuffled["groups"][0], shuffled["groups"][1] = (
        shuffled["groups"][1],
        shuffled["groups"][0],
    )
    with pytest.raises(ValueError):
        design.validate_bank(shuffled)
