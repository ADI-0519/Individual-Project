"""Fresh contexts crossed under A/B and one withheld archive renderer C.

Inputs only. No measurement, fitting, human-review claim or outcome selection.
A/B use the unchanged historical renderer; C preserves the explicit update rule.
"""

from __future__ import annotations

import copy
import itertools
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .format_adaptation_fit import FACTOR_FIELDS, validate_state
from .fresh_readout_bank import _fresh_row, attach_spans, locations
from .main_study_design import BeliefCase, correction_states
from .storage import atomic_json, canonical_hash, file_sha256, read_json

ROOT = Path(__file__).resolve().parents[2]
DOMAINS = (
    "laboratory",
    "museum",
    "logistics",
    "theatre",
    "conservation",
    "catering",
    "agriculture",
    "sport",
)
RENDERERS = ("A", "B", "C")
SYSTEM_C = (
    "Read the fictional archive as evidence about what each character believes. "
    "Entries may be filed out of chronological order; use their event times. "
    "Distinguish a character's accepted reading record from the reader's actual "
    "private access and from a narrator-only physical fact. Apply the rules stated "
    "in the account. Answer the final attribution question with YES or NO."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_bank(bank):
    require(bank.get("schema") == "belief-renderer-transport-bank-v1", "Wrong transport schema")
    require(bank.get("status") == "agent_authored_exploratory", "Wrong research status")
    require(
        bank.get("human_review_complete") is False
        and type(bank.get("model_observations")) is int
        and bank["model_observations"] == 0,
        "Input bank cannot claim human review or contain measurements",
    )
    groups = bank["groups"]
    require(
        isinstance(groups, list)
        and [g["group_id"] for g in groups] == [f"transport_{i:02d}" for i in range(48)],
        "Contexts must have the exact sorted roster",
    )
    require(
        len(groups) == 48
        and {g["group_id"] for g in groups} == {f"transport_{i:02d}" for i in range(48)},
        "Need exact 48 fresh groups",
    )
    parts, places, intros, events = [], [], [], []
    require(
        Counter(g["author_pool"] for g in groups) == {"agent_a": 24, "agent_b": 24},
        "Author inventory",
    )
    for author in ("agent_a", "agent_b"):
        subset = [g for g in groups if g["author_pool"] == author]
        require(
            Counter(g["domain_category"] for g in subset) == {d: 3 for d in DOMAINS},
            "Domain balance",
        )
        require(
            Counter(g["framing_template_id"] for g in subset) == {f"frame{i}": 6 for i in range(4)},
            "Framing balance",
        )
    for group in groups:
        require(group["split"] == "test", "No new fitting cohort")
        for role in ("sender", "reader"):
            components = group[role].split()
            require(
                len(components) == 2 and all(c.isascii() and c.isalpha() for c in components),
                "Actor name format",
            )
            parts.extend(c.casefold() for c in components)
        require(len(group["locations"]) == 2, "Need two locations")
        for place in group["locations"]:
            require(
                isinstance(place, str) and place.isascii() and 2 <= len(place.split()) <= 4,
                "Location format",
            )
            places.append(place.casefold())
        for field, seen in (("introduction", intros), ("event_description", events)):
            value = group[field]
            require(isinstance(value, str) and bool(value.strip()), "Missing context prose")
            value.format(sender=group["sender"], reader=group["reader"])
            seen.append(value)
    require(len(parts) == len(set(parts)), "Repeated actor-name component")
    require(len(places) == len(set(places)), "Repeated location entity")
    require(
        len(intros) == len(set(intros)) and len(events) == len(set(events)),
        "Repeated context prose",
    )
    return bank


def load_bank(path):
    return validate_bank(read_json(path))


def compile_bank(author_paths, *, old_bank_paths=()):
    require(len(author_paths) == 2, "Exactly two drafting pools")
    groups = []
    for author, path in zip(("agent_a", "agent_b"), author_paths, strict=True):
        authored = read_json(path)
        require(
            authored.get("schema_version") == "transport-authored-contexts-v1"
            and authored.get("status") == "draft_agent_authored"
            and authored.get("human_review_complete") is False
            and authored.get("model_observations") == 0
            and authored.get("author_pool") == author,
            "Wrong authored draft identity",
        )
        for value in authored["groups"]:
            group = copy.deepcopy(value)
            group.update(author_pool=author, wording_group=group["group_id"])
            groups.append(group)
    groups.sort(key=lambda g: g["group_id"])
    bank = validate_bank(
        {
            "schema": "belief-renderer-transport-bank-v1",
            "status": "agent_authored_exploratory",
            "human_review_complete": False,
            "model_observations": 0,
            "groups": groups,
            "authoring_sha256": {str(Path(p)): file_sha256(p) for p in author_paths},
            "scope": "48 new authored contexts, shared formal rules; two drafting agents are not independent human authors",
        }
    )
    fresh_names = {
        v.casefold() for g in groups for role in ("sender", "reader") for v in g[role].split()
    }
    fresh_places = {v.casefold() for g in groups for v in g["locations"]}
    fresh_prose = {g[f] for g in groups for f in ("introduction", "event_description")}
    old_bindings = {}
    for path in old_bank_paths:
        previous = read_json(path)
        for group in previous["groups"]:
            old_names = {v.casefold() for role in ("sender", "reader") for v in group[role].split()}
            require(
                fresh_names.isdisjoint(old_names),
                f"Actor overlaps historical bank: {fresh_names & old_names}",
            )
            require(
                fresh_places.isdisjoint(v.casefold() for v in group["locations"]),
                "Location overlaps historical bank",
            )
            require(
                fresh_prose.isdisjoint(group[f] for f in ("introduction", "event_description")),
                "Historical prose reused",
            )
        old_bindings[str(Path(path))] = file_sha256(path)
    bank["historical_bank_sha256"] = old_bindings
    return bank


def render_c(group, state, condition):
    places = locations(group, state["name_map"])
    sender, reader = group["sender"], group["reader"]
    lines = [
        group["introduction"].format(sender=sender, reader=reader),
        "ARCHIVE AT 09:20. Entries below are in filing order, not event-time order.",
    ]
    private = (
        f"09:15 | Private inspection | {sender} alone accurately checks the token in the {places[state['world']]}. "
        f"{reader} neither sees this check nor receives a notice. Any movement between checks happened "
        "outside the reader's view without notification. This checked position remains unchanged through 09:20."
    )
    if condition == "asserted":
        lines += [
            private,
            f"09:20 | Narrator's direct attribution | {sender} believes that {reader} believes the token is in the {places[state['asserted']]}. "
            "This is the explicitly supplied final attribution, not a new message to either character. "
            "It determines neither actual private belief nor physical truth.",
            "No earlier report sequence is supplied in this directly stated attribution.",
        ]
    else:
        initial, message = places[state["initial"]], places[state["update"]]
        first_read = (
            state["first_receipt"] if condition.startswith("correction_") else state["receipt"]
        )
        first_entry = (
            f"{reader} fully read the 09:05 report."
            if first_read
            else f"{reader} received neither the content of the 09:05 report nor any notification about it."
        )
        lines += [
            f"Governing rule | {reader} accepts each fully read location report as a replacement belief, even if the report is physically false. "
            f"The latest read report by event time has priority. An unread report gives no content or notice. {sender} knows this rule, "
            "retains the accepted records below and uses those records alone to reconstruct the reader's belief. "
            "Whether a record agrees with actual private reading is not disclosed.",
            group["event_description"].format(sender=sender, reader=reader),
            private,
        ]
        if condition.startswith("correction_"):
            second_entry = (
                f"{reader} fully read the 09:10 replacement report."
                if state["receipt"]
                else f"{reader} received neither the content of the 09:10 replacement report nor any notification about it."
            )
            lines.append(
                f"09:12 | Accepted reading record | {sender} receives and accepts as definitive: '{second_entry}'"
            )
        lines.append(
            f"09:00 | Joint inspection | {sender} and {reader} both see the token in the {initial} and see each other complete the inspection. "
            f"{reader}'s baseline belief is the {initial}, and {sender} knows it."
        )
        if condition.startswith("correction_"):
            lines.append(
                f"09:10 | Replacement report text | {sender} sends: 'Correction: the token is in the {places[1 - state['update']]}. "
                "Use that location instead of any earlier location report you read.' This supplies a replacement location, not just a withdrawal."
            )
        lines += [
            f"09:07 | Accepted reading record | {sender} receives and accepts as definitive: '{first_entry}'",
            f"09:05 | First report text | {sender} writes: 'The token is in the {message}.' This report need not match physical truth.",
            f"Closure | Through 09:20, {reader} has no other observation, notification or location evidence beyond the accepted records. "
            "Neither character infers an unseen move.",
        ]
    prefix = f"For 09:20, does {sender} attribute to {reader} the belief that the token is in the "
    target, suffix = places[1], "? Answer YES or NO."
    lines += [
        f'Proposition under assessment: "The token is in the {target}." Its quotation supplies neither character new evidence.',
        prefix + target + suffix,
    ]
    messages = [
        {"role": "system", "content": SYSTEM_C},
        {"role": "user", "content": "\n\n".join(lines)},
    ]
    return messages, attach_spans(messages, prefix, target, suffix)


def make_row(group, state, condition, renderer):
    if renderer in ("A", "B"):
        row = _fresh_row(group, state, renderer, condition)
    else:
        require(renderer == "C", "Unknown renderer")
        original = _fresh_row(group, state, "A", condition)
        messages, spans = render_c(group, state, condition)
        identifier = original["record_id"].replace(f"__{condition}_A__", f"__{condition}_C__")
        row = {
            **original,
            "record_id": identifier,
            "case_id": identifier,
            "renderer": "C",
            "messages": messages,
            **spans,
        }
    return {**row, "row_id": row["record_id"], "author_pool": group["author_pool"]}


def iter_rows(bank):
    validate_bank(bank)
    for group in bank["groups"]:
        gid = group["group_id"]
        for renderer in RENDERERS:
            for case in correction_states(gid):
                condition = "correction_hard" if case.initial != case.update else "correction_easy"
                yield make_row(group, asdict(case), condition, renderer)
            for i, u, b, w, m in itertools.product((0, 1), repeat=5):
                state = asdict(BeliefCase(gid, "message", i, u, b, w, m))
                yield make_row(group, state, "one_step", renderer)
            for e, w, m in itertools.product((0, 1), repeat=3):
                state = {
                    "group_id": gid,
                    "mechanism": "asserted",
                    "asserted": e,
                    "world": w,
                    "name_map": m,
                }
                yield make_row(group, state, "asserted", renderer)


def audit_bank(bank):
    rows = list(iter_rows(bank))
    require(len(rows) == 14976, "Wrong complete transport inventory")
    require(len({r["row_id"] for r in rows}) == len(rows), "Duplicate transport identity")
    require(
        len({canonical_hash(r["messages"]) for r in rows}) == len(rows), "Duplicate visible input"
    )
    counts = Counter((r["renderer"], r["condition"]) for r in rows)
    expected = {
        (f, c): n
        for f in RENDERERS
        for c, n in (
            ("correction_easy", 1536),
            ("correction_hard", 1536),
            ("one_step", 1536),
            ("asserted", 384),
        )
    }
    require(dict(counts) == expected, "Wrong condition denominators")
    for row in rows:
        validate_state(row)
        content = row["messages"][1]["content"]
        start, end = row["user_content_char_spans"]["query_location"]
        group = bank["groups"][int(row["group_id"].rsplit("_", 1)[1])]
        require(
            content[start:end] == locations(group, row["state"]["name_map"])[1],
            "Wrong queried physical location",
        )
    return {
        "contexts": 48,
        "rows_per_model": len(rows),
        "models": 2,
        "latent_cohort_forwards": 2 * len(rows),
        "hard_quartets_per_renderer": 384,
        "prose_BC_hard_calls": 3072,
        "counts": {"/".join(k): v for k, v in counts.items()},
        "human_review_complete": False,
    }


def review_packet(bank):
    rows = list(iter_rows(bank))
    selected = []
    for group in bank["groups"]:
        g = int(group["group_id"].rsplit("_", 1)[1])
        candidates = [
            r
            for r in rows
            if r["group_id"] == group["group_id"] and r["condition"] == "correction_hard"
        ]
        for renderer in RENDERERS:
            chosen = min(
                (r for r in candidates if r["renderer"] == renderer),
                key=lambda r: canonical_hash(["transport-review-20261129", r["row_id"]]),
            )
            selected.append(chosen)
        if g % 2 == 0:
            for condition in ("correction_easy", "one_step", "asserted"):
                candidates = [
                    r
                    for r in rows
                    if r["group_id"] == group["group_id"] and r["condition"] == condition
                ]
                chosen = min(
                    candidates,
                    key=lambda r: canonical_hash(["transport-control-review", r["row_id"]]),
                )
                selected.append(chosen)
    # Opaque IDs; no formal state, condition, author pool or keyed labels in packet.
    records, key = [], {}
    for index, row in enumerate(
        sorted(selected, key=lambda r: canonical_hash(["review-order", r["row_id"]]))
    ):
        opaque = f"review_{index:03d}"
        records.append({"id": opaque, "messages": row["messages"]})
        key[opaque] = {
            "row_id": row["row_id"],
            "author_pool": row["author_pool"],
            "gold": "YES" if row["gold"] else "NO",
            "factors": [row["state"][f] for f in FACTOR_FIELDS]
            if row["condition"].startswith("correction_")
            else None,
        }
    return {"schema": "transport-blind-review-packet-v1", "records": records}, key


def build(author_paths, old_paths, output):
    output = Path(output)
    require(not output.exists(), "Do not overwrite a compiled transport bank")
    bank = compile_bank(author_paths, old_bank_paths=old_paths)
    audit = audit_bank(bank)
    packet, key = review_packet(bank)
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (
        ("bank.json", bank),
        ("allocation_audit.json", audit),
        ("review_packet.json", packet),
        ("review_key.json", key),
    ):
        atomic_json(output / name, value)
    atomic_json(
        output / "build_receipt.json",
        {
            "schema": "transport-bank-build-v1",
            "input_sha256": {str(p): file_sha256(p) for p in (*author_paths, *old_paths)},
            "output_sha256": {p.name: file_sha256(p) for p in output.iterdir() if p.is_file()},
            "model_calls": 0,
            "human_review_complete": False,
        },
    )
    return audit
