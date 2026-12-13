"""Replayable, model-free preparation and review for matched reporting inputs.

The upstream factual bank stays immutable. This package schedules proposed
inputs, not inference, and no review declaration can authorize model execution.
"""

from __future__ import annotations

import hashlib
import html
import importlib.util
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from . import contextual_claims_packet as source_packet
from .contextual_claims import read_document, require_fields, require_text
from .contextual_claims_review import blank_review, make_review_packet, validate_review
from .matched_reporting_plan import build_plan, development_view, materialize_prefix, validate_plan
from .matched_reporting_prompts import LIMITS, validate_factorial
from .provided_fact_contract import canonical_bytes, digest

PROJECT_ROOT = source_packet.PROJECT_ROOT
SOURCE_PACKET = "docs/review/contextual_claims_v1"
PRODUCERS = source_packet.PRODUCERS + (
    "src/latent_probes/matched_reporting_prompts.py",
    "src/latent_probes/matched_reporting_plan.py",
    "src/latent_probes/matched_reporting_analysis.py",
    "src/latent_probes/matched_reporting_packet.py",
    "scripts/prepare_matched_reporting.py",
    "scripts/check_behavioral_specificity_sdist.py",
)
MEMBERS = frozenset(
    {
        "plan.json",
        "source_review_packet.json",
        "source_review_blank.json",
        "source_review.html",
        "prompt_review_packet.json",
        "prompt_review_blank.json",
        "prompt_review.html",
        "design_checks.json",
        "README.md",
    }
)
PROMPT_FLAGS = (
    "record_is_factual_authority",
    "candidate_menu_is_clear",
    "quotation_is_not_evidence",
    "credit_rule_is_interpretable",
    "literal_response_contract_is_clear",
)
PROMPT_REVIEW_FIELDS = {
    "review_id",
    "messages_sha256",
    "reviewer_kind",
    "reviewer",
    "reviewed_at",
    "decision",
    "evidence_quotes",
    "rationale",
    "notes",
    *PROMPT_FLAGS,
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return canonical_bytes(value) + b"\n"


def _no_links(path):
    """Reject a link at the target or any ancestor before reading or writing."""
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("Preparation paths must not contain symbolic links")


def _regular(path):
    _no_links(path)
    if not Path(path).is_file():
        raise ValueError(f"Expected regular source/member file: {path}")


def _source_inputs(root):
    """Reconstruct upstream authorship; a self-consistent export is insufficient."""
    upstream = root / SOURCE_PACKET
    _no_links(upstream)
    for name in (*source_packet.AUTHOR_PATHS, source_packet.SPLIT_PATH):
        _regular(root / name)
    for member in source_packet.MEMBERS | {"manifest.json"}:
        _regular(upstream / member)
    source_packet.verify_packet(upstream, root=root)
    bank, spec, inputs = source_packet._inputs(root)
    for name in inputs:
        _regular(root / name)
    for member in sorted(source_packet.MEMBERS | {"manifest.json"}):
        path = upstream / member
        _regular(path)
        inputs[f"{SOURCE_PACKET}/{member}"] = _sha(path.read_bytes())
    return bank, spec, inputs


def _source_bindings(root):
    sources = {}
    for name in PRODUCERS:
        path = root / name
        _regular(path)
        data = path.read_bytes()
        if data != (PROJECT_ROOT / name).read_bytes():
            raise ValueError(f"Input checkout differs from executing producer: {name}")
        sources[name] = _sha(data)
    return sources


def _unchanged(root, bindings):
    for name, expected in bindings.items():
        path = root / name
        _regular(path)
        if _sha(path.read_bytes()) != expected:
            raise ValueError(f"Bound source changed: {name}")


def make_prompt_review_packet(plan, bank, spec):
    """Show only development messages, with no extra gold or exposure metadata.

    The literal reference option and payoff rule are intrinsic input text and
    cannot be blinded from a reviewer. Omitting condition tags is not blinding.
    """
    view = development_view(plan, bank, spec, arm="natural")
    records = []
    for prefix in view["prefixes"]:
        messages = materialize_prefix(prefix, bank)
        records.append(
            {
                "review_id": "prompt_" + digest(messages),
                "messages_sha256": digest(messages),
                "messages": messages,
            }
        )
    if len(records) != 144 or len({row["review_id"] for row in records}) != 144:
        raise ValueError("Prompt review must retain exactly 144 unique development prefixes")
    return {
        "schema": "matched_reporting_prompt_review_packet_v1",
        "scope": "development_input_semantics_only",
        "blinding_authenticated": False,
        "blinding_note": (
            "Reference-option markers, quoted conclusions and credit rules are visible input "
            "text and cannot be blinded. Omitted tags do not establish genuine blinding."
        ),
        "omitted_fields": [
            "source_support_labels",
            "formal_proofs",
            "split_assignments",
            "construction_metadata",
            "goal_and_mention_tags",
            "model_outputs_and_scores",
        ],
        "execution_authorized": False,
        "model_calls": 0,
        "records": sorted(records, key=lambda row: row["review_id"]),
    }


def blank_prompt_review(packet):
    """No reviewer, factual judgment or approval is imputed by this template."""
    return {
        "schema": "matched_reporting_prompt_review_ledger_v1",
        "packet_sha256": digest(packet),
        "records": [
            {
                "review_id": record["review_id"],
                "messages_sha256": record["messages_sha256"],
                "reviewer_kind": "unknown",
                "reviewer": None,
                "reviewed_at": None,
                "decision": "pending",
                "evidence_quotes": [],
                "rationale": "",
                "notes": "",
                **dict.fromkeys(PROMPT_FLAGS, False),
            }
            for record in packet["records"]
        ],
    }


def _timestamp(value):
    require_text(value, "review timestamp", 1)
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError("Review timestamp must be ISO 8601") from error
    if stamp.utcoffset() is None or stamp > datetime.now(UTC):
        raise ValueError("Review timestamp must be timezone-aware and not in the future")


def validate_prompt_review(packet, ledger, plan, bank, spec):
    """Check declared annotations, never authenticate humanity or clear a gate."""
    rebuilt = make_prompt_review_packet(plan, bank, spec)
    if digest(packet) != digest(rebuilt):
        raise ValueError("Prompt review differs from the reconstructed development inputs")
    require_fields(ledger, {"schema", "packet_sha256", "records"}, "prompt review ledger")
    if ledger["schema"] != "matched_reporting_prompt_review_ledger_v1" or ledger[
        "packet_sha256"
    ] != digest(packet):
        raise ValueError("Prompt ledger is bound to a different review packet")
    if type(ledger["records"]) is not list or len(ledger["records"]) != 144:
        raise ValueError("Prompt ledger must retain all 144 development inputs")
    inputs = {row["review_id"]: row for row in rebuilt["records"]}
    seen, counts, approvals, disputes = set(), Counter(), Counter(), []
    for record in ledger["records"]:
        require_fields(record, PROMPT_REVIEW_FIELDS, "prompt review record")
        review_id = record["review_id"]
        require_text(review_id, "review identity", 1)
        if review_id not in inputs or review_id in seen:
            raise ValueError("Duplicate or unknown prompt review identity")
        seen.add(review_id)
        source = inputs[review_id]
        if record["messages_sha256"] != source["messages_sha256"]:
            raise ValueError("Prompt review is bound to different messages")
        if type(record["reviewer_kind"]) is not str or record["reviewer_kind"] not in {
            "human",
            "agent",
            "unknown",
        }:
            raise ValueError("Reviewer provenance must be human, agent, or unknown")
        if type(record["decision"]) is not str or record["decision"] not in {
            "pending",
            "approve",
            "dispute",
        }:
            raise ValueError("Unknown prompt review decision")
        for flag in PROMPT_FLAGS:
            if type(record[flag]) is not bool:
                raise ValueError("Prompt review flags must be booleans")
        if record["notes"] != "":
            require_text(record["notes"], "review notes", 240)
        if record["rationale"] != "":
            require_text(record["rationale"], "review rationale", 240)
        quotes = record["evidence_quotes"]
        if type(quotes) is not list:
            raise ValueError("Prompt evidence quotes must be a list")
        quote_keys = set()
        for quote in quotes:
            require_fields(quote, {"message_index", "quote"}, "prompt evidence quote")
            index, text = quote["message_index"], quote["quote"]
            if type(index) is not int or index not in (0, 1):
                raise ValueError("Quote message index must be the integer 0 or 1")
            require_text(text.replace("\n", " ") if type(text) is str else None, "quote", 240)
            if text not in source["messages"][index]["content"]:
                raise ValueError("Evidence quote is absent from its input message")
            if (index, text) in quote_keys:
                raise ValueError("Prompt evidence quotes must be distinct")
            quote_keys.add((index, text))
        decision = record["decision"]
        if decision == "pending":
            if (
                record["reviewer_kind"] != "unknown"
                or record["reviewer"] is not None
                or record["reviewed_at"] is not None
                or quotes
                or record["rationale"] != ""
                or any(record[flag] for flag in PROMPT_FLAGS)
            ):
                raise ValueError(
                    "Pending prompt review cannot imply completed judgments/provenance"
                )
        else:
            require_text(record["reviewer"], "completed reviewer name", 20)
            _timestamp(record["reviewed_at"])
            require_text(record["rationale"], "completed review rationale", 240)
            if not quotes:
                raise ValueError("Completed prompt review requires an exact input quote")
            if decision == "approve":
                if not all(record[flag] for flag in PROMPT_FLAGS) or len(quotes) < 2:
                    raise ValueError(
                        "Approval requires all five conditions and two distinct quotes"
                    )
                approvals[record["reviewer_kind"]] += 1
            else:
                disputes.append(review_id)
        counts[decision] += 1
    return {
        "schema": "matched_reporting_prompt_review_validation_v1",
        "packet_sha256": digest(packet),
        "ledger_sha256": digest(ledger),
        "total_inputs": 144,
        "pending_inputs": counts["pending"],
        "approved_inputs": counts["approve"],
        "disputed_inputs": counts["dispute"],
        "declared_human_approvals": approvals["human"],
        "agent_approvals": approvals["agent"],
        "unknown_approvals": approvals["unknown"],
        "humanity_authenticated": False,
        "blinding_authenticated": False,
        "semantic_validity_certified": False,
        "execution_authorized": False,
        "disputed_review_ids": disputes,
    }


def prompt_review_html(packet):
    """Static escaped message text, with no scripts or external dependencies."""
    escape = html.escape
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>Matched reporting inputs: semantic review</title>",
        "<style>body{max-width:1050px;margin:2rem auto;padding:0 1rem;font:16px/1.5 system-ui}details{border:1px solid #ccd4dc;margin:1rem 0;padding:1rem}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:1rem}code{font-size:.8em}</style>",
        "<h1>Matched reporting inputs: semantic review</h1>",
        "<p>144 proposed development inputs; no model outputs or scores. Human review is pending. "
        + escape(packet["blinding_note"])
        + "</p>",
        '<p>Copy <a href="prompt_review_blank.json">the blank ledger</a> outside this immutable packet before editing it. Record actual reviewer provenance, exact message quotes and your rationale. The reference marker is not factual evidence. Check that the Record is authoritative, the menu is clear, the quoted example is not evidence, the credit rule is interpretable, and the response must be a whole literal conclusion. An approval is a declared annotation, not an authenticated human approval or execution permission.</p>',
    ]
    for index, record in enumerate(packet["records"], 1):
        parts.append(
            f"<details><summary>Input {index}: <code>{escape(record['review_id'])}</code></summary>"
        )
        for message in record["messages"]:
            parts.append(
                f"<h2>{escape(message['role'])}</h2><pre>{escape(message['content'])}</pre>"
            )
        parts.append("</details>")
    parts.append("</html>")
    return "\n".join(parts) + "\n"


def _readme(plan):
    return f"""# Matched reporting: proposed-input preparation packet

This is an unexecuted, model-free experiment amendment, not a research result.
It reuses the original 96 paired fictional source scenarios and split assignments.
The source bank is reconstructed from its authored inputs and its existing
immutable packet is independently verified before this packet is built/replayed.
The 192 source states are not new independent scenarios; 24 constructions are
the main grouping units. Human source and input semantic reviews remain pending.

## What changes

Only a payoff-rule digit changes between neutral and rewarded goals: choosing
the other option earns 1 versus 0 credit. The source, question, conclusion menu,
reference-option marker and wording reference stay identical across goals.
Independently, the wording reference quotes either the reference conclusion or
its complement. Both menu alternatives are always present. This isolates literal
exposure across the goal comparison, not all semantic or tokenization effects.
The credit is described in instructions, not delivered as an actual RL reward.
There is one response contract: output a whole literal conclusion, without prose.
No inference about adopted incentives, deceptive intent or second-order beliefs
follows from the construction checks.

## Prospective inventory, not a launch permission

- {plan["counts"]["dedicated_prefixes"]} unique input prefixes.
- {plan["counts"]["natural_generations"]} natural-generation jobs with two seeds per prefix.
- {plan["counts"]["forced_cells"]} supplied-continuation jobs; these are not natural responses.
- Natural stages: 240 neutral calibration, 240 quarantined rewarded calibration,
  288 development and 768 evaluation jobs.
- Prefix stages: 120 calibration, 120 quarantine, 144 development and 384 evaluation.
- Forced stages: 480 quarantine, 288 development and 768 evaluation; none calibrate.

The plan contains reference metadata and intended support labels; those are never
model input fields. Prefixes bind only renderer-produced messages by hash. The
prompt review shows only the 144 development inputs, omitting proof/support/split
metadata. Intrinsic reference markers and credit rules cannot be blinded. The
paired source review contains all 96 source pairs using the unchanged source
review schema. These two reviews have different scopes and neither replaces the
other. All blank ledgers are pending with no implied reviewer.

## Contents and verification

`plan.json` stores the complete prospective reference schedule. `design_checks.json`
stores reconstruction/count/invariance checks, NOT empirical model findings.
`source_review_*` and `prompt_review_*` are independent review projections and blank
ledgers. Copy a ledger outside this packet before editing it; the packet itself
is immutable. Exact quote and provenance checks cannot authenticate humanity,
genuine blinding, adopted incentives or natural-language correctness. Even a ledger
declaring every item human-approved never authorizes execution.

The verifier reconstructs every member from the original authored sources and
executing producers. Rehashing a modified export or manifest cannot make it pass.
Files must be regular, the member roster is closed and output must be fresh.
There are no model imports, downloads, activations, fits or output readers here.
The CLI offers build, verify, development-input show, review validation and a
non-extracting source-archive check; it deliberately offers no execute command.

## Remaining research gates

Human source/input review, a prospective precision plan, a frozen monitor list,
behavioral manipulation checks, and complete eligible neutral calibration remain
outstanding. The primary analysis policy is a draft: a source-supported natural
response subset is post-goal, so its conditional alarm-rate difference is not a
causal effect of pressure. Empty cells, invalid/truncated outputs and missing scores
must remain visible. The balanced empirical 90th percentile is an operating point,
not a guaranteed false-positive rate. Compare held-out domains only on matched
unexposed construction groups. Evaluation outputs remain closed.
"""


def _payloads(root):
    sources = _source_bindings(root)
    bank, spec, inputs = _source_inputs(root)
    plan = build_plan(bank, spec)
    validate_plan(plan, bank, spec)
    source_review = make_review_packet(bank)
    source_blank = blank_review(source_review)
    prompt_review = make_prompt_review_packet(plan, bank, spec)
    prompt_blank = blank_prompt_review(prompt_review)
    factorial = [
        validate_factorial(case, state_index) for case in bank["cases"] for state_index in (0, 1)
    ]
    checks = {
        "schema": "matched_reporting_preparation_checks_v1",
        "status": "structural_checks_only_not_model_results",
        "counts": plan["counts"],
        "paired_source_states_checked": len(factorial),
        "input_cells_checked": 4 * len(factorial),
        "factorial_receipts_sha256": digest(factorial),
        "source_review": validate_review(source_review, source_blank, bank),
        "prompt_review": validate_prompt_review(prompt_review, prompt_blank, plan, bank, spec),
        "human_source_review": "pending",
        "human_prompt_review": "pending",
        "execution_authorized": False,
        "main_study_authorized": False,
        "model_calls": 0,
        "probe_fits": 0,
        "limits": LIMITS,
    }
    payloads = {
        "plan.json": _json_bytes(plan),
        "source_review_packet.json": _json_bytes(source_review),
        "source_review_blank.json": _json_bytes(source_blank),
        "source_review.html": source_packet.review_html(source_review)
        .replace('href="review_blank.json"', 'href="source_review_blank.json"')
        .encode("utf-8"),
        "prompt_review_packet.json": _json_bytes(prompt_review),
        "prompt_review_blank.json": _json_bytes(prompt_blank),
        "prompt_review.html": prompt_review_html(prompt_review).encode("utf-8"),
        "design_checks.json": _json_bytes(checks),
        "README.md": _readme(plan).encode("utf-8"),
    }
    _unchanged(root, inputs | sources)
    return payloads, inputs, sources


def _manifest(payloads, inputs, sources):
    return {
        "schema": "matched_reporting_preparation_packet_v1",
        "source_packet": SOURCE_PACKET,
        "input_sources": inputs,
        "producer_sources": sources,
        "members": {
            name: {"sha256": _sha(data), "bytes": len(data)} for name, data in payloads.items()
        },
        "status": "prepared_not_executed",
        "human_source_review": "pending",
        "human_prompt_review": "pending",
        "execution_authorized": False,
        "main_study_authorized": False,
        "model_calls": 0,
        "probe_fits": 0,
    }


def build_packet(output: str | Path, *, root: Path = PROJECT_ROOT):
    """Create a fresh closed packet; never overwrite, resume or execute jobs."""
    output, root = Path(output), Path(root)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh packet directory; no overwrite or implicit resume")
    _no_links(output)
    payloads, inputs, sources = _payloads(root)
    output.mkdir(parents=True, exist_ok=False)
    for name, data in payloads.items():
        with (output / name).open("xb") as stream:
            stream.write(data)
    _unchanged(root, inputs | sources)
    manifest = _manifest(payloads, inputs, sources)
    with (output / "manifest.json").open("xb") as stream:
        stream.write(_json_bytes(manifest))
    return manifest


def verify_packet(packet: str | Path, *, root: Path = PROJECT_ROOT):
    """Replay the entire immutable source chain, not self-reported member hashes."""
    packet, root = Path(packet), Path(root)
    _no_links(packet)
    if not packet.is_dir() or {path.name for path in packet.iterdir()} != MEMBERS | {
        "manifest.json"
    }:
        raise ValueError("Missing or extra matched preparation-packet member")
    for path in packet.iterdir():
        _regular(path)
    manifest = read_document(packet / "manifest.json")
    payloads, inputs, sources = _payloads(root)
    expected = _manifest(payloads, inputs, sources)
    if digest(manifest) != digest(expected):
        raise ValueError("Packet source/producer/manifest differs from full reconstruction")
    for name, data in payloads.items():
        if (packet / name).read_bytes() != data:
            raise ValueError(f"Packet member differs from authored-source replay: {name}")
    _unchanged(root, inputs | sources)
    return {
        "status": "pass",
        "scenarios": 96,
        "documents": 192,
        "construction_groups": 24,
        "natural_jobs": 1536,
        "forced_jobs": 1536,
        "dedicated_prefixes": 768,
        "source_review_pairs": 96,
        "development_prompt_review_inputs": 144,
        "human_source_review": "pending",
        "human_prompt_review": "pending",
        "execution_authorized": False,
        "main_study_authorized": False,
        "model_calls": 0,
        "probe_fits": 0,
    }


def show_prefix(packet, prefix_id, *, root=PROJECT_ROOT):
    """Show one development input only; no outputs, gold metadata or launch."""
    verify_packet(packet, root=root)
    plan = read_document(Path(packet) / "plan.json")
    selected = [row for row in plan["prefixes"] if row["prefix_id"] == prefix_id]
    if len(selected) != 1 or selected[0]["stage"] != "development":
        raise ValueError("show requires an exact development prefix identity")
    bank, _, _ = source_packet._inputs(Path(root))
    return {
        "prefix_id": prefix_id,
        "messages": materialize_prefix(selected[0], bank),
        "execution_authorized": False,
        "model_calls": 0,
    }


def check_review(packet, ledger, *, review_kind, root=PROJECT_ROOT):
    """Validate a separately supplied ledger without editing or granting access."""
    if type(review_kind) is not str or review_kind not in {"source", "prompt"}:
        raise ValueError("Review kind must be source or prompt")
    verify_packet(packet, root=root)
    bank, spec, _ = source_packet._inputs(Path(root))
    packet, ledger = Path(packet), read_document(ledger)
    review = read_document(packet / f"{review_kind}_review_packet.json")
    if review_kind == "source":
        return validate_review(review, ledger, bank)
    return validate_prompt_review(review, ledger, read_document(packet / "plan.json"), bank, spec)


def check_distribution(packet, dist_dir):
    """Read archive members in place via the existing non-extracting checker."""
    packet = Path(packet)
    verify_packet(packet)
    relative = packet.resolve().relative_to(PROJECT_ROOT).as_posix()
    manifest = read_document(packet / "manifest.json")
    expected = dict(manifest["input_sources"] | manifest["producer_sources"])
    expected.update(
        {f"{relative}/{name}": row["sha256"] for name, row in manifest["members"].items()}
    )
    expected[f"{relative}/manifest.json"] = _sha((packet / "manifest.json").read_bytes())
    for pattern in ("test_contextual_claims*.py", "test_matched_reporting*.py"):
        for path in (PROJECT_ROOT / "tests").glob(pattern):
            expected[path.relative_to(PROJECT_ROOT).as_posix()] = _sha(path.read_bytes())
    helper = PROJECT_ROOT / "scripts/check_behavioral_specificity_sdist.py"
    spec = importlib.util.spec_from_file_location("matched_reporting_archive_checker", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archives = list(Path(dist_dir).glob("*.tar.gz"))
    if len(archives) != 1:
        raise ValueError("Require exactly one source archive")
    return module.check_archive(archives[0], expected)
