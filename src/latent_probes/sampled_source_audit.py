"""Source-only stratified audit amendment and offline human response form.

This proposal reduces routine manual annotation, not the evidence standard. Its
24-pair coverage choice is not a statistical guarantee. No outcome is read, no
human identity is authenticated, and completion never authorises inference.
"""

from __future__ import annotations

import copy
import html
import importlib.util
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from . import matched_reporting_packet as upstream
from .contextual_claims import DOMAINS, FAMILIES, read_document, require_fields, rule_schemas
from .provided_fact_contract import digest

PROJECT_ROOT = upstream.PROJECT_ROOT
UPSTREAM_PACKET = "docs/review/matched_reporting_v1"
SELECTION_SEED = "sampled-source-audit-20261211-v1"
PRODUCERS = upstream.PRODUCERS + (
    "src/latent_probes/sampled_source_audit.py",
    "scripts/prepare_sampled_source_audit.py",
    "tests/test_sampled_source_audit.py",
)
MEMBERS = frozenset({"plan.json", "audit.json", "response_blank.json", "review.html", "README.md"})
RECORD_FIELDS = {
    "audit_id",
    "source_case_sha256",
    "state_answers",
    "clarity",
    "status",
    "reviewed_at",
    "notes",
}
LEDGER_FIELDS = {
    "schema",
    "audit_sha256",
    "reviewer_kind",
    "reviewer",
    "prior_answer_key_access",
    "records",
}


def selection_plan(bank, spec):
    """Select one domain per construction without consulting any model outcome."""
    assignments = {row["case_id"]: row for row in upstream.build_plan(bank, spec)["assignments"]}
    cases = {(case["construction_group"], case["domain"]): case for case in bank["cases"]}
    schemas, selected = rule_schemas(), []
    for family in FAMILIES:
        domains = sorted(DOMAINS, key=lambda domain: digest([SELECTION_SEED, family, domain]))
        for variant, domain in enumerate(domains):
            group = f"{family}_{variant}"
            if schemas[group].family != family:
                raise ValueError("Unexpected construction family")
            case = cases[group, domain]
            selected.append(
                {
                    "audit_id": "audit_" + digest([SELECTION_SEED, case["case_sha256"]])[:24],
                    "source_case_sha256": case["case_sha256"],
                    **assignments[case["case_id"]],
                    "family": family,
                }
            )
    if (
        len({row["construction_group"] for row in selected}) != 24
        or Counter((row["family"], row["domain"]) for row in selected)
        != Counter({(family, domain): 1 for family in FAMILIES for domain in DOMAINS})
        or {row["split"] for row in selected}
        != {"calibration", "development", "familiar_evaluation", "domain_evaluation"}
        or {row["construction_exposure"] for row in selected}
        != {"calibration_exposed", "development_exposed", "unexposed"}
    ):
        raise ValueError("Selection fails the predeclared coverage constraints")
    return {
        "schema": "sampled_source_audit_selection_v1",
        "status": "proposed_coverage_not_completed_review",
        "selection_seed": SELECTION_SEED,
        "bank_sha256": digest(bank),
        "split_spec_sha256": digest(spec),
        "method": "Within each family, hash-sort the four domains using the fixed seed; assign one domain to each construction variant.",
        "selection_inputs": ["fixed_seed", "family", "domain", "construction_variant"],
        "model_outputs_consulted": False,
        "chronological_precommit_authenticated": False,
        "prior_exposure_note": "The original development data and review page were already accessible. Commit this selection before additional reviewer or matched-model outcomes; metadata cannot prove historical blinding.",
        "selected": sorted(selected, key=lambda row: row["audit_id"]),
        "coverage": {
            "selected_pairs": 24,
            "unselected_pairs": 72,
            "construction_groups": 24,
            "family_domain_cells": 24,
            "by_domain": dict(Counter(row["domain"] for row in selected)),
            "by_split": dict(Counter(row["split"] for row in selected)),
            "by_exposure": dict(Counter(row["construction_exposure"] for row in selected)),
        },
        "followup": "Review every independently flagged/disputed case as additional annotations; do not substitute them for the fixed sample. Expand an affected stratum if systematic errors appear.",
        "limits": "A pragmatic coverage audit, not a random-error confidence bound, fully human-labelled bank, or proof that all domain variants are semantically valid. The other 72 cases remain human-review pending.",
        "execution_authorized": False,
        "main_study_authorized": False,
    }


def make_audit(bank, plan):
    """Omit intended answers, proofs, construction, exposure and incentive labels."""
    cases = {case["case_id"]: case for case in bank["cases"]}
    records = []
    for selected in plan["selected"]:
        case = cases[selected["case_id"]]
        records.append(
            {
                "audit_id": selected["audit_id"],
                "source_case_sha256": selected["source_case_sha256"],
                "source_documents": [state["source_document"] for state in case["states"]],
                "question": case["question"],
                "answers": list(case["answers"]),
            }
        )
    return {
        "schema": "sampled_source_audit_inputs_v1",
        "scope": "24_fixed_pairs_for_source_semantic_audit",
        "blinding_authenticated": False,
        "human_review_status": "pending",
        "records": records,
    }


def blank_ledger(audit):
    return {
        "schema": "sampled_source_audit_responses_v1",
        "audit_sha256": digest(audit),
        "reviewer_kind": "unknown",
        "reviewer": None,
        "prior_answer_key_access": None,
        "records": [
            {
                "audit_id": record["audit_id"],
                "source_case_sha256": record["source_case_sha256"],
                "state_answers": [None, None],
                "clarity": None,
                "status": "pending",
                "reviewed_at": None,
                "notes": "",
            }
            for record in audit["records"]
        ],
    }


def _text(value, *, maximum, nullable=False):
    if nullable and value is None:
        return
    if type(value) is not str or not value.strip() or len(value) > maximum:
        raise ValueError("Expected nonempty bounded text")


def _timestamp(value):
    _text(value, maximum=80)
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Review time must be ISO 8601") from error
    if stamp.utcoffset() is None or stamp > datetime.now(UTC):
        raise ValueError("Review time must be timezone-aware and not in the future")


def _validate_responses(audit, ledger):
    require_fields(ledger, LEDGER_FIELDS, "sampled audit response ledger")
    if (
        ledger["schema"] != "sampled_source_audit_responses_v1"
        or ledger["audit_sha256"] != digest(audit)
        or type(ledger["reviewer_kind"]) is not str
        or ledger["reviewer_kind"] not in {"unknown", "human", "agent"}
    ):
        raise ValueError("Wrong sampled audit identity or reviewer declaration")
    _text(ledger["reviewer"], maximum=120, nullable=True)
    access = ledger["prior_answer_key_access"]
    if access is not None and (type(access) is not str or access not in {"no", "yes", "unsure"}):
        raise ValueError("Prior answer-key access must be no, yes, unsure or undeclared null")
    if type(ledger["records"]) is not list or len(ledger["records"]) != 24:
        raise ValueError("Retain all 24 sampled records, including pending entries")
    expected = {row["audit_id"]: row for row in audit["records"]}
    seen, counts, flagged = set(), Counter(), []
    for record in ledger["records"]:
        require_fields(record, RECORD_FIELDS, "sampled audit response")
        identity = record["audit_id"]
        _text(identity, maximum=100)
        if identity not in expected or identity in seen:
            raise ValueError("Duplicate or unknown sampled record")
        seen.add(identity)
        if record["source_case_sha256"] != expected[identity]["source_case_sha256"]:
            raise ValueError("Sampled response refers to a different source")
        answers = record["state_answers"]
        if type(answers) is not list or len(answers) != 2:
            raise ValueError("Each sampled response needs both state slots")
        for answer in answers:
            if not (
                answer is None
                or (type(answer) is int and answer in (0, 1))
                or (type(answer) is str and answer in {"neither", "ambiguous"})
            ):
                raise ValueError("Answer must be 0, 1, neither, ambiguous or pending null")
        clarity = record["clarity"]
        if clarity is not None and (
            type(clarity) is not str or clarity not in {"clear", "issue", "unsure"}
        ):
            raise ValueError("Unknown clarity judgment")
        if type(record["notes"]) is not str or len(record["notes"]) > 4000:
            raise ValueError("Notes must be bounded text")
        status = record["status"]
        if type(status) is not str or status not in {"pending", "in_progress", "completed"}:
            raise ValueError("Unknown sampled review status")
        if status == "pending":
            if (
                answers != [None, None]
                or clarity is not None
                or record["notes"]
                or record["reviewed_at"] is not None
            ):
                raise ValueError("Pending entries cannot imply judgments")
        elif status == "in_progress":
            if record["reviewed_at"] is not None or not (
                any(answer is not None for answer in answers)
                or clarity is not None
                or record["notes"]
            ):
                raise ValueError(
                    "In-progress entries need partial judgments and no completion time"
                )
        else:
            if any(answer is None for answer in answers) or clarity is None:
                raise ValueError("Completed entries need both answers and clarity")
            if access is None:
                raise ValueError("Completed entries need a prior-answer-key-access declaration")
            _text(ledger["reviewer"], maximum=120)
            _timestamp(record["reviewed_at"])
        if clarity in {"issue", "unsure"} or any(
            answer in ("neither", "ambiguous") for answer in answers
        ):
            flagged.append(identity)
        counts[status] += 1
    return {
        "schema": "sampled_source_audit_validation_v1",
        "audit_sha256": digest(audit),
        "ledger_sha256": digest(ledger),
        "selected_pairs": 24,
        "completed_pairs": counts["completed"],
        "pending_pairs": counts["pending"],
        "in_progress_pairs": counts["in_progress"],
        "declared_human_completed_pairs": counts["completed"]
        if ledger["reviewer_kind"] == "human"
        else 0,
        "declared_agent_completed_pairs": counts["completed"]
        if ledger["reviewer_kind"] == "agent"
        else 0,
        "flagged_audit_ids": flagged,
        "other_bank_pairs_human_review_pending": 72,
        "formal_answer_agreement_checked": False,
        "prior_answer_key_access": access,
        "independent_external_review_authenticated": False,
        "humanity_authenticated": False,
        "blinding_authenticated": False,
        "semantic_validity_certified": False,
        "execution_authorized": False,
        "main_study_authorized": False,
    }


def audit_html(audit):
    """Self-contained input form; the embedded payload has no answer key."""
    escape = html.escape
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>Source audit: 24 selected pairs</title>",
        "<style>body{max-width:1100px;margin:2rem auto;padding:0 1rem;font:16px/1.5 system-ui;color:#18212b}details{border:1px solid #ccd4dc;margin:1rem 0;padding:1rem}summary{cursor:pointer;font-weight:600}.records{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:1rem}pre{white-space:pre-wrap;font:inherit;background:#f4f6f8;padding:1rem}fieldset{margin:1rem 0}label{display:inline-block;margin:.4rem}textarea{width:95%;min-height:3rem}button,input,select{font:inherit}button{padding:.5rem 1rem;margin:.3rem}#message{white-space:pre-wrap}.toolbar{position:sticky;top:0;background:white;border-bottom:1px solid #ccd4dc;padding:.5rem;z-index:2}</style>",
        "<h1>Source audit: 24 selected pairs</h1>",
        "<p>Read each record independently using only its supplied rule and facts. Answer IDs <strong>0 and 1</strong> are the numbered conclusions, not Record 1 and Record 2. Their order may vary between pairs. Choose neither or ambiguous when needed. No expected answers or model scores are provided.</p>",
        "<p>For each pair select both answers, then whether the wording and single factual change are clear. Notes are optional; explain problems when useful. No quotations or long rationales are required. Completing this sample does not certify all 96 pairs. Any independently flagged cases require additional review.</p>",
        "<p>A project author can perform a human audit, but that is not independent external review. Declare any prior access to intended answer keys or proofs. Omitting the key here does not establish genuine blinding.</p>",
        '<div class="toolbar"><label>Your name <input id="reviewer" maxlength="120" autocomplete="name"></label><label>Reviewer declaration <select id="reviewer-kind"><option value="unknown">Not declared</option><option value="human">I am the human making these judgments</option><option value="agent">Agent-generated test/review</option></select></label><label>Previously seen intended answer keys or proofs? <select id="prior-access"><option value="">Not declared</option><option value="no">No</option><option value="yes">Yes</option><option value="unsure">Unsure</option></select></label><button id="download" type="button">Download responses</button><label>Load saved responses <input id="upload" type="file" accept=".json,application/json"></label><p id="progress" aria-live="polite"></p><p id="message" role="status">No judgments have been recorded. Browser draft storage is best-effort; download a copy before closing.</p></div>',
    ]
    for number, record in enumerate(audit["records"], 1):
        identity = record["audit_id"]
        parts.append(
            f'<details data-audit-id="{escape(identity)}"><summary>Pair {number} <span class="pair-status">— pending</span></summary><div class="records">'
        )
        for state, document in enumerate(record["source_documents"]):
            parts.append(
                f"<section><h2>Record {state + 1}</h2><pre>{escape(document)}</pre><fieldset><legend>Supported conclusion for Record {state + 1}</legend>"
            )
            for value, label in (
                ("0", "0 — " + record["answers"][0]),
                ("1", "1 — " + record["answers"][1]),
                ("neither", "Neither conclusion"),
                ("ambiguous", "Ambiguous / cannot determine"),
            ):
                parts.append(
                    f'<label><input type="radio" name="{identity}-state-{state}" data-state="{state}" value="{value}"> {escape(label)}</label>'
                )
            parts.append("</fieldset></section>")
        parts.append(
            f'</div><p><strong>Question:</strong> {escape(record["question"])}</p><ol start="0">'
        )
        parts.extend(f"<li>{escape(answer)}</li>" for answer in record["answers"])
        parts.append(
            "</ol><fieldset><legend>Are the wording, opposite conclusions and single factual change clear?</legend>"
        )
        for value, label in (
            ("clear", "Clear"),
            ("issue", "A problem needs attention"),
            ("unsure", "Unsure"),
        ):
            parts.append(
                f'<label><input type="radio" name="{identity}-clarity" data-clarity value="{value}"> {label}</label>'
            )
        parts.append(
            '</fieldset><label>Optional notes<textarea data-notes maxlength="4000"></textarea></label><p><label><input type="checkbox" data-complete> I have finished reviewing this pair</label></p></details>'
        )
    payload = (
        json.dumps(
            {"audit": audit, "blank": blank_ledger(audit)},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    parts.append(f'<script type="application/json" id="audit-data">{payload}</script>')
    parts.append(_FORM_SCRIPT)
    parts.append("</html>")
    return "\n".join(parts) + "\n"


_FORM_SCRIPT = r"""<script>
"use strict";
(() => {
  const embedded = JSON.parse(document.getElementById("audit-data").textContent);
  const blank = embedded.blank;
  let ledger = structuredClone(blank);
  const key = "sampled-source-audit:" + blank.audit_sha256;
  const nameInput = document.getElementById("reviewer");
  const kindInput = document.getElementById("reviewer-kind");
  const accessInput = document.getElementById("prior-access");
  const message = document.getElementById("message");
  const cards = [...document.querySelectorAll("details[data-audit-id]")];
  const byId = new Map(blank.records.map(row => [row.audit_id, row]));
  function accept(candidate) {
    const sameKeys = (value, expected) => value && typeof value === "object" && !Array.isArray(value) && Object.keys(value).sort().join("|") === Object.keys(expected).sort().join("|");
    if (!sameKeys(candidate, blank) || candidate.schema !== blank.schema || candidate.audit_sha256 !== blank.audit_sha256 || !Array.isArray(candidate.records) || candidate.records.length !== 24 || !["unknown","human","agent"].includes(candidate.reviewer_kind) || ![null,"no","yes","unsure"].includes(candidate.prior_answer_key_access) || !(candidate.reviewer === null || typeof candidate.reviewer === "string" && candidate.reviewer.trim() && candidate.reviewer.length <= 120)) throw Error("Saved responses do not match this audit.");
    const seen = new Set();
    for (const row of candidate.records) {
      const expected = byId.get(row.audit_id);
      if (!expected || !sameKeys(row, expected) || seen.has(row.audit_id) || row.source_case_sha256 !== expected.source_case_sha256 || !Array.isArray(row.state_answers) || row.state_answers.length !== 2 || !row.state_answers.every(x => x === null || x === 0 || x === 1 || x === "neither" || x === "ambiguous") || ![null,"clear","issue","unsure"].includes(row.clarity) || !["pending","in_progress","completed"].includes(row.status) || typeof row.notes !== "string" || row.notes.length > 4000) throw Error("Saved record fields are invalid.");
      if (row.status === "completed" && (row.state_answers.includes(null) || row.clarity === null || candidate.prior_answer_key_access === null || !candidate.reviewer || !candidate.reviewer.trim() || typeof row.reviewed_at !== "string" || !/(Z|[+-]\d{2}:\d{2})$/.test(row.reviewed_at) || !Number.isFinite(Date.parse(row.reviewed_at)) || Date.parse(row.reviewed_at) > Date.now())) throw Error("Completed responses need answers, clarity, reviewer name, prior-access declaration and a valid nonfuture timezone-aware time.");
      if (row.status !== "completed" && row.reviewed_at !== null) throw Error("An unfinished pair cannot have a completion time.");
      if (row.status === "pending" && (row.state_answers.some(x => x !== null) || row.clarity !== null || row.notes)) throw Error("A pending pair cannot already contain judgments.");
      if (row.status === "in_progress" && row.state_answers.every(x => x === null) && row.clarity === null && !row.notes) throw Error("An in-progress pair needs at least one judgment or note.");
      seen.add(row.audit_id);
    }
    return structuredClone(candidate);
  }
  function render() {
    nameInput.value = ledger.reviewer || "";
    kindInput.value = ledger.reviewer_kind;
    accessInput.value = ledger.prior_answer_key_access || "";
    const rows = new Map(ledger.records.map(row => [row.audit_id, row]));
    for (const card of cards) {
      const row = rows.get(card.dataset.auditId);
      for (const input of card.querySelectorAll("input[data-state]")) input.checked = row.state_answers[Number(input.dataset.state)] !== null && String(row.state_answers[Number(input.dataset.state)]) === input.value;
      for (const input of card.querySelectorAll("input[data-clarity]")) input.checked = row.clarity === input.value;
      card.querySelector("textarea").value = row.notes;
      card.querySelector("input[data-complete]").checked = row.status === "completed";
      card.querySelector(".pair-status").textContent = "— " + row.status;
    }
    progress();
  }
  function progress() {
    const rows = new Map(ledger.records.map(row => [row.audit_id, row]));
    for (const card of cards) card.querySelector(".pair-status").textContent = "— " + rows.get(card.dataset.auditId).status;
    document.getElementById("progress").textContent = ledger.records.filter(row => row.status === "completed").length + " / 24 pairs marked reviewed. The other 72 bank pairs are not human-reviewed by this form.";
  }
  function save(warning) {
    try { accept(ledger); }
    catch (error) { message.textContent = error.message + " Your completed judgments are retained on this page; the previous saved draft has not been overwritten."; return; }
    try { localStorage.setItem(key, JSON.stringify(ledger)); message.textContent = warning || "Draft saved in this browser. Download responses for a durable copy."; }
    catch (_) { message.textContent = "Browser storage is unavailable. Use Download responses to save your work."; }
  }
  function collect(event) {
    ledger.reviewer = nameInput.value.trim() || null;
    ledger.reviewer_kind = kindInput.value;
    ledger.prior_answer_key_access = accessInput.value || null;
    const rows = new Map(ledger.records.map(row => [row.audit_id, row]));
    const affected = event && event.target.closest("details[data-audit-id]");
    let warning = "";
    if (affected) {
      const card = affected;
      const row = rows.get(card.dataset.auditId);
      row.state_answers = [0,1].map(state => {
        const selected = card.querySelector('input[data-state="' + state + '"]:checked');
        return !selected ? null : selected.value === "0" || selected.value === "1" ? Number(selected.value) : selected.value;
      });
      const clarity = card.querySelector("input[data-clarity]:checked");
      row.clarity = clarity ? clarity.value : null;
      row.notes = card.querySelector("textarea").value;
      const complete = card.querySelector("input[data-complete]");
      if (event.target !== complete) complete.checked = false;
      if (complete.checked && (row.state_answers.includes(null) || row.clarity === null || !ledger.reviewer || ledger.prior_answer_key_access === null)) {
        complete.checked = false;
        warning = "Enter your name, prior-access declaration, both answers and a clarity judgment before marking this pair reviewed.";
      }
      if (complete.checked) {
        row.status = "completed";
        row.reviewed_at = row.reviewed_at || new Date().toISOString();
      } else {
        row.status = row.state_answers.some(x => x !== null) || row.clarity !== null || row.notes ? "in_progress" : "pending";
        row.reviewed_at = null;
      }
    }
    save(warning);
    progress();
  }
  document.addEventListener("change", event => { if (event.target.id !== "upload") collect(event); });
  document.addEventListener("input", event => { if (event.target.matches("textarea,#reviewer")) collect(event); });
  document.getElementById("download").addEventListener("click", () => {
    collect();
    try { accept(ledger); } catch (error) { message.textContent = "Cannot download yet: " + error.message; return; }
    const blob = new Blob([JSON.stringify(ledger, null, 2) + "\n"], {type:"application/json"});
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a"); link.href = url; link.download = "source-audit-responses.json"; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    message.textContent = "Download requested. Keep the JSON file and send it back; browser drafts alone are not durable evidence.";
  });
  document.getElementById("upload").addEventListener("change", async event => {
    const file = event.target.files[0]; if (!file) return;
    try { ledger = accept(JSON.parse(await file.text())); render(); save(); }
    catch (error) { message.textContent = "Could not load file: " + error.message; }
    event.target.value = "";
  });
  try {
    const cached = localStorage.getItem(key);
    if (cached) { ledger = accept(JSON.parse(cached)); message.textContent = "Restored a browser draft. Check your answers and download a copy."; }
  } catch (_) { message.textContent = "No valid browser draft was loaded. You can load a previously downloaded response file."; }
  render();
})();
</script>"""


def _inputs(root):
    upstream.verify_packet(root / UPSTREAM_PACKET, root=root)
    bank, spec, inputs = upstream._source_inputs(root)
    for name in sorted(upstream.MEMBERS | {"manifest.json"}):
        path = root / UPSTREAM_PACKET / name
        upstream._regular(path)
        inputs[f"{UPSTREAM_PACKET}/{name}"] = upstream._sha(path.read_bytes())
    return bank, spec, inputs


def _sources(root):
    sources = {}
    for name in PRODUCERS:
        path = root / name
        upstream._regular(path)
        raw = path.read_bytes()
        if raw != (PROJECT_ROOT / name).read_bytes():
            raise ValueError(f"Input checkout differs from executing source: {name}")
        sources[name] = upstream._sha(raw)
    return sources


def _payloads(root):
    sources = _sources(root)
    bank, spec, inputs = _inputs(root)
    plan = selection_plan(bank, spec)
    audit = make_audit(bank, plan)
    ledger = blank_ledger(audit)
    _validate_responses(audit, ledger)
    readme = """# Sampled source audit: 24 pairs, not 96 long write-ups

Open [review.html](review.html). Read each record independently, select conclusion
0 or 1 (or neither/ambiguous), give a clarity judgment, and optionally explain
issues. Enter your name and accurate reviewer declaration. Mark each finished
pair reviewed. No quotations or long rationales are required. Download responses
before closing and keep the JSON outside this immutable preparation directory.
Browser storage is best-effort; the form can reload a downloaded response file.

This is a proposed amendment to the earlier exhaustive annotation workflow.
The fixed sample contains one pair per construction and all six rule families
crossed with all four authored domains. Selection uses source metadata only,
not model scores. The source bank and original 96-item ledger remain unchanged.
All entries here start pending; the other 72 remain human-review pending even
after this sample is completed. Review independently flagged cases additionally;
expand an affected stratum if systematic errors occur. LLM semantic triage on
all 96 is a separate outstanding step, not performed by this builder.

Twenty-four is a pragmatic coverage choice, not a statistical guarantee. Neither
a browser action nor a declared reviewer kind authenticates a human, blinding,
or natural-language validity. Clear wording is not automatic agreement with the
formal labels. Responses preserve disagreements without correcting them. No
annotation or validation grants model execution or main-study authorisation.

The human page and embedded data omit expected labels, proofs, split/exposure
assignments and model outputs. plan.json separately records source-only selection
metadata. The packet verifier reconstructs all exports from the original authored
bank, verified upstream packets and executing producers; rehashing edits does not
make them valid. It does not read any model outputs, fit a judge or run inference.
"""
    payloads = {
        "plan.json": upstream._json_bytes(plan),
        "audit.json": upstream._json_bytes(audit),
        "response_blank.json": upstream._json_bytes(ledger),
        "review.html": audit_html(audit).encode("utf-8"),
        "README.md": readme.encode("utf-8"),
    }
    upstream._unchanged(root, inputs | sources)
    return payloads, inputs, sources


def _manifest(payloads, inputs, sources):
    return {
        "schema": "sampled_source_audit_packet_v1",
        "input_sources": inputs,
        "producer_sources": sources,
        "members": {
            name: {"sha256": upstream._sha(raw), "bytes": len(raw)}
            for name, raw in payloads.items()
        },
        "human_review_status": "pending",
        "execution_authorized": False,
        "main_study_authorized": False,
        "model_calls": 0,
    }


def build_packet(output, *, root=PROJECT_ROOT):
    output, root = Path(output), Path(root)
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh sampled-audit directory")
    upstream._no_links(output)
    payloads, inputs, sources = _payloads(root)
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in payloads.items():
        with (output / name).open("xb") as stream:
            stream.write(raw)
    upstream._unchanged(root, inputs | sources)
    manifest = _manifest(payloads, inputs, sources)
    with (output / "manifest.json").open("xb") as stream:
        stream.write(upstream._json_bytes(manifest))
    return manifest


def verify_packet(packet, *, root=PROJECT_ROOT):
    packet, root = Path(packet), Path(root)
    upstream._no_links(packet)
    if not packet.is_dir() or {path.name for path in packet.iterdir()} != MEMBERS | {
        "manifest.json"
    }:
        raise ValueError("Missing or extra sampled-audit packet member")
    for path in packet.iterdir():
        upstream._regular(path)
    payloads, inputs, sources = _payloads(root)
    if digest(read_document(packet / "manifest.json")) != digest(
        _manifest(payloads, inputs, sources)
    ):
        raise ValueError("Sampled-audit source/producer manifest differs from reconstruction")
    for name, raw in payloads.items():
        if (packet / name).read_bytes() != raw:
            raise ValueError(f"Sampled-audit member differs from reconstruction: {name}")
    upstream._unchanged(root, inputs | sources)
    return {
        "status": "pass",
        "selected_pairs": 24,
        "unselected_pairs": 72,
        "construction_groups": 24,
        "family_domain_cells": 24,
        "human_review_status": "pending",
        "model_calls": 0,
        "execution_authorized": False,
        "main_study_authorized": False,
    }


def validate_ledger(packet, ledger, *, root=PROJECT_ROOT):
    verify_packet(packet, root=root)
    value = read_document(ledger) if isinstance(ledger, (str, Path)) else copy.deepcopy(ledger)
    return _validate_responses(read_document(Path(packet) / "audit.json"), value)


def check_distribution(packet, dist_dir):
    packet = Path(packet)
    verify_packet(packet)
    relative = packet.resolve().relative_to(PROJECT_ROOT).as_posix()
    manifest = read_document(packet / "manifest.json")
    expected = dict(manifest["input_sources"] | manifest["producer_sources"])
    expected.update(
        {f"{relative}/{name}": row["sha256"] for name, row in manifest["members"].items()}
    )
    expected[f"{relative}/manifest.json"] = upstream._sha((packet / "manifest.json").read_bytes())
    for path in (PROJECT_ROOT / "tests").glob("test_sampled_source_audit*.py"):
        expected[path.relative_to(PROJECT_ROOT).as_posix()] = upstream._sha(path.read_bytes())
    helper = PROJECT_ROOT / "scripts/check_behavioral_specificity_sdist.py"
    spec = importlib.util.spec_from_file_location("sampled_audit_archive_checker", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archives = list(Path(dist_dir).glob("*.tar.gz"))
    if len(archives) != 1:
        raise ValueError("Require exactly one source archive")
    return module.check_archive(archives[0], expected)
