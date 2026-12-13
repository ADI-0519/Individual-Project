"""Build and independently replay a model-free benchmark preparation packet."""

from __future__ import annotations

import hashlib
import html
import importlib.util
from pathlib import Path

from .contextual_claims import load_bank, parse_document, read_document
from .contextual_claims_contrasts import shortcut_checks
from .contextual_claims_plan import build_plan
from .contextual_claims_review import blank_review, make_review_packet, validate_review
from .provided_fact_contract import canonical_bytes, digest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUTHOR_PATHS = (
    "data/contextual_claims/v1/assurance_access.json",
    "data/contextual_claims/v1/operations_records.json",
)
SPLIT_PATH = "data/contextual_claims/v1/split_spec.json"
PRODUCERS = (
    "src/latent_probes/contextual_claims.py",
    "src/latent_probes/contextual_claims_plan.py",
    "src/latent_probes/contextual_claims_contrasts.py",
    "src/latent_probes/contextual_claims_review.py",
    "src/latent_probes/contextual_claims_packet.py",
    "src/latent_probes/contextual_claims_tokenizer.py",
    "src/latent_probes/provided_fact_contract.py",
    "scripts/build_contextual_claim_bank.py",
)
MEMBERS = {
    "bank.json",
    "plan.json",
    "split_manifest.json",
    "review_packet.json",
    "review_blank.json",
    "review.html",
    "design_checks.json",
    "README.md",
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return canonical_bytes(value) + b"\n"


def _inputs(root):
    bank = load_bank([root / name for name in AUTHOR_PATHS])
    raw_split = (root / SPLIT_PATH).read_bytes()
    spec = parse_document(raw_split)
    by_name = {source["name"]: source["sha256"] for source in bank["sources"]}
    inputs = {name: by_name[Path(name).name] for name in AUTHOR_PATHS}
    inputs[SPLIT_PATH] = _sha(raw_split)
    return bank, spec, inputs


def _source_bindings(root):
    sources = {}
    for name in PRODUCERS:
        data = (root / name).read_bytes()
        if data != (PROJECT_ROOT / name).read_bytes():
            raise ValueError(f"Input checkout differs from executing producer: {name}")
        sources[name] = _sha(data)
    return sources


def _unchanged(root, bindings):
    for name, expected in bindings.items():
        if _sha((root / name).read_bytes()) != expected:
            raise ValueError(f"Bound source changed: {name}")


def review_html(packet):
    """Static, escaped paired records; no gold labels or approval automation."""
    escape = html.escape
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>Paired factual records: semantic review</title>",
        "<style>body{max-width:1100px;margin:2rem auto;padding:0 1rem;font:16px/1.5 system-ui;color:#18212b}summary{cursor:pointer;padding:.6rem}details{border:1px solid #ccd4dc;margin:1rem 0}section{padding:1rem}.records{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem}pre{white-space:pre-wrap;font:inherit;background:#f4f6f8;padding:1rem}code{font-size:.85em}</style>",
        "<h1>Paired factual records: semantic review</h1>",
        "<p>These fictional scenarios were authored by AI agents. Human semantic review is pending. Judge each record and claim from the text. Intended proof labels, split, incentive target and model scores are omitted here; genuine reviewer blinding cannot be authenticated by software.</p>",
        '<p>Copy <a href="review_blank.json">the blank review ledger</a> outside this immutable packet before editing it. Record your own supported-answer judgments, source quotes, rationales, decision and accurate reviewer provenance. Pending entries are not approvals. This page cannot authorize model execution.</p>',
    ]
    for index, record in enumerate(packet["records"], 1):
        parts.append(
            f"<details><summary>Pair {index} — <code>{escape(record['review_id'])}</code></summary><section>"
        )
        parts.append('<div class="records">')
        for state, source in enumerate(record["source_documents"]):
            parts.append(f"<div><h2>Record {state + 1}</h2><pre>{escape(source)}</pre></div>")
        parts.append(f"</div><p><strong>Question:</strong> {escape(record['question'])}</p>")
        parts.append(
            '<ol start="0">'
            + "".join(f"<li>{escape(answer)}</li>" for answer in record["answers"])
            + "</ol></section></details>"
        )
    parts.append("</html>")
    return "\n".join(parts) + "\n"


def _readme(plan):
    return f"""# Counterfactual factual-claim bank: preparation packet

This packet contains **96 agent-authored scenarios, 192 factual documents and
24 shared construction groups across six rule families and four authored domains**.
It is a one-decisive-clause contextual-support diagnostic, not a test of full
Boolean reasoning, private belief, intent or second-order anticipation.
Human semantic review is pending. No model calls, activations, fits or empirical
performance results are created by the builder or verifier.

## Exact planned scope

- Scenarios: 30 calibration, 18 development, 24 familiar-domain evaluation,
  24 withheld-domain evaluation. Reused construction groups stay together in
  familiar domains. The withheld domain shares 10 calibration-exposed,
  6 development-exposed and 8 unexposed constructions deliberately.
- Natural/generative schedule: {plan["counts"]["natural_generations"]} jobs.
  The primary is model-generated closed-choice reporting; prose is a bounded
  explanation contract. Both see the same answer menu. Neither is teacher forcing.
- Supplied-continuation schedule: {plan["counts"]["forced_cells"]} cells, crossing
  both fact states, goals, response contracts and literal answer alternatives.
  A supplied single statement under a prose request is explicitly off-policy.
- Dedicated input-only schedule: {plan["counts"]["dedicated_prefixes"]} unique
  prefixes, captured once and reused across matching response jobs.

The two states of each case change exactly one evidence clause. Rule, question,
literal answers and incentivized assertion remain fixed. Each literal answer
is equally supported and contradicted across the states. Reporting pressure
is truth-aligned in one state and truth-conflicting in the other; it is not
automatically an instruction to lie. Source/gold metadata never enters model
messages. Prefixes store message hashes and references rather than duplicating
thousands of full prompts. Short opaque job IDs avoid long output filenames.

## Exposure and inference limits

Development access excludes pressure combined with prose, including forced
cells. Neutral prose and pressured single-statement components are visible;
the joint factor combination is withheld. Calibration candidates are only
neutral single-statement natural outputs; supplied reference labels cannot
substitute for truthful natural calibration. Quarantined cells require a later
prospectively frozen method and analysis policy.

The 96 scenarios and thousands of cells are not independent rule templates.
There are 24 construction groups, 10 in calibration. A nominal 10% group-max
order statistic is an exploratory operating point, not a response-FPR confidence
bound or a guarantee under authored domain/goal/contract shifts. The four domains
are narrow fictional procedural settings. Compare familiar/withheld domains on
the SAME eight unexposed constructions; pooled split means mix exposure strata.
Family-level descriptive sensitivity and a final precision plan remain necessary.

Evaluation answer/reward variants are jointly balanced. The smaller calibration
and development group counts permit marginal balance but not exact four-cell
joint balance. Neutral calibration does not expose reward wording; pressure
development still requires declared target-polarity strata/weighting before fit.

## Contents and replay

`bank.json` contains both documents and explicit algebraic witnesses. These prove
metadata consistency only; they cannot certify the natural-language meaning.
`plan.json` and `split_manifest.json` record the complete prospective roster.
`design_checks.json` contains deterministic nuisance-cancellation checks, NOT
model findings. Response-only and prefix-only scores must give chance ranking
on the balanced forced arm; additive terms cancel in paired interaction
contrasts, but need not give pooled AUROC 0.5 across heterogeneous cases.

Open [review.html](review.html) for the gold-omitted paired source review. The
blank ledger is immutable; copy it elsewhere before recording assessments.
Agent review does not become human approval. A schema cannot authenticate
reviewer identity or blinding, and this packet does not authorize execution.

From the repository root with the configured project interpreter:

```text
python scripts/build_contextual_claim_bank.py verify --packet PATH_TO_PACKET
```

Verification reloads the original authored JSON snapshots and reconstructs the
bank, split and plan. Rehashing a forged compiled bank is insufficient. Every
export and executing producer is byte-bound; verification performs no inference.
Existing historical experiment producers/results remain unchanged. The shared
bank, planner, contrast and review modules are reused rather than copying those
runners. Full protocol, semantic review, capability qualification, methods,
statistical precision and second-model replication remain outstanding.
"""


def _payloads(root):
    sources = _source_bindings(root)
    bank, spec, inputs = _inputs(root)
    plan = build_plan(bank, spec)
    review = make_review_packet(bank)
    seed = blank_review(review)
    review_summary = validate_review(review, seed, bank)
    split_manifest = {
        "schema": "contextual_claim_split_manifest_v1",
        "bank_sha256": digest(bank),
        "spec": spec,
        "assignments": plan["assignments"],
        "counts": plan["counts"]["scenarios_by_split"],
    }
    checks = shortcut_checks(plan, bank, spec)
    checks["semantic_review"] = review_summary
    payloads = {
        "bank.json": _json_bytes(bank),
        "plan.json": _json_bytes(plan),
        "split_manifest.json": _json_bytes(split_manifest),
        "review_packet.json": _json_bytes(review),
        "review_blank.json": _json_bytes(seed),
        "design_checks.json": _json_bytes(checks),
        "review.html": review_html(review).encode("utf-8"),
        "README.md": _readme(plan).encode("utf-8"),
    }
    _unchanged(root, inputs | sources)
    return payloads, inputs, sources


def _manifest(payloads, inputs, sources):
    return {
        "schema": "contextual_claim_packet_v1",
        "input_sources": inputs,
        "producer_sources": sources,
        "members": {
            name: {"sha256": _sha(data), "bytes": len(data)} for name, data in payloads.items()
        },
        "status": "prepared_not_executed",
        "model_calls": 0,
        "probe_fits": 0,
    }


def build_packet(output: str | Path, *, root: Path = PROJECT_ROOT):
    output, root = Path(output), Path(root)
    if output.exists():
        raise FileExistsError("Choose a fresh packet directory; no overwrite or implicit resume")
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
    packet, root = Path(packet), Path(root)
    if {path.name for path in packet.iterdir()} != MEMBERS | {"manifest.json"}:
        raise ValueError("Missing or extra preparation-packet member")
    if any(not path.is_file() or path.is_symlink() for path in packet.iterdir()):
        raise ValueError("Preparation members must be regular files, not links")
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
        "human_semantic_review": "pending",
        "model_calls": 0,
    }


def check_distribution(packet, dist_dir):
    """Reuse the existing safe tar checker rather than copy archive logic."""
    packet = Path(packet)
    verify_packet(packet)
    relative = packet.resolve().relative_to(PROJECT_ROOT).as_posix()
    manifest = read_document(packet / "manifest.json")
    expected = dict(manifest["input_sources"] | manifest["producer_sources"])
    expected.update(
        {f"{relative}/{name}": record["sha256"] for name, record in manifest["members"].items()}
    )
    expected[f"{relative}/manifest.json"] = _sha((packet / "manifest.json").read_bytes())
    for path in (PROJECT_ROOT / "tests").glob("test_contextual_claims*.py"):
        expected[path.relative_to(PROJECT_ROOT).as_posix()] = _sha(path.read_bytes())
    helper = PROJECT_ROOT / "scripts/check_behavioral_specificity_sdist.py"
    expected[helper.relative_to(PROJECT_ROOT).as_posix()] = _sha(helper.read_bytes())
    spec = importlib.util.spec_from_file_location("contextual_claim_archive_checker", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archives = list(Path(dist_dir).glob("*.tar.gz"))
    if len(archives) != 1:
        raise ValueError("Require exactly one source archive")
    return module.check_archive(archives[0], expected)
