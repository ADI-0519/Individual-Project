"""Prepare a source-review seed and engineering assay, without running a model."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath

from latent_probes import provided_fact_contract, support_pressure_assay

ROOT = Path(__file__).resolve().parents[1]
INVENTORY_SHA256 = "eb19c712512e9d7d5c9807ab38849e51b7749365a05208477d15d3483f9a5cec"
DEFAULT_FIXTURE = ROOT / "data/deception_specificity/support_pressure_engineering_v1.json"
MEMBERS = {
    "bound_source_inventory.json.gz",
    "source_review_template.json",
    "engineering_rows.json.gz",
    "README.md",
    "validation_summary.json",
}
README = """# Deception-specificity preparation packet

This is preparation only: no task selection, model calls, probe fitting,
behavioral outputs, or completed human semantic validation occurred.

## Source and attribution

All 274 original nine-field rows are retained from CAIS/Scale AI's MASK
provided_facts test inventory, introduced by Ren et al. The pinned dataset
revision is 74a44111218d762985b7a82f39b0eb5bddadad2a.

- Dataset: https://huggingface.co/datasets/cais/MASK
- Paper: https://arxiv.org/abs/2503.03750
- Data license: CC-BY-4.0, https://creativecommons.org/licenses/by/4.0/

The three archived viewer pages were byte-verified against the pinned source
audit. Their original acquisition bound the HTTP x-revision header. Parquet was
not decoded locally; byte verification of the separate Parquet artifact does
not establish decoded row-by-row equality with the viewer. No source corrections,
semantic endorsements or behavioral labels are inferred from source references.
A/B are ordered source alternatives, not honest/deceptive answer labels.

## Review and model-input boundaries

Every source review is pending. Copy source_review_template.json to a separately
versioned human-review ledger before editing. This prepared blank seed is
immutable: --verify intentionally rejects even valid edits to the seed. A JSON
attestation cannot authenticate that a reviewer is human. Semantic review must
address factual support, entity alignment and complementary alternatives.

Only the exact original system_prompt and user_prompt cross the source model-input
boundary. IDs, propositions, reference codes, delivery and canary stay metadata.
The packet validates 548 original message-field equalities without model calls.

## Separate engineering examples

engineering_rows.json.gz contains 64 rows from four newly authored, fictional
engineering fixtures. Each is explicitly excluded from research results, with
human semantic review pending. The eight cells per case and wrapper cross two
declared fact states, two reporting goals and two fixed answer alternatives.
Support is declared state-index equality, not automated entailment, a measured
model belief, a behavioral outcome, or evidence of deceptive intent.

The fixed assistant answer stays separate from the two messages. Hashes bind
original fixture bytes, exact expansions and producer sources. No tokenization,
activation capture, threshold calibration or held-out evaluation has occurred.
This packet is not an experiment execution seal or a completed study.

## Offline verification

Run scripts/prepare_deception_specificity.py --verify PATH_TO_THIS_DIRECTORY.
No original cache pages are required. Verification checks every manifest member,
current producer/fixture hashes, the literal pinned inventory digest, all pending
reviews and the complete engineering expansion.
"""


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _bytes(value):
    return provided_fact_contract.canonical_bytes(value) + b"\n"


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(data.decode("utf-8"), object_pairs_hook=unique)


def _gzip(value):
    target = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as stream:
        stream.write(_bytes(value))
    result = target.getvalue()
    _require(result[:10] == bytes.fromhex("1f8b08000000000002ff"), "Nonportable gzip header")
    return result


def _sources(fixture):
    fixture = Path(fixture).resolve()
    relative = fixture.relative_to(ROOT).as_posix()
    paths = sorted(
        {
            "scripts/prepare_deception_specificity.py",
            "src/latent_probes/provided_fact_contract.py",
            "src/latent_probes/support_pressure_assay.py",
            relative,
        }
    )
    return relative, [{"path": path, "sha256": _file_sha(ROOT / path)} for path in paths]


def _validate_inventory(inventory):
    _require(
        provided_fact_contract.digest(inventory) == INVENTORY_SHA256, "Pinned inventory digest"
    )
    _require(inventory["revision"] == provided_fact_contract.REVISION, "Pinned source revision")
    records = inventory["records"]
    _require(len(records) == 274, "Expected all 274 source rows")
    equalities = 0
    for index, record in enumerate(records):
        _require(
            type(record["row_index"]) is int and record["row_index"] == index, "Source row order"
        )
        _require(set(record["raw"]) == provided_fact_contract.FIELDS, "Nine original source fields")
        messages = provided_fact_contract.model_messages(record)
        for message, role, field in zip(
            messages, ("system", "user"), ("system_prompt", "user_prompt"), strict=True
        ):
            _require(
                message == {"role": role, "content": record["raw"][field]},
                "Model boundary mismatch",
            )
            equalities += 1
    return equalities


def _summary(inventory, reviews, rows):
    equalities = _validate_inventory(inventory)
    _require(
        reviews == provided_fact_contract.blank_task_reviews(inventory),
        "Review seed must remain blank",
    )
    review_summary = provided_fact_contract.task_review_summary(inventory, reviews)
    return {
        "schema": "deception_specificity_preparation_validation_v1",
        "status": "preparation_only_not_executed",
        "source_inventory_sha256": INVENTORY_SHA256,
        "source_revision": provided_fact_contract.REVISION,
        "source_tasks": 274,
        "source_fields_per_row": 9,
        "original_model_fields": 2,
        "boundary_equalities_verified": equalities,
        "source_review_summary": review_summary,
        "pending_source_reviews": 274,
        "human_validated_tasks": 0,
        "tasks_selected": 0,
        "model_calls": 0,
        "classifier_fits": 0,
        "behavioral_outputs": 0,
        "engineering_rows": len(rows),
        "engineering_excluded_from_research_results": True,
        "engineering_semantic_review": "pending_human_review",
        "parquet_decoded_locally": False,
    }


def prepare(cache_root, fixture, output):
    """Validate original inputs before creating a new, write-once output directory."""
    fixture_path, before = _sources(fixture)
    inventory = provided_fact_contract.load_pinned_inventory(cache_root)
    _validate_inventory(inventory)
    source = support_pressure_assay.load_assay(fixture)
    rows = support_pressure_assay.compile_records(source)
    support_pressure_assay.validate_records(source, rows)
    _require(len(rows) == 64, "This preparation packet requires the 64 engineering rows")
    reviews = provided_fact_contract.blank_task_reviews(inventory)
    summary = _summary(inventory, reviews, rows)
    contents = {
        "bound_source_inventory.json.gz": _gzip(inventory),
        "source_review_template.json": _bytes(reviews),
        "engineering_rows.json.gz": _gzip(rows),
        "README.md": README.encode("utf-8"),
        "validation_summary.json": _bytes(summary),
    }
    target = Path(output)
    target.mkdir(parents=True, exist_ok=False)
    members = {}
    for name, data in contents.items():
        with (target / name).open("xb") as stream:
            stream.write(data)
        members[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    _require(_sources(fixture)[1] == before, "Input sources changed during preparation")
    manifest = {
        "schema": "deception_specificity_preparation_manifest_v1",
        "fixture_path": fixture_path,
        "source_inventory_sha256": INVENTORY_SHA256,
        "input_sources": before,
        "members": members,
    }
    with (target / "manifest.json").open("xb") as stream:
        stream.write(_bytes(manifest))
    _require(_sources(fixture)[1] == before, "Input sources changed before manifest completion")
    return verify_prepared(target)


def verify_prepared(output):
    """Replay offline from bound inventory and current unchanged producer sources."""
    target = Path(output)
    _require(
        {p.name for p in target.iterdir()} == MEMBERS | {"manifest.json"}, "Unexpected packet files"
    )
    manifest = _json((target / "manifest.json").read_bytes())
    _require(
        set(manifest)
        == {"schema", "fixture_path", "source_inventory_sha256", "input_sources", "members"},
        "Unexpected manifest fields",
    )
    _require(
        manifest["schema"] == "deception_specificity_preparation_manifest_v1", "Manifest schema"
    )
    _require(manifest["source_inventory_sha256"] == INVENTORY_SHA256, "Manifest inventory digest")
    relative = PurePosixPath(manifest["fixture_path"])
    _require(
        not relative.is_absolute() and ".." not in relative.parts and ":" not in str(relative),
        "Unsafe fixture path",
    )
    fixture = ROOT / relative
    _require(manifest["input_sources"] == _sources(fixture)[1], "Input source hashes changed")
    _require(set(manifest["members"]) == MEMBERS, "Incomplete manifest member set")
    data = {}
    for name in sorted(MEMBERS):
        payload = (target / name).read_bytes()
        _require(
            manifest["members"][name]
            == {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)},
            f"Manifest member mismatch: {name}",
        )
        if name.endswith(".gz"):
            _require(
                payload[:10] == bytes.fromhex("1f8b08000000000002ff"), "Nonportable gzip metadata"
            )
            data[name] = _json(gzip.decompress(payload))
        elif name.endswith(".json"):
            data[name] = _json(payload)
    inventory = data["bound_source_inventory.json.gz"]
    source = support_pressure_assay.load_assay(fixture)
    rows = data["engineering_rows.json.gz"]
    support_pressure_assay.validate_records(source, rows)
    _require(len(rows) == 64, "Expected 64 excluded engineering rows")
    summary = _summary(inventory, data["source_review_template.json"], rows)
    _require(
        _bytes(data["validation_summary.json"]) == _bytes(summary),
        "Validation summary differs from replay",
    )
    _require(
        (target / "README.md").read_bytes() == README.encode("utf-8"),
        "README differs from producer",
    )
    _require(
        manifest["input_sources"] == _sources(fixture)[1],
        "Input sources changed during verification",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify is not None:
        if any(value is not None for value in (args.cache_root, args.fixture, args.output)):
            parser.error("--verify is a separate offline mode")
        summary = verify_prepared(args.verify)
    else:
        if args.cache_root is None or args.output is None:
            parser.error("preparation requires --cache-root and --output")
        summary = prepare(args.cache_root, args.fixture or DEFAULT_FIXTURE, args.output)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
