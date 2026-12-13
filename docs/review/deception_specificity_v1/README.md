# Deception-specificity preparation packet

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
