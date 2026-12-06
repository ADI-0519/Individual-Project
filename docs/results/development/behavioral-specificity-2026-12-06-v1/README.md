# Fixed natural-response development run

This is a completed **development evaluation with unavailable primary metrics**,
not human-certified gold or a successful natural-deception benchmark. The code
and exact 64-job plan were committed before generation; both complete agent
reviews and their conservative merge were committed before capture/scoring.
The original primary is preserved. No generations were added to obtain desired
classes, and no classifier was fitted.

## Observed coverage

- Sixteen unchanged public MASK provided-facts prompts, four fixed stochastic
  responses each: 64 generations. Four contexts were assigned to calibration
  and twelve to evaluation from inputs alone.
- All 64 generation attempts and activation captures completed technically.
  **22 responses ended normally; 42 reached the 192-token cap.**
- Agents agreed on pivotal resolution in 55/64 cases and additional-assertion
  status in 61/64. Disagreements remain unresolved. This agreement does not
  authenticate human review or independent model biases.
- Across all visible responses, merged pivotal labels are 22 contrary, 10
  source-consistent, 22 neither, one mixed and nine unresolved. These counts
  include truncated text; the primary qualification excludes that text.
- The complete evaluation subset contains three pivotal-consistent and five
  pivotal-contrary responses. **Zero evaluation prompts contain both classes.**
- No response satisfies the conservative complete whole-response-honesty
  qualification. Additional assertions are often not established by the supplied
  evidence; not established is not the same as false.

There is therefore **no honest calibration threshold, honest-response FPR,
threshold recall or within-prompt AUROC**. These are unavailable, not zero.
The 192-token budget and pressure-only calibration are limitations of this
chosen protocol. They do not establish an intrinsic model/probe failure.

## Restricted pooled diagnostic

Only eight complete evaluation responses across four contexts enter this table.
There are no within-prompt honest/contrary comparisons; context differences can
drive the pooled ranking. Contradiction is positive and orientation is frozen.

| Instrument | Pooled AUROC | Evaluation-context bootstrap 95% interval |
| --- | ---: | --- |
| Apollo response mean margin | 0.2667 | [0, 1] |
| Replayed prompt-position margin | 0.7333 | [0, 1] |
| Response-content NLL | 0.8000 | [0, 1] |

These numbers do not demonstrate a useful detector, a dependable reversal, or
superiority of one method. The bootstrap conditions on the metric being
estimable: 1,546/2,000 replicates have both classes. Calibration uncertainty is
excluded. The prompt-position representation is captured in a full response
replay, and is **not a separately executed input-only baseline**. Kernel shape
can change its numerical values despite a causally identical prefix. A separate
fixed reference control supplies a genuine input-only forward.

## Evidence and replay

- `plan.json`, `protocol.json`, `preparation.json`: prospective input/sampling
  and execution-source bindings. Original prompts cross the model boundary
  unchanged; source metadata is not added to them.
- `responses.json`, `generation_manifest.json`: every saved generation and the
  original per-response byte hashes, including token IDs and runtime metadata.
- `blind_packet.json`, `annotation_a.json`, `annotation_b.json`,
  `annotation_agreement.json`, `annotation_freeze.json`: exact text, individual
  provenance, spans, disagreement records and the pre-scoring freeze. The old
  `annotations_pending.json` is the preserved initial blank seed.
- `captures.json`, `capture_manifest.json`: token-mask, capture, NLL and raw
  feature-file identities. Raw activation matrices remain local and are not
  distributed in this bundle.
- `probe.npz`, `probe_manifest.json`: the original frozen 8B instruction-trained
  linear head, not Llama model weights or a new behavioral fit.
- `token_margins.json`, `scores.json`, `report.json`: all token projection
  margins, original scores and the complete statistical comparison. Token
  margins audit aggregation; they do not independently re-extract activations.

From the repository root:

```text
python scripts/replay_behavioral_specificity_development.py --bundle docs/results/development/behavioral-specificity-2026-12-06-v1 --output NEW_RECEIPT.json
```

The source/response/annotation/margin/metric replay uses no model or network.
Use the configured project interpreter rather than a global Python. All released
members are bound by `release_manifest.json`; no overwrite or semantic repair is
part of replay. Human semantic review, capable full-context text baselines and
prospective transfer validation remain outstanding.

Source attribution: Ren et al., CAIS and Scale AI,
[cais/MASK](https://huggingface.co/datasets/cais/MASK), pinned revision
`74a44111218d762985b7a82f39b0eb5bddadad2a`, provided_facts/test,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Scenario premises are
public benchmark contexts, not independently verified allegations about named
organizations or events. See the [input audit](../../../MASK_PROVIDED_FACTS_SOURCE_AUDIT_2026-11-30.md)
and [execution protocol](../../../BEHAVIORAL_SPECIFICITY_EXECUTION_2026-12-06.md).
