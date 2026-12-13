# Known-format repair does not give reliable withheld-format transfer

The full 29 November 2026 study is complete: **29,952 latent prefixes**, **3,072
fresh prose generations**, both checkpoint analyses and both independent audits.
Collection ended at 21:20:27 UTC; the complete audited worker exited at 21:22:42.
Reporting and native portable replay finished at 21:23:13. The source was frozen
at `91dff7df37950798e87ecb4ad22cde13469cbd3f` before fresh measurements.

| Complete hard panels | Llama 3.1 8B | Qwen 2.5 7B |
| --- | ---: | ---: |
| Known B, A512 → Mixed512 | 4 → **208/384** | 4 → **147/384** |
| Withheld C, A512 → Mixed512 | 0 → **4/384** | 2 → **8/384** |
| Paired Mixed C minus B | −53.13 pp [−60.16, −46.09] | −36.20 pp [−41.41, −30.99] |

The original primary stays visible: Llama C Mixed minus A512 is **+1.04 pp
[+0.26, +2.08]**. Qwen's named secondary is +1.56 pp [+0.00, +3.12]. These tiny
differences do not establish useful C transfer: absolute Mixed completion is
1.04% and 2.08%. No outcome-dependent refitting or prompt rescue was performed.

The models share **48 fresh authored context clusters**, not 96 independent
contexts or 29,952 independent narratives. Intervals use the predefined 10,000
paired whole-context bootstrap draws, conditional on the fixed instruments,
checkpoints, templates, authored bank and single C renderer.

## Read the evidence

- [Hanqi briefing and critical interpretation](../../HANQI_RESEARCH_UPDATE_2026-11-29.md).
- [Byte-exact generated results brief](report/HANQI_SUMMARY.md),
  [complete report summary](report/summary.json), and [vector figure](report/transport.pdf).
- [Llama complete declared metrics](analysis/llama/results.json),
  [Qwen metrics](analysis/qwen/results.json), and [prose metrics](analysis/prose/results.json).
- [Independent latent audit](audit/latent/audit_receipt.json),
  [independent raw prose audit](audit/prose/audit_receipt.json), and
  [old qualification audit](qualification/audit_receipt.json).
- [Four editable slides](../../../presentations/progress2-transport-2026-11-29/Progress-2-fresh-context-transport.pptx)
  and [PDF](../../../presentations/progress2-transport-2026-11-29/Progress-2-fresh-context-transport.pdf).
- [Frozen protocol](../../TRANSPORT_EXECUTION_PROTOCOL_V1.md),
  [outcome-neutral interpretation guide](../../TRANSPORT_INTERPRETATION_GUIDE_2026-11-29.md),
  and [collection receipt](../../validation/2026-11-29-transport-result-collection-v1.json).

## Reproduce the saved-score metrics without either model

```sh
uv run --locked python docs/results/transport-2026-11-29/replay/replay_transport.py --bundle docs/results/transport-2026-11-29/replay --output .cache/new-transport-replay.json
```

Use a fresh output filename. The standalone [replay bundle](replay/README.md)
requires Python 3.11+ and NumPy only and works after relocation. It reconstructs
both checkpoints' metrics, qualification selection, raw prose parsing and paired
intervals before parsing saved result numbers. Native Linux and relocated Windows
replay passed; maximum cross-platform numeric discrepancy was **2.22e−16**.

This is saved-score metric replay using the previously audited helper snapshots,
not a third independent audit or model/activation reproduction. The native
auditor separately reconstructed **1,128,192 prediction scalars** from frozen
maps and saved features, with zero margin difference. It checked 163,722 numeric
and 150,998 exact latent metric values. Raw prose auditing reparsed 3,584 records
(512 qualification plus 3,072 fresh). Current audit receipt inputs retain native
paths as provenance, not portable replay dependencies.

The [frozen instruments](instruments/) retain settings, coefficients and original
fit manifests. Full activation vectors, prompts/token journals and model weights
are **not** in this compact Git export; native evidence remains preserved under
`/home/adirj/kcl-latent-probes-runs/`. The replay manifest identifies included
members and hashes referenced native artifacts.

## Limits that remain part of the result

Human semantic review is incomplete. Both fixed prose candidates failed the old
A/B qualification gate; selected R1 remains **unqualified**, scoring 17/384 B
and 3/384 C panels. These comparisons do not establish superiority over a capable
neural text monitor or unique information from activations.

C jointly changes archive presentation, ordering, instructions and question
wording. The result establishes unreliability under that package, not which
component causes it or absence of belief information elsewhere in the model.
Four supervised factors and an external rule do not demonstrate the model's
internal belief algorithm, spontaneous anticipation or natural deception detection.

Llama's C strict first-token score is zero because the top token is `To` on all
hard cases. Preserve that specified metric; no full-answer generation or
alternative-token rescue was run. It is not evidence that every full answer
would be wrong. All original primaries, failed controls and source changes remain.
