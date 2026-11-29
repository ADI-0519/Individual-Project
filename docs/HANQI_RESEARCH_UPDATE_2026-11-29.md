# Hanqi update: repair repeats, but withheld-format reliability fails

**29 November 2026 — completed results, not a proposed experiment.**

We have finished a fresh, prospectively fixed evaluation of the existing
attributed-belief readouts on Llama 3.1 8B Instruct and Qwen 2.5 7B Instruct.
All **29,952 latent prefixes and 3,072 fresh prose generations** completed.
Both independently authored audits passed, and relocated Windows replay agreed
with all declared metrics to numerical precision. No new classifier was fitted.

The same 48 new contexts were rendered as A, B and C. A/B were known to the
previous fitting procedures; C was withheld from fitting and prose-policy
selection. The question concerns what a fictional sender attributes to a reader
from accepted reading records, which need not disclose the reader's actual
private access. Four supervised factors feed an externally supplied update rule.

## Main finding

**Mixed-format fitting substantially repairs known-format readouts on fresh
contexts, but the frozen instruments remain unreliable under the withheld
presentation.**

| Hard complete panels | Llama | Qwen |
| --- | ---: | ---: |
| Known B: A512 → Mixed512 | 4 → **208/384 (54.17%)** | 4 → **147/384 (38.28%)** |
| Withheld C: A512 → Mixed512 | 0 → **4/384 (1.04%)** | 2 → **8/384 (2.08%)** |
| Paired Mixed C minus B | **−53.13 pp** [−60.16, −46.09] | **−36.20 pp** [−41.41, −30.99] |

A panel requires all four linked reading-record judgments to be correct. Mixed
performs worse on C than B in 46/48 Llama and 45/48 Qwen contexts; no context
improves. The specified Llama primary, C Mixed minus A512, remains **+1.04 pp
[+0.26, +2.08]**. Its small positive difference must not be described as useful
transfer when absolute performance is 4/384. Qwen's named secondary is +1.56 pp
[+0.00, +3.12]. Intervals use 10,000 paired whole-context draws, conditional on
the frozen study and this bank; the checkpoints share the same 48 contexts.

## Why the diagnostics matter

The failure is not solely the stricter panel metric. On C, Mixed row accuracy
is **66.80% versus A512's 75.00% for Llama**, and **41.41% versus 49.93% for
Qwen**. Llama A512's apparently respectable 75% conceals exactly three correct
cells in every panel and zero complete panels; its second-reading head predicts
one on every C-hard case. High row accuracy alone would conceal this failure.

Mixed C judgments also flip under an irrelevant world change in **288/768
Llama pairs and 286/768 Qwen pairs**, despite unchanged targets. Reading-record
ranking weakens: pooled C factor AUROCs are .709/.586 for Llama and .640/.579
for Qwen. Other heads retain strong ranking but have displaced fixed boundaries.
The pattern includes both threshold mismatch and weak discrimination; it does
not identify a single geometric cause or prove that information is absent.

C easy-correction panels are also poor (0/384 Llama; 20/384 Qwen). One-step C
controls complete 29/384 for both models. Fresh source-A changes are **+3.12 pp
for Llama and −4.43 pp for Qwen**, with both intervals crossing zero. We should
not describe the earlier bank's source cost as an established repeated effect.

The selected prose extractor **failed qualification** and remains unqualified.
Its fresh B/C panel scores are 17/384 and 3/384. Beating it does not establish
superiority over a capable neural monitor. Llama's C direct strict first-token
score is zero because every hard case's top token is `To`; the continuation was
not generated. This is a response-format component, not proof that full answers
would all be wrong.

## Contribution, scope and next decision

This is substantial evidence about the reliability of a specified readout. It
is not a discovery that second-order belief exists in language models. Belief
probe brittleness, style augmentation and recursive belief mechanisms already
have close precedents, reviewed in the [interpretation guide](TRANSPORT_INTERPRETATION_GUIDE_2026-11-29.md).
The potential paper argument is the controlled gap between known-format repair
and withheld-package reliability, with linked counterfactual judgments and
independent reconstruction. Publication novelty still needs assessment.

We retain Variant 2's distribution-shift question but have changed its measured
target from deceptive-versus-honest behaviour to an explicitly queried
attributed reader state. This scope change needs an explicit discussion with
the supervisor. The study does not establish spontaneous anticipation, internal
use of our supplied rule, a complete Apollo reproduction or natural omission
deception detection.

Next, prioritize independent human semantic review and a genuinely qualified
text comparison developed separately from these exposed outcomes. C changes
archive layout, event ordering, instructions and question wording together; a
separately frozen study could cross those components to localize the failure.
Refitting or prompt changes on this bank cannot make it fresh confirmation.

CREATE would enable a matched BF16 precision check: the local 16 GB GPU cannot
hold an 8B model's roughly 16 GB of BF16 weights plus inference state. A shared
40 GB A100 can accommodate the intended comparison. This is a proposed numerical
robustness check, with profiling before allocation, not evidence of novelty or
a completed replication. See the [existing CREATE plan](CREATE_ADAPTATION_REPLICATION_PLAN_V1.md).

[Complete evidence and replay](results/transport-2026-11-29/README.md) ·
[Vector figure](results/transport-2026-11-29/report/transport.pdf) ·
[Editable four-slide update](../presentations/progress2-transport-2026-11-29/Progress-2-fresh-context-transport.pptx) ·
[Slide PDF](../presentations/progress2-transport-2026-11-29/Progress-2-fresh-context-transport.pdf)
