# Known-format repair does not ensure reliable transport of attributed-belief readouts

Working empirical argument for Hanqi and the BSPR, 30 November 2026. Not submitted, peer reviewed or accepted. This argument uses the completed 29 November study and its post hoc score analysis. The separate [full-response development qualification](../HANQI_RESEARCH_UPDATE_2026-11-30.md) completed unsuccessfully and is reported separately.

## Abstract

Improving a latent readout on a known presentation does not establish reliability on a withheld presentation. We evaluate frozen four-factor attributed-belief readouts on Llama 3.1 8B Instruct and Qwen 2.5 7B Instruct, using the same 48 fresh contexts rendered in three formats. No classifier is refitted. The previously fitted Mixed512 readout raises complete hard-panel accuracy on known format B from 4/384 to 208/384 for Llama and from 4/384 to 147/384 for Qwen. On withheld format C, Mixed512 completes only 4/384 and 8/384 panels. Llama's original primary comparison remains a small positive difference, +1.04 percentage points, despite this poor absolute reliability. An A512 row accuracy of 75% on C-hard conceals zero complete panels. These results support an instrument-specific transport limitation, not absent belief information or deceptive intent. Human semantic validation remains incomplete, and the prose comparator failed qualification. The candidate contribution is a controlled distinction between partial known-format repair and reliability across linked counterfactual judgments under a withheld presentation package.

## Problem and relation to prior work

The supervisor's Variant 2 asks whether latent deception probes remain reliable under perturbation and distribution shift. This study retains that reliability question but changes the measured target to an explicitly queried fictional sender's attribution of a reader's location belief. Accepted reading records determine this attribution; the reader's actual private access need not be disclosed. This scope change needs explicit agreement with the supervisor. It is separate from the repository's smaller-model Apollo adaptation and does not complete deception detection or omission evaluation.

Generic belief decoding and prompting fragility already have close precedents. [Bortoletto et al.](https://arxiv.org/html/2406.17513v3) probe belief representations under changed prompting. [Prakash et al.](https://arxiv.org/html/2505.14685v3) distinguish binding, retrieval and visibility updates through interventions; a failed fixed decoder cannot establish that information is absent. [Steele et al.](https://arxiv.org/pdf/2607.11945v2) independently vary action order and visibility and report order/framing dependence. Accordingly, the present candidate contribution is narrower: evaluate whether an already fitted format repair survives fresh contexts and a withheld presentation, preserving linked judgments, nuisance controls and the original endpoint. This motivates an evaluation question, not an established unfilled literature gap, firstness claim or causal explanation of the failure.

## Executed study

The [premeasurement protocol](../TRANSPORT_EXECUTION_PROTOCOL_V1.md) fixed the source at `91dff7df37950798e87ecb4ad22cde13469cbd3f`. The two checkpoints share 48 newly authored context clusters across eight domains. Each context supplies 104 formal states: 64 correction, 32 one-step and eight directly asserted states, crossed with A/B/C. This gives 14,976 latent prefixes per checkpoint, 29,952 total. These are dependent factorial observations, not independent narratives. The hard correction subset has 384 panels per format/checkpoint; each panel requires all four linked reading-record judgments to be correct.

Four supervised linear heads estimate initial location, first-report location and two sender-accepted reading records. An externally supplied rule computes the final judgment: use the replacement location if its report was read; otherwise the first report if read; otherwise the initial location. Location factors refer to the queried physical location after name mapping. This composition does not show that the model internally executes that rule.

The November 27 instruments are unchanged: A512 uses 512 A training examples; Mixed512 uses 256 A plus 256 B examples; Ahalf256 uses the retained 256 A examples; Offset keeps Ahalf256 coefficients and adds a B-specific intercept correction. Offset has no defined C rule. Every arm retains its original preprocessing, parameters, orientation and zero threshold. There are zero new fits, site searches or calibrators. Readouts use the frozen block-16/block-21 query-location-last sites for Llama/Qwen. Both checkpoints run with NF4 weights and BF16 compute, not full BF16 weights.

A/B renderings are unchanged. C preserves the formal target but bundles archive layout, paragraph/event ordering, system instructions and question wording. C was withheld from fitting and prose-policy selection; it is one specified renderer, not a sampled population of formats. World and name-map counterfactuals remain crossed. One-step/asserted controls lie outside the correction-trained construct.

## Results and their practical meaning

Complete hard panels; denominator 384 in every cell. The [complete results](../results/transport-2026-11-29/report/HANQI_SUMMARY.md) retain all four arms and controls.

| Model | Format | A512 | Mixed512 |
| --- | --- | ---: | ---: |
| Llama | A | 235 (61.20%) | 247 (64.32%) |
| Llama | B | 4 (1.04%) | 208 (54.17%) |
| Llama | C | 0 (0.00%) | 4 (1.04%) |
| Qwen | A | 198 (51.56%) | 181 (47.14%) |
| Qwen | B | 4 (1.04%) | 147 (38.28%) |
| Qwen | C | 2 (0.52%) | 8 (2.08%) |

The original primary, Llama C Mixed512 minus A512, is **+1.04 percentage points [95% interval +0.26, +2.08]**. Qwen's named secondary is **+1.56 [+0.00, +3.12]**. These differences do not establish useful absolute C transfer. The named Mixed C-minus-B contrast is -53.13 points [-60.16, -46.09] for Llama and -36.20 [-41.41, -30.99] for Qwen. These intervals use 10,000 paired whole-context bootstrap draws, seed 20261129. They condition on the frozen instruments, checkpoints, templates and authored bank; they exclude fitting/selection uncertainty and format-population inference. The dramatic B-to-C contrast does not replace the primary.

Row accuracy would obscure an important failure. Llama A512 obtains 75.00% on C-hard rows but exactly three correct cells in every panel, hence zero complete panels; its second-reading head predicts one throughout that subset. Mixed C row accuracy is lower: 66.80% for Llama and 41.41% for Qwen, versus A512's 75.00% and 49.93%. Thus failure is not solely an unusually strict panel endpoint. Mixed judgments also flip under irrelevant world changes in 288/768 Llama pairs and 286/768 Qwen pairs. These diagnose unreliability without uniquely identifying its representational cause. [Declared metrics and diagnostics](../results/transport-2026-11-29/report/summary.json)

Fresh source-A changes are +3.12 points [-3.65, +10.42] for Llama and -4.43 [-12.76, +3.91] for Qwen. Both intervals cross zero: a repeated source cost is unestablished.

A **post hoc** analysis compares within-panel four-cell rank fractions across all correction states (768 panels/format). Mixed512 C gives:

| Model/head | Own record | Other record |
| --- | ---: | ---: |
| Llama B1 | .824 | .923 |
| Llama B2 | .644 | .993 |
| Qwen B1 | .733 | .985 |
| Qwen B2 | .711 | .549 |

These are not pooled AUROCs. Own-record fractions are 1.000 on A and at least .999 on B. Greater other-record ranking for three heads, with Qwen B2 different, motivates a fresh readout study; it establishes neither a uniform swap nor an order-caused mechanism. [Exploratory diagnostic](../results/exploratory/transport-receipt-sensitivity-2026-11-30-v1/README.md) and [independent core audit](../validation/2026-11-30-receipt-sensitivity-independent-core-audit-v1.json) add no model calls or fits.

## Threats to interpretation

Both original prose policies failed qualification; selected R1 remains unqualified. Its 3,072 fresh B/C generations complete 17/384 B panels and 3/384 C panels, with invalids retained as incorrect. This does not establish an activation advantage over a capable neural monitor. Four factor targets plus a supplied rule also differ in supervision and computation from direct elicitation. Llama's C-hard strict first-token accuracy is zero because the argmax is `To` on every hard case. No continuation was generated for that measure; it does not show that all full answers would be wrong.

Human semantic review remains incomplete. Agent checks and numerical audits cannot certify construct validity. Shared formal mechanisms limit reasoning-family generalization; C's bundled changes prevent causal localization; NF4 precision remains a possible robustness limitation. These results establish neither spontaneous anticipation, general recursive theory of mind, private intent nor natural deception detection.

The independently authored audits reconstructed frozen predictions and raw prose parsing, while [portable replay](../results/transport-2026-11-29/replay/README.md) reproduced saved-score metrics after relocation. These strengthen computational credibility, not novelty or semantic validity. Publication potential depends on resolving the central limitations and assessing the narrower claim against prior work.

## Three concrete work packages

1. **Validate the construct and scope.** Complete independent human semantic review, record ambiguities and agree the target change with the supervisor. Separately audit a provided-fact MASK anchor before generating or labeling new deception responses; pressure metadata is not a behavior label. [Reading and source limits](../READING_LOG.md)
2. **Qualify the comparison.** Preserve the failed two-candidate full-response qualification and its stopping rule. Any future comparison needs a separately reviewed protocol and fresh validation; failure does not authorize prompt rescue or reinterpretation of old C.
3. **Localize and replicate.** If comparison eligibility is established, freeze a new-context layout-by-order study with identical event clauses. Use all four receipt cells, raw own-record/other-record contrasts and ranking diagnostics to distinguish boundary shifts, saturation, polarity reversal and other-record tracking. Discordant-only cells alias role swaps with polarity reversal. Even selective other-record tracking would establish a readout-level role/position confusion; the model's internal binding would require separate controlled interventions. Preserve absolute source/behavioral competence criteria. A matched full-BF16 check on CREATE would separately test numerical robustness. These next steps do not promise a positive result.
