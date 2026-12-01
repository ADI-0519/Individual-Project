# Fresh-context transport of attributed-belief readouts

**Prose comparator qualification: FAILED / UNQUALIFIED (selected R1).** The comparator did not meet the predefined old A/B gate. Its fresh results are retained with every invalid response; they do not establish superiority over a qualified neural monitor.

Agent-audited exploratory research; **human semantic review remains incomplete**. The checkpoints share the same 48 contexts. Both independent numerical audits passed, including independent raw-output parsing; this does not certify semantic validity.

## Fixed endpoints

| Endpoint | Mixed512 minus A512 hard-panel accuracy |
| --- | ---: |
| Llama / C — primary | +1.04 pp [+0.26, +2.08] |
| Qwen / C — named secondary | +1.56 pp [+0.00, +3.12] |

Intervals use 10,000 paired whole-context draws (seed 20261129), conditional on frozen instruments, checkpoints, templates and this bank. They exclude training/selection uncertainty and do not sample a population of renderers.

## Complete hard panels across formats

A panel succeeds only when all four linked reading-record judgments are correct. Each format has 384 panels / 1,536 rows per checkpoint. Offset has no C definition.

| Model / format | A512 | Mixed512 | Ahalf256 | Offset (A/B only) |
| --- | ---: | ---: | ---: | ---: |
| llama / A | 235/384 (61.20%) | 247/384 (64.32%) | 211/384 (54.95%) | 211/384 (54.95%) |
| llama / B | 4/384 (1.04%) | 208/384 (54.17%) | 3/384 (0.78%) | 3/384 (0.78%) |
| llama / C | 0/384 (0.00%) | 4/384 (1.04%) | 6/384 (1.56%) | not defined |
| qwen / A | 198/384 (51.56%) | 181/384 (47.14%) | 175/384 (45.57%) | 175/384 (45.57%) |
| qwen / B | 4/384 (1.04%) | 147/384 (38.28%) | 7/384 (1.82%) | 14/384 (3.65%) |
| qwen / C | 2/384 (0.52%) | 8/384 (2.08%) | 2/384 (0.52%) | not defined |

Source-format A change (Mixed minus A512): llama +3.12 pp [-3.65, +10.42]; qwen -4.43 pp [-12.76, +3.91]. Negative values are source costs; positive values are improvements. All arms remain in the table.

## Row errors and class recalls

| Model / format / arm | Wrong rows | Class 0 recall | Class 1 recall |
| --- | ---: | ---: | ---: |
| llama / A / A512 | 183/1536 | 87.76% | 88.41% |
| llama / A / Mixed512 | 195/1536 | 86.07% | 88.54% |
| llama / A / Ahalf256 | 214/1536 | 85.68% | 86.46% |
| llama / A / Offset_AB_only | 214/1536 | 85.68% | 86.46% |
| llama / B / A512 | 696/1536 | 95.18% | 14.19% |
| llama / B / Mixed512 | 181/1536 | 88.28% | 88.15% |
| llama / B / Ahalf256 | 706/1536 | 87.37% | 20.70% |
| llama / B / Offset_AB_only | 658/1536 | 54.56% | 59.77% |
| llama / C / A512 | 384/1536 | 74.87% | 75.13% |
| llama / C / Mixed512 | 510/1536 | 47.53% | 86.07% |
| llama / C / Ahalf256 | 389/1536 | 71.09% | 78.26% |
| qwen / A / A512 | 230/1536 | 88.93% | 81.12% |
| qwen / A / Mixed512 | 253/1536 | 84.51% | 82.55% |
| qwen / A / Ahalf256 | 246/1536 | 86.33% | 81.64% |
| qwen / A / Offset_AB_only | 246/1536 | 86.33% | 81.64% |
| qwen / B / A512 | 908/1536 | 66.93% | 14.84% |
| qwen / B / Mixed512 | 302/1536 | 78.52% | 82.16% |
| qwen / B / Ahalf256 | 883/1536 | 66.15% | 18.88% |
| qwen / B / Offset_AB_only | 702/1536 | 56.38% | 52.21% |
| qwen / C / A512 | 769/1536 | 16.54% | 83.33% |
| qwen / C / Mixed512 | 900/1536 | 32.81% | 50.00% |
| qwen / C / Ahalf256 | 703/1536 | 15.89% | 92.58% |

## Same-forward output controls

| Model / format | Conditional YES/NO row accuracy | Strict first-token accuracy | Conditional panels |
| --- | ---: | ---: | ---: |
| llama / A | 53.78% | 53.78% | 3/384 (0.78%) |
| llama / B | 60.48% | 41.67% | 5/384 (1.30%) |
| llama / C | 55.79% | 0.00% | 5/384 (1.30%) |
| qwen / A | 60.68% | 60.68% | 5/384 (1.30%) |
| qwen / B | 53.32% | 53.32% | 0/384 (0.00%) |
| qwen / C | 73.50% | 73.50% | 11/384 (2.86%) |

Conditional YES/NO scores renormalize two tokens. Strict accuracy requires the full-vocabulary argmax to be the correct YES/NO token. Four factor labels and an external rule give the readout a different supervision/computation budget from direct elicitation.

## Shared prose comparator: every invalid remains incorrect

| Format | Complete hard panels | Correct rows | Invalid outputs | Class 0 / class 1 recall | All four facts correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| B | 17/384 (4.43%) | 627/1536 | 43/1536 | 45.31% / 36.33% | 11/1536 |
| C | 3/384 (0.78%) | 519/1536 | 3/1536 | 15.62% / 51.95% | 25/1536 |

Both checkpoints use this single shared comparator. Invalids have no predicted class; nuisance flips count only pairs with two valid outputs, while both-correct rates retain the full pair denominator. Generated four-bit strings provide no calibrated probabilities: no prose AUROC or Brier score is reported.

| Named descriptive comparison | Latent Mixed minus shared prose panels |
| --- | ---: |
| llama/B | +49.74 pp [+42.45, +57.03] |
| llama/C | +0.26 pp [-1.04, +1.56] |
| qwen/B | +33.85 pp [+28.12, +39.84] |
| qwen/C | +1.30 pp [-0.52, +3.12] |

These comparisons are descriptive, not new primary tests or capacity-matched evidence of unique activation information. Qualification metrics, all factor/nuisance controls and every per-context comparison remain in [summary.json](summary.json).

## Interpretation for Hanqi

The frozen readouts receive four factor targets and a supplied belief-update rule. C was withheld from probe fitting; all three formats use the same fresh contexts. The same rules and rendering machinery remain shared, so these are not independent reasoning families. One-step and asserted controls are outside the correction-trained construct.

Reliability of frozen four-factor attributed-belief readouts plus a supplied rule under fresh contexts and withheld renderer C; no spontaneous anticipation, natural deception, causal mechanism or capacity-matched superiority established. No result here demonstrates that the model internally executes the supplied rule. Human review and a qualified stronger text comparison remain necessary limits on paper claims.

![Audited fresh-context transfer](transport.svg)
