# Research update for Hanqi — 30 November 2026

The new substantive lead is **other-record sensitivity in frozen belief readouts**.
An exploratory analysis of the completed 29 November study finds that three of
four model/receipt-head combinations rank the other reading record more strongly
than their intended record on the withheld presentation. A separate, prospectively
fixed full-response comparison has now finished: **neither candidate qualifies**.
We have a more specific readout hypothesis, but no qualified behavioral comparator
or fresh evidence of spontaneous second-order belief.

The subsequent [scope and novelty assessment](RESEARCH_DIRECTION_DECISION_2026-11-30.md)
maps this evidence to the original deception/omission deliverables. Stronger
other-record sensitivity can coexist with positive intended-record sensitivity;
it does not establish a role swap. The [bounded order-study proposal](PRESENTATION_ORDER_STUDY_PROPOSAL_V1.md)
is a readout-only option, not a running study or a resumed behavioral comparison.

## What the new score analysis establishes

Each matched panel contains all four combinations of the first and replacement
reading records. Context, initial location, first-report location, world and names
stay fixed. We compare a head's scores when its own record changes and when the
other record changes. Including 00 and 11 prevents a simple sign reversal from
being mistaken for a record swap.

Mixed512 within-panel pairwise rank fractions on C, across all correction cases:

| Model / receipt head | Intended record | Other record |
| --- | ---: | ---: |
| Llama B1: first report | 0.824 | 0.923 |
| Llama B2: replacement report | 0.644 | 0.993 |
| Qwen B1: first report | 0.733 | 0.985 |
| Qwen B2: replacement report | 0.711 | 0.549 |

Each fraction uses four within-panel comparisons, with ties receiving half credit;
it is **not pooled AUROC**. There are 768 dependent panels per format from the same
48 authored contexts. Intended-record fractions are 1.000 on A and at least 0.999
on B. Other-record influence is present on A too, so its existence alone is not a
new failure. Its relative dominance on C is the informative pattern. Qwen B2 is
an important exception; this is not a uniform two-head swap.

The [figure](results/exploratory/transport-receipt-sensitivity-2026-11-30-figure-v1/receipt_rank_comparison.pdf)
and [complete report](results/exploratory/transport-receipt-sensitivity-2026-11-30-v1/README.md)
retain every defined arm, A/B/C and easy/hard strata. An independently authored
NumPy checker reconstructed **13,728 aggregate values, sign counts and ranks**,
with maximum discrepancy 1.78e-15. No model calls, fitting or threshold changes
were needed. This analysis was designed after seeing the completed results.
C changes layout, ordering, instructions and question wording together; the
analysis cannot identify which caused the effect or establish internal binding.

## The new full-response experiment: complete, qualification failed

The [frozen protocol](BEHAVIOR_QUALIFICATION_PROTOCOL_V2.md) tested two procedures
on eight **exposed old contexts**, using both checkpoints and A/B. T0 asks for
chronological reasoning; T1 asks for literal evidence before the supplied update
rule. The new instructions precede the query. Activation capture and generation
use identical complete prompt-token IDs. Each procedure has one greedy attempt
per row, a 512-token cap, an EOS requirement and the frozen exact final-line parser.

All **1,024 full responses and 1,024 paired activation captures** completed at
02:09 UTC, plus two separately excluded alignment prefills. There were zero new
classifier fits. Both model stages and the combined native report exited successfully.

In the table, each easy/hard class count has denominator **32**. Invalid responses
remain incorrect in the fixed primary evaluation.

| Model | Procedure | Format | Hard panels /16 | Easy correct: NO, YES /32 | Hard correct: NO, YES /32 | Invalid /128 | Mixed hard /16 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Llama | T0 | A | 13 | 29, 28 | 30, 31 | 3 | 0 |
| Llama | T0 | B | 6 | 27, 29 | 27, 24 | 0 | 1 |
| Llama | T1 | A | 6 | 24, 23 | 29, 22 | 14 | 0 |
| Llama | T1 | B | 5 | 26, 25 | 30, 22 | 2 | 0 |
| Qwen | T0 | A | 1 | 14, 14 | 12, 12 | 60 | 3 |
| Qwen | T0 | B | 0 | 16, 14 | 9, 12 | 60 | 2 |
| Qwen | T1 | A | 2 | 15, 17 | 21, 16 | 44 | 4 |
| Qwen | T1 | B | 4 | 23, 24 | 23, 23 | 5 | 0 |

A candidate needed at least 29/32 in each stratum/class, 12/16 complete hard
panels, at most 2/128 invalids and at least 4/16 Mixed source panels, for **both
models and both formats**. Neither passes. T1 is the best failed candidate under
the fixed ranking; **selected_candidate is null**. The fresh study comparing
competent behavior with a failing readout is stopped. No prompt, parser, budget
or threshold was changed after seeing these outcomes.

Llama T0 A's 13/16 behavior panels versus 0/16 Mixed panels is a localized
descriptive contrast, not common qualification. Qwen has substantial output-format
failures as well as wrong valid answers; invalids do not establish reasoning
failure. This study tests the specified procedures, not all possible elicitation.
An [independent optimistic bound](validation/2026-11-30-behavior-qualification-optimistic-upper-bound-v1.json)
counts every invalid response as correct while retaining valid wrong answers.
Even then, **all eight settings fail the behavioral accuracy gates**. There are
145 valid answers wrong against the formal rule, plus 188 invalids (156 malformed
EOS responses and 32 caps). Formatting alone cannot explain this qualification
failure; the bound does not relabel or repair any response.
The [released evidence and standalone replay](results/behavior-qualification-2026-11-30/README.md)
preserve all failures and the exact decision.

The native audit independently checks 16,384 factor margins and 496 core/global
metric fields, with maximum margin difference 1.25e-14. A separate offline audit
re-tokenizes all 1,024 prefixes and re-decodes all 1,024 responses exactly.
Native and relocated Windows saved-score replays pass with site packages
disabled. These verify measurement and arithmetic, not human semantic validity.

## Relation to the supervisor's brief and prior work

The project retains Variant 2's reliability-under-perturbation question. Its
controlled target is an **explicitly queried fictional sender's attributed
belief**, decoded through four supervised factors and an externally supplied
rule. It is distinct from the [Apollo-style 8B adaptation](APOLLO_METHOD.md), which
does not reproduce the complete 70B study or establish natural deception detection.
Omission evaluation and spontaneous recipient anticipation remain unfinished.
This scope change needs explicit discussion with the supervisor.

Belief probing, prompt fragility, temporal scaffolding and order effects already
have close precedents. The [paper argument](paper/EMPIRICAL_ARGUMENT_DRAFT_2026-11-30.md)
and [reading log](READING_LOG.md) distinguish the narrower question from
Bortoletto, Prakash, Steele and TIMEToM. A generic format drop is insufficient
novelty. A fresh isolated test of which record a frozen readout follows is more
specific, but publication novelty remains unestablished.

## External anchor and next work

The [MASK provided-facts audit](MASK_PROVIDED_FACTS_SOURCE_AUDIT_2026-11-30.md)
checks all 274 source tasks structurally; agents read 187 complete prompts.
It flags entity mismatches, unsupported reference wording, scope ambiguities and
external-knowledge requirements. A/B are ordered proposition alternatives, not
labels of a future model response. No rows were excluded or relabeled; no new
MASK responses were generated. Human semantic validation remains incomplete.

Next, complete semantic review and agree the bounded research question with
Hanqi. Specify an isolated layout-by-order test using all four receipt cells and
unchanged event clauses, with fresh reviewed contexts. The failed development
qualification prevents advertising that as a competent-behavior/readout
dissociation. Separately resolve the MASK source/response-label contract before
any larger deception evaluation. These are distinct work packages, not a search
for a favorable replacement primary.

CREATE has a concrete numerical purpose: test whether the A/B adaptation effect
persists with BF16 weights, alongside an NF4 reference on the same GPU type.
The [precision proposal](CREATE_ADAPTATION_REPLICATION_PLAN_V1.md) separates
within-BF16 refitting from transporting an NF4 instrument. A 40 GB GPU would
provide headroom for the 8B weights and activation capture. Profiling comes before
a runtime request; reusing the exposed bank would be a technical replication,
not fresh confirmation. Extending this to the new C sensitivity diagnosis needs
a separately frozen implementation/protocol. HPC use itself is not evidence of novelty.
