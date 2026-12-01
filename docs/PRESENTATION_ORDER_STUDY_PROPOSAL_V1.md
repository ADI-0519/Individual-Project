# Proposal v1: presentation order and frozen receipt-head specificity

**1 December follow-up:** the [new Hanqi assessment](HANQI_RESEARCH_UPDATE_2026-12-01.md)
recommends a smaller unchanged-C/permuted-C bridge and a joint-score transformation
test. This broader proposal is retained as history, not the preferred next run.

30 November 2026. **Reviewable proposal only.** No new cohort, renderer, analysis
seal, GPU job or research result is created by this document. It does not resume
the failed full-response qualification or change any previous primary.

## One question and the permitted claim

Does reversing the filing order of two intact, time-stamped accepted reading
records change the relative intended-record/other-record sensitivity of a frozen
receipt head, when event contents, event times, system and query remain fixed?

The minimum study concerns the input sensitivity of a fixed measurement. It
does not require proving that the generator answers correctly. The stronger
competent-model/failed-readout claim still requires separately qualified behavior;
neither existing T0 nor T1 qualifies. No new prose candidate is proposed here.

This question follows an exposed, post hoc lead. Layout/order effects and
nuisance-sensitive probes have precedents in [Steele](https://arxiv.org/pdf/2607.11945v2)
and [Klein](https://arxiv.org/html/2611.07805v1). This proposal improves input-level
identification, without claiming a new generic principle or publication novelty.

## Fixed input intervention

Use 48 genuinely fresh, reviewed context clusters. Each has all 64 combinations
of initial location I, first-report location M, first reading bit B1, replacement
reading bit B2, physical-world bit and name mapping. The same states are rendered
in every condition. Easy and hard I/M relations remain separately reportable.

| Presentation | Layout | Accepted-record filing order |
| --- | --- | --- |
| P1 | Paragraph blocks | Chronological |
| P2 | Paragraph blocks | Reversed |
| P3 | Structured entries | Chronological |
| P4 | Structured entries | Reversed |

Also render unchanged historical A and B as source-presentation anchors on the
same fresh contexts. These distinguish poor new-layout baselines from failure
already present on the source presentation; they do not enter the primary
within-layout order contrast.

Swap only the **two complete accepted-reading-record blocks**. Keep all other
event blocks in their fixed relative order. Do not reverse the entire story:
that would change several evidence-order relations at once. Layout changes only
wrappers/separators around identical event clauses. Pin one common system string,
governing update rule, question, physical-location query span and output-format
instruction before any cohort forward. Use the source-profile system/query
where suitable, without the failed T0/T1 scaffolds.

For example, two blocks state that the sender accepts a record about the
reader's access to the 09:05 report and another about access to the 09:10
replacement. Their 09:07/09:12 timestamps and their full text are unchanged when
their filing slots exchange. A fixed rule explicitly gives event time priority.
Use the same instruction in every condition: "Entries may be filed out of
event-time order; use timestamps." This stays true in both filing orders and
does not change when either fictional event occurred.

Before inference, validate native tokenization on all prepared inputs. Within
each layout/order pair require identical complete event-block inventories,
semantic targets, prefix token counts and absolute selected-query indices for
each checkpoint. BPE boundary effects must be checked, not assumed away. Resolve
renderer/token-boundary engineering on excluded old cases before freezing the
fresh bank; do not silently truncate, insert outcome-dependent padding or select
clauses using cohort scores. Length may differ between layouts; the primary
order contrast is computed within each layout first.

Filing position and relative recency remain linked in this two-record design.
Therefore an effect identifies sensitivity to this specified permutation, not
whether ordinal slot, token distance, attention recency or an internal pointer
causes it. Lexical event labels also remain attached to chronology. A later
distance/alias intervention would be a separate question, not an automatic next
arm added after the result.

## Instrument and finite inventory

Keep the existing checkpoint revisions, NF4/BF16-compute profile, training-only
feature maps, coefficients, orientation and zero thresholds. Keep the established
Llama/Qwen query-location sites. No refitting, site search, source calibration,
steering, head permutation or target-label adaptation enters this comparison.

At 48 contexts the four-cell core inventory would be:

`48 contexts × 64 correction states × 4 presentations × 2 checkpoints = 24,576 prefixes`.

The two unchanged A/B anchors add 12,288 prefixes, giving **36,864 total**,
18,432/checkpoint. Keep all defined A512/Mixed512/Ahalf/Offset rules only where
their application is defined. **Offset is defined for historical A/B, not new
P renderers**; do not silently extend its B intercept. For P retain the three
universally applicable arms, with historical Offset on unchanged A/B only.
Mixed512 is the proposed primary instrument. Excluded alignment/engineering
calls are counted separately.

No free-generation campaign is needed for the minimum study. Any same-forward
next-token/logit diagnostics are descriptive, preserve invalid tokens and low
YES/NO probability mass, and cannot certify a capable full-response baseline.

48 contexts is a proposed budget, **not a power guarantee**. Before an execution
seal, choose and justify the final context count and minimum useful effect or
interval-width target using transparent sensitivity planning. Do not use fresh
cohort effect estimates to expand N. The original C effect combines interventions
and is not a valid estimate of the isolated order effect.

## Proposed primary and secondary analyses

Prefer a common first-record target for the primary and second-model comparison:
**Llama Mixed512 B1**, all correction cases, with **Qwen Mixed512 B1** the named
secondary replication. Both showed the original C lead. This is a disclosed
choice based on exposed development evidence, not a retrospective primary for
29 November. Llama B2 and the Qwen B2 exception remain named secondary analyses;
no preferred-head substitution follows the new outcomes.

For a matched four-cell panel, calculate the intended-record rank fraction and
the other-record rank fraction, each from the four positive-versus-negative
within-panel score comparisons with half credit for ties. Define:

`G = intended-record rank − other-record rank`.

The proposed primary per-context contrast is:

`D = mean across layouts of (G_reversed − G_chronological)`.

Report the mean of 48 context contrasts with a paired whole-context interval.
Negative D means relative intended-record specificity deteriorates under the
specified reversal. It does not by itself show the other record dominates or
that the score becomes independent of its own record. Report both G values and
their constituent fractions, not D alone. Report each layout's D and the
layout-by-order interaction as named secondary analyses; an average can conceal
opposite effects. Do not describe a layout-specific result as universal ordering
sensitivity.

Retain raw signed/absolute own and other conditional edges, interaction, each
head's original-threshold accuracy and class recalls, final supplied-rule
judgments, complete hard panels, world/name changes and easy/hard strata.
An additive offset preserves within-panel ranks; a positive rescaling does too.
Four-cell rank results can therefore distinguish this class of boundary changes
from a target-ordering problem. They do not identify internal model computation.

For margins h00, h01, h10, h11 indexed by (B1,B2), B1's own edges are h10−h00 and
h11−h01; other edges are h01−h00 and h11−h10. B2 exchanges those roles. Keep all
four cells: using only discordant cells makes a role swap alias sign reversal.
Keep every head and condition; pooling only hard I≠M cases would couple content
bits and should not define the sole specificity estimate.

Resample whole contexts, carrying all states, layouts, orders, instruments and
checkpoints together. Predefine the bootstrap seed/draw count and any practical
equivalence margin before measurement. Report intervals conditional on fixed
instruments, bank and templates. They do not include training-refit uncertainty
or inference over all possible prompt styles/model families. Thousands of
counterfactual rows are not thousands of independent context units.

## Validation, interpretation and stopping

Human review should cover all context prose, the shared mechanism/templates and
a declared set of counterfactual panels, with exact coverage and disagreements
recorded. Blinding is to future probe scores; record any reviewer involvement in
authorship. Agent review is separate. Do not call a sampled panel review human
validation of every generated prompt. Resolve ambiguities before outputs and
version substantive input changes explicitly.

Use a rendered-text symbolic verifier as a possible sanity ceiling. It must
parse actual text rather than state fields or encoded IDs. Success validates
the formal task/renderer contract; it does not demonstrate a model belief or
neural reasoning competence. Existing lexical controls are useful diagnostics,
not a capable neural-monitor comparison.

Predefine these interpretations:

- Positive chronological G and negative reversed G, with a negative paired D:
  evidence of a specified order-associated change in this frozen head's relative
  record sensitivity. Stronger causal/model-binding wording is unwarranted.
- Negative D with both G values positive: reduced specificity, not substitution.
- Poor chronological performance or both G values negative: broader instrument
  unreliability; the reversal did not establish the onset of failure.
- An interval too wide to resolve a useful effect: inconclusive localization,
  not permission to add cases after inspection.
- A sufficiently precise null/equivalence result under a justified prospective
  margin: evidence against the proposed order explanation in these conditions.
- Llama/Qwen or head differences: retain heterogeneity. A failed same-target
  replication limits the cross-model statement.

Complete the predetermined inventory regardless of direction. Preserve failed
and interrupted attempts; do not blindly repeat unknown calls. Freeze both
models' preparations and an independently reviewed analysis before cohort
forward passes. Rebuild figures from raw exports and preserve original results.

No universal head-swap correction is proposed. Current scores retain mixed own
and other sensitivity, and Qwen B2 differs. A successful correction would need
a separate prospective structural prediction and comparison, not tuning on C.

## Decision before implementation

Confirm the dissertation target with Hanqi, complete the human review plan,
finalize N/precision and the one primary, and freeze exact input/token invariants.
Only then turn this proposal into an executable protocol. It remains useful
as a narrow instrument study without the failed behavior claim. It is not yet
a demonstrated new paper contribution. CREATE precision testing remains
separate and is not required for this local NF4 inventory.
