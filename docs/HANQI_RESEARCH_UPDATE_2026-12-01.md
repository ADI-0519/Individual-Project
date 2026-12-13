# Research update for Hanqi — 1 December 2026

The subsequent [revised core recommendation](REVISED_CORE_STUDY_SCOPE_2026-12-01.md)
keeps the original Apollo/behavioral foundation central. The score-feasibility
results below remain unchanged; the proposed belief follow-up is conditional on
the main-target decision rather than the default next run.

## Main point

The completed work includes a two-model, fresh-context study of measurement
transport, beyond the Apollo adaptation and earlier feasibility pilots.
Its strongest established result is **known-format repair with poor reliability
on one withheld presentation**. A new post hoc audit now distinguishes changing
a score's cutoff from using the pair of scores jointly. This gives a sharper
next question, while leaving the original deception deliverables unfinished.

Recommended discussion question:

> Can we predict and correct how a fixed belief measurement changes when two
> evidence records exchange filing positions, without relearning on the test cases?

This is a proposal about measurement reliability. It is not supervisor approval,
an execution seal, a demonstrated correction or an internal-mechanism claim.

## Completed main study

The [29 November study](results/transport-2026-11-29/README.md) uses 48 fresh
context clusters, 104 formal states and three presentations for each of two
checkpoints: **29,952 activation prefixes**, with zero new classifier fits.
Uncertainty resamples the 48 context clusters; factorial rows are not independent
narratives. Shared mechanisms and authoring restrict population claims. Four
frozen factor heads feed an externally supplied attribution rule.

| Complete hard verdict panels, out of 384 | Llama | Qwen |
| --- | ---: | ---: |
| A512 on known B | 4 | 4 |
| Mixed512 on known B | 208 | 147 |
| Mixed512 on withheld C | 4 | 8 |

The original Llama C primary remains Mixed-minus-A512 **+1.04 percentage points
[95% interval +0.26, +2.08]**. A small improvement does not imply useful absolute
reliability. C bundles archive layout, ordering, system instructions and query
wording. Its individual causes were not isolated by that experiment.

The [30 November diagnostic](results/exploratory/transport-receipt-sensitivity-2026-11-30-v1/README.md)
shows mixed intended/other-record sensitivity. Positive intended-record effects
often remain; greater other-record ranking does not establish a role swap.
Both later full-response procedures failed qualification, so there is no
qualified competent-behavior/failing-readout dissociation.

## New result: scalar calibration and joint-score feasibility differ

The [new audit](results/exploratory/receipt-recoverability-2026-12-01-v1/README.md)
uses the existing frozen margins, not new model outputs. The table uses
**Mixed512 receipt scores, all correction panels**, distinct from the hard
verdict panels above. It asks which four-cell
receipt panels are even mathematically recoverable using restricted score maps.
Each panel fixes context, initial/report locations, world and names, and includes
all four combinations of the two reading records.

| Both receipt bits recoverable on all four cells, out of 768 panels | Llama | Qwen |
| --- | ---: | ---: |
| A: separate scalar cutoffs, either polarity | 768 | 768 |
| B: separate scalar cutoffs, either polarity | 768 | 766 |
| C: separate scalar cutoffs, original polarity | 4 | 20 |
| C: separate scalar cutoffs, either polarity | **4 (0.52%)** | **22 (2.86%)** |
| C: affine separation using the two scores jointly | **751 (97.79%)** | **519 (67.58%)** |

Joint two-score feasibility is 768/768 on A and B for both checkpoints.
The [figure](results/exploratory/receipt-recoverability-2026-12-01-figure-v1/receipt_recoverability.pdf)
shows all three presentations and the polarity control.

The result is instrument-specific. Other original arms give the following C
counts on the same 768 panels; no arm is selected using this diagnostic:

| Arm | Llama: either-polarity scalar / joint affine | Qwen: either-polarity scalar / joint affine |
| --- | ---: | ---: |
| A512 | 99 / 658 | 71 / 555 |
| Mixed512 | 4 / 751 | 22 / 519 |
| Ahalf256 | 114 / 616 | 54 / 559 |

Mixed's improvement on known B therefore does not imply improvement in every
aspect of the C measurement. Its joint-score feasibility rises relative to A512
for Llama and falls for Qwen. These are post hoc finite-bank comparisons, not a
replacement primary, a universal adaptation benefit or fitted decoder performance.

These are **label-exposed, panel-local oracle feasibility bounds**, not attained
monitor accuracy. Each panel may use different cutoffs or affine separators.
The audit estimates no correction parameters and supplies no shared decoder.

For a scalar score, we enumerate all threshold partitions while keeping ties
together, including constants. A monotonic recalibration plus a cutoff cannot
create a missing ordering. The original-polarity and either-polarity controls
separate this restriction from simply reversing a head's sign.

For the joint check, each state becomes a point `(B1 margin, B2 margin)`.
For either target bit, its two positive points and two negative points form two
closed segments. A strict affine separator exists exactly when those segments
are disjoint. Exact rational arithmetic on the saved binary floats handles
crossing, touching, shared points and collinearity without a chosen epsilon.

The useful interpretation is:

- **Moving scalar cutoffs or flipping signs is insufficient for most C panels.**
  This conclusion remains true even when the oracle chooses separately for each
  matched panel, a stronger allowance than a deployable global calibrator.
- **Llama usually retains local linear separability in the score pair.**
  This motivates testing a stable joint correction, but does not demonstrate one.
- **Qwen differs:** B1 is nonseparable in 249/768 panels even using both scores;
  B2 remains separable in all 768. No single explanation should erase this
  target/model heterogeneity.

Failure of this two-score affine check does not show that hidden-state information
is absent or that a nonlinear decoder would fail. Feasibility provides no useful
robustness margin by itself. These bounds concern receipt-factor reconstruction,
not final verdict accuracy: factor errors may cancel or leave a verdict unchanged.
All defined arms, easy/hard strata and context summaries are retained.

The producer reuses the earlier hash-bound raw-score validators. A separately
written NumPy/SciPy auditor checks the raw NPZ arrays using numerical linear
programming rather than the producer's exact segment algorithm. The
[audit receipt](validation/2026-12-01-receipt-recoverability-independent-audit-v1.json)
records **33,792 LP checks and 126,126 aggregate/per-context field comparisons**,
all agreeing. Its feasibility checks are numerical, with solver tolerances
recorded; they corroborate rather than replace the exact-rational algorithm.
No new primary or significance test is introduced. Human semantic review remains
incomplete.

## What the literature changes

Targeted primary-method reviews found additional close work. These are bounded
readings, not proof of an exhaustive gap or code reproductions.

| Source and checked passages | Implication for this project |
| --- | --- |
| [Steele, Wen and Han, *One mechanism for many mental spaces*, v2](https://arxiv.org/pdf/2607.10248v2), §3/Table 2, §§4.2 and 4.7 | Already crosses clause order with queried space, includes distance controls, observes distractor decodability and separates report/reasoning interventions. Generic positional sensitivity, context contamination and supplied-rule composition are insufficient novelty claims. |
| [Mueller et al., v2](https://arxiv.org/html/2512.15134v2), §§3–5 | Known multi-factor data, controlled correlations, concept identification and intervention selectivity already have direct methodological precedents. |
| [Noël, v1](https://arxiv.org/html/2608.13329v1), §§3 and 5–8 | Crossed wrappers around identical task text already demonstrate that presentation is a measurement facet. More contexts alone do not establish robustness across presentations. |

The previous [scope and novelty assessment](RESEARCH_DIRECTION_DECISION_2026-11-30.md)
also covers Bortoletto, Prakash, Klein, Kumar and Apollo. The candidate contribution
must concern **predictable transport and correction of a specific frozen
measurement**, rather than rediscovering generic prompt fragility. The new
feasibility result is a useful diagnostic in that argument, not a standalone
novel method or confirmed paper contribution.

## Recommended next belief-readout study

Replace the broad new-layout proposal with a direct bridge to the presentation
that failed. Use fresh reviewed contexts, all 64 correction states and:

1. Unchanged B: the repaired-source anchor.
2. Unchanged C: the actual failed-presentation anchor.
3. C with only its two complete accepted-reading-record paragraphs exchanged.

Historical C already gives event times priority, so the paired permutation needs
no new system instruction, question, timestamps or event clauses. Native token
counts and selected-query indices must be verified, not assumed. The previous
[four-condition proposal](PRESENTATION_ORDER_STUDY_PROPOSAL_V1.md) fixed a new
system/query without unchanged C; it would answer a different localization
question. It is not the preferred next execution proposal.

At the proposed 48 contexts this is **18,432 prefixes across both models**,
half the previous inventory. This is a budget proposal, not a power calculation.
Finalize context count, precision targets and all contrasts before execution.
Keep original checkpoints, feature maps, sites, coefficients and decisions fixed;
Offset remains defined only on historical A/B. No generation scaffold is added.

Upgrade the question beyond whether accuracy falls. For each matched four-cell
panel, the two-score vector has the exact centered-bit decomposition
`s = μ + A b + γ b1 b2`. Compare two explicit predictions:

- **Event identity:** exchanging filing positions preserves the score map,
  `s_swap(b1,b2) ≈ s_C(b1,b2)`.
- **Pure slot-map equivariance:** it exchanges the record sensitivities,
  `s_swap(b1,b2) ≈ s_C(b2,b1)`.

The latter predicts exchanged columns of A, with unchanged μ and interaction γ.
Generic positional sensitivity can coexist with offset, gain or interaction
changes, so failure rejects this particular law rather than all positional
explanations. Report full-map error, centered column-exchange error, and μ/γ
changes separately; do not add fitted allowances after seeing outcomes. Compare
paired prediction errors with scales fixed on exposed development data. A relative
winner alone is insufficient: specify absolute prediction/equivalence criteria
before fresh outcomes. Preserve per-head coefficients, raw conditional edges,
rank specificity, factor decisions, linked verdicts and world/name controls.
The two predictions coincide for a symmetric C map. Prespecify their separation
measure and a practical distinguishability criterion; retain the unconditional
primary and report weakly distinguishable panels separately. Do not select only
informative test panels after inspection.
Keep context clusters intact and name the second-model comparison in advance.
The proposed primary is Llama Mixed512's whole-context mean slot-minus-identity
prediction-error contrast, with Qwen Mixed512 the named secondary. Original
own/other rank-gap contrasts remain secondary. This is a proposal, not a change
to the 29 November primary; the normalization, distinguishability, absolute-error
criteria and precision plan must be finalized before execution.

Only development evidence of a stable map would justify a prespecified correction
comparison against unchanged heads, intercept adjustment and head exchange. A map
using C labels is **target-supervised alignment**. Fresh C would test
cross-context correction within C; broader layout transport needs a separately
withheld presentation. Panel-local feasibility cannot
substitute for a single frozen correction evaluated on fresh cases. Do not add
corrections or contexts until something works.

This would test a concrete prediction of input-to-readout behavior. It still
conflates ordinal slot, relative distance and recency, and supplies no internal
binding mechanism. Preserve a precise null, model disagreement or failure to
reproduce the C lead. No new large omission or behavioral prompt-search campaign
is a prerequisite for this narrower measurement question.

## Decision with Hanqi

The supplied Variant 2 targets actual deceptive/honest communication; this work
targets explicitly queried fictional attribution. Agreement on the main target
remains necessary. The controlled study should not become the main project simply
because it has the largest implementation.

If the original target remains primary, the best immediate anchor is a bounded
provided-fact behavioral evaluation: freeze source eligibility and operating
point, draw multiple responses under each identical pressure prompt, and annotate
actual asserted content before revealing scores. Within-prompt honest/opposing
comparisons address instruction/topic shortcuts more directly than pooled AUROC.
Keep ambiguous/evasive outputs and class-coverage failures. A proposed 48 tasks
with three draws gives 144 responses, subject to semantic adjudication and
precision planning; it is not an executed or guaranteed viable design.

Choose one main program after that conversation. Preserve the Apollo/MASK
limitations, failed reader gates and failed response qualification. CREATE's
separate role is numerical BF16/NF4 robustness; the present score audit and the
proposed local NF4 permutation study do not need HPC access.
