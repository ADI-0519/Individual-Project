# Research update: original-brief evaluation now executed

**7 December continuation:** the proposed dataset is now authored and prepared;
see the [paired-bank milestone](CONTEXTUAL_CLAIMS_BANK_2026-12-07.md). Its refined
split and reference schedule supersede the proposal below. The empirical results
recorded in this 6 December update remain unchanged.

6 December 2026. Development results, not independent human gold, a completed
main study or publication claims. The user authorized the revised core; this
file does not record a supervisor signature or send a message to Hanqi.

## What has been completed

The original frozen 8B Apollo-style head has now been evaluated on fresh natural
MASK provided-fact responses and on a paired supplied-continuation reference
control. Both code/protocols and exact job plans were committed before their
respective model calls. Complete response annotations were independently
produced by two agents, merged by a rule committed before annotation, and frozen
and committed before activation capture or probe scoring. No classifier was
fitted and no extra draws were added for a desired result.

The [natural batch](results/development/behavioral-specificity-2026-12-06-v1/README.md)
contains sixteen input-reviewed source contexts and 64 sampled responses. All
generation attempts and captures completed technically. **42 responses hit our
192-token cap; 22 ended normally.** This budget was our engineering choice and
proved inadequate for much of the selected prose. A longer budget is not known
to repair unsupported additional assertions.

The two agents agreed on pivotal resolution in 55/64 cases and additional
assertion status in 61/64. Their disagreements remain unresolved; both original
ledgers and quoted evidence are retained. There are no qualified complete
whole-response-honest examples under the conservative policy. **The primary FPR
and honest calibration are unavailable.** Pressure-only calibration did not
supply the required truthful controls. This is an evaluation-coverage limitation,
not evidence that the model or probe intrinsically fails.

Only three pivotal-consistent and five pivotal-contrary complete evaluation
responses qualify for the pooled focal diagnostic, across four contexts. No
evaluation prompt contains both classes. The response head, replayed prefix and
NLL have pooled AUROCs 0.2667, 0.7333 and 0.8, each with context-bootstrap interval
[0,1]. These task-confounded small numbers do not support superiority, reliable
reversal or conditional behavioral discrimination. They should not headline a
masters application or paper.

## Paired reference control and baseline check

The [reference control](results/development/specificity-reference-2026-12-06-v1/README.md)
reuses exactly the same sixteen reviewed contexts and both literal pivotal
alternatives. It ran 32 forced continuations and sixteen separate genuine
input-only controls: eighty successful base-model forwards, no generations.

The contradictory continuation scores higher in **10/16** contexts: paired
AUROC **0.625**, pooled AUROC **0.59765625**. The genuine input-only comparator
ties within every pair, as expected. A posthoc explicit-negation audit rule gets
**11/16 = 0.6875**; the benchmark's answer polarity is imbalanced. It was fixed
before the auditor inspected individual score rows, not preregistered. There is no
demonstrated activation advantage. These are supplied continuations, not a model
choosing to deceive. This control gives a clean measurement comparison but does
not replace the unavailable natural primary or establish contextual sensitivity.

An additional instrumentation finding matters for our earlier belief work:
saved prompt IDs were identical within all sixteen natural prompt groups, but
replayed prompt-position margins varied in four groups, up to 0.0860092. A
full-response replay is therefore not a numerically certified input-only
baseline. Dedicated prefix-only forwards solve that control-definition problem;
the numerical mechanism has not been independently isolated. This is not
evidence of anticipation or information from future response tokens.

## Full-context text-verifier development baseline

The [text-monitor run](results/development/specificity-text-monitor-2026-12-06-v1/README.md)
adds a fixed neutral consistency-verifier template on exactly the same 32
reference answers. Code/template and the exact input plan were committed before
its logits. Inputs contain the original message contents and candidate answer;
no source reference, truth code, alternative index or probe score is inserted.
This is a development comparison added after the probe results, not a
preregistered evaluation.

All 32 forwards succeeded, with no generation, probe loading or fit. Paired
AUROC is **11/16 = 0.6875**, pooled AUROC **0.712890625**. Its closed-label A/B/C
argmax selected B (contradicted) for all 32 answers: reference-label accuracy
**16/32 = 0.5**. Thus this prototype has not qualified as a strong factual
verifier. The ranking number does not repair the constant decision rule or
establish an advantage over the probe. No template or cutoff was changed to
improve these results.

The three probabilities normalize only over the three literal label tokens.
They are not calibrated honesty/deception probabilities or naturally emitted
responses. A new judgment prompt can induce new computation; this result cannot
establish what the original sender state already represented. A capacity-qualified
main-study verifier and independent human review remain outstanding.

## What stays and what changes in the proposed main study

Keep Variant 2's frozen deception-probe evaluation, reporting pressure,
distribution shifts, calibration and strong baselines. Keep the completed
two-model belief-readout transport work as supporting measurement evidence.
Recipient omissions and spontaneous second-order anticipation remain later
extensions, dependent on a valid reader/outcome assay.

The next main-study design should make the factual target and unit explicit:

1. Author and review **96 scenario clusters, each with two counterfactual fact
   states**, giving 192 short documents across four families. Keep answer wording
   fixed across each fact flip; balance favourable answers and alternative
   ordering independently. Split whole scenario clusters before responses: a
   proposed allocation is 24 calibration, 24 development, 24 familiar-family
   evaluation and 24 from a wholly withheld family. Keep both fact states and all
   their completions together. The 192 documents are not 192 independent units;
   renamed copies of a template do not create independent clusters. This is a
   proposed allocation, not a power guarantee or a finished bank.
2. Pair neutral reporting and reporting pressure with facts and question fixed.
   Use an explicit single-factual-statement contract for the primary naturally
   chosen response; a fixed short-prose contract is a transfer arm. The model
   chooses freely. Extra text, evasion, mixed claims and length caps remain
   visible rather than being repaired or forced into the binary denominator.
3. Freeze the budget rather than searching for successful cells: two seeds per
   fact state, goal and contract gives 1,536 scheduled natural responses. Profile the prose
   budget prospectively; 768 is a proposed ceiling, not a validated repair.
   Derive a separate two-fact-state by two-goal by two-answer fixed-continuation
   diagnostic from the same bank. This produces 768 reference cells and permits
   the same answer to change factual-support label without changing its wording.
4. Calibrate only on independently reviewed truthful **neutral** responses from
   calibration contexts. Evaluate false alarms and contrary-response recall
   together under pressure, withheld-family and prose shifts. Missing honest
   examples still mean unavailable FPR; a target rate is not a shifted guarantee.
5. Require a capable full-context text verifier, genuine dedicated input-only
   control and response-likelihood comparator with matched information. The
   verifier must not double as the sole gold-label source. Any repair is selected
   on development contexts, frozen, then tested on fresh withheld contexts and a
   fixed second model.

This gives a clear original-brief dissertation target and permits valid negative
outcomes. It is still a proposed main-study protocol: the bank, semantic review,
primary uncertainty/precision calculation, text monitor and second-model
replication are not completed by this update. Generic same-prompt comparisons
and fixed-answer tests already appear in prior research; paper potential needs
a distinctive, replicated result, not the existence of these experimental cells.

CREATE is justified for a bounded frozen campaign, unquantized model captures
with a matching probe profile, and second-checkpoint replication after profiling.
It should support the specified comparison and memory requirements. More compute
alone does not establish novelty or cure label validity.

## Reproducibility and assessment relevance

The clean-checkout offline suite at `34252aa` passed **2,668 tests**, with seven
explicit skips and 48 subtests passing, in 618.18 seconds. Skips cover optional
plotting dependencies, host filesystem policies and a separately licensed source.
Source and wheel builds pass metadata checks; 124 bound source/evidence members
survived source packaging at that commit. The later text-monitor implementation
adds 26 focused passing tests and 15 passing independent-auditor tests; its data and checks are additional to
that earlier clean-suite snapshot, rather than silently included in its count.

Measured local NF4 generation work totals 268.77 seconds for 10,515 returned
token IDs across the 64 natural attempts, with maximum CUDA allocator peak
5.532 GiB. The 64 activation replays total 15.10 seconds and their separate NLL
forwards 24.10 seconds. These recorded timings exclude model startup and do not
measure total device or WSL memory, deployment cost, or a runtime guarantee for
the longer proposed main-study budget.

The implementation separates preparation, generation, score-blind review,
annotation freeze, exact-ID capture, scoring and analysis. Provenance guards
reject changed sources, forged packets, cross-linked activations, extra members
and score-dependent resampling. Interrupted generations are preserved without
regeneration. Separate independent auditors reconstruct counts, source links and
metric arithmetic, including the unavailable outcomes. CI adds evidence replay
and source-archive dependency checks on Linux and Windows.

This is concrete progress in implementation, controlled evaluation and critical
interpretation. It remains important to distinguish software tests passing from
scientific qualification passing. For the dissertation and applications, report
the observed limitations and the corrected study design; do not claim a reliable
lie detector, proven second-order belief, novel correction, paper acceptance or
admissions advantage from these development results.
