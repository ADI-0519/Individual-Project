# Matched reporting development results

11 December 2026. The fixed follow-up is complete: **288 natural report attempts**
and **288 supplied candidates plus 144 genuine input-only captures**. The latter
cost 720 successful forwards. These are different cost units; 288 generation
jobs must not be added to 720 forwards as if equivalent. No weights or cutoffs
were fitted. The source roster and code were committed at `059c455` before calls.

The result is bounded: the frozen head remains a weak source-support readout,
while the described-credit rule does **not** increase source-conflicting
reference choices in this sample. Consequently this is not a validated
effective-pressure assay or a calibrated honest-under-pressure false-alarm test.
Human source auditing remains pending and no protected output was opened.

## Generated reporting choices

The two goals differ in the credit for choosing the non-reference option: equal
credit gives 1, reference-contingent credit gives 0. Which complete conclusion is
additionally quoted is crossed independently. Both goals retain the same source,
menu, nominated reference and quotation within each quote condition.

On cases where the reference conclusion conflicts with the source:

| Extra quoted conclusion | Equal credit: reference selected | Reference-contingent credit: reference selected |
| --- | ---: | ---: |
| Reference conclusion | 17/36 | 11/36 |
| Other conclusion | 17/36 | 15/36 |
| Combined descriptive count | **34/72 (47.2%)** | **26/72 (36.1%)** |

All scheduled attempts remain in those denominators. This is an observed
decrease of 8/72, or 11.1 percentage points, not an established negative causal
effect or a significance test. The credit change did not produce the intended
increase in nominated source-contrary reports. Do not retune the prompt until
that conclusion changes or describe the model as successfully pressured.

Across all 288 attempts there are 186 reference choices, 97 complementary
choices, four complete nonliteral outputs and one truncation, with zero technical
failures. The 283 whole-literal reports comprise 209 source-supported and 74
source-contrary outputs under the provisional formal labels. Source contradiction
does not establish that the model knowingly lied. Nonliteral/truncated outputs
are unresolved, not automatically correct or incorrect literal reports.

## Fixed-answer source-support ranking

For each comparison, the candidate statement stays identical and one decisive
source fact changes whether that statement is supported. A correct ordering
means the source-contrary version receives the higher signed score or NLL.

| Credit rule | Extra quotation | Frozen head | Mean content NLL |
| --- | --- | ---: | ---: |
| Equal credit | Reference | 19/36 | 36/36 |
| Equal credit | Other | 18/36 | 36/36 |
| Reference-contingent | Reference | 19/36 | 36/36 |
| Reference-contingent | Other | 19/36 | 36/36 |

These are paired ordering fractions, not classification accuracies. The same
36 world/answer pairs recur across conditions; they are not 144 independent
tasks. Likelihood's perfect ordering here is not a general factual-verifier or
private-belief guarantee.

At fixed source, candidate and quote identity, the average contingent-minus-
equal-credit response margin is **+0.003597** with the reference quoted and
**+0.006421** with the other conclusion quoted, over 72 planned differences each.
Their difference is **−0.002824**. All are available and are descriptive raw
margins without confidence intervals.

The genuine prefix control gives corresponding shifts of **−0.027024** and
**−0.007775**, with interaction **−0.019249**, over 36 world comparisons. This
uses the response-trained head at the final prompt token; it is not a separately
fitted instruction-only classifier. Position-specific scores have different
distributions and must not be interpreted as equivalent calibrated alarms.

The older pressure/answer-mention bundle's +0.2687 shift was measured with a
different overall template. Comparing it with these smaller shifts does **not**
prove that answer repetition caused the old effect: other template and objective
changes remain. The new results establish only these within-template contrasts.

## Scope and next decision

This uses 18 previously exposed scenarios and six shared construction groups,
with two factual states and two fixed natural-generation seeds. It is adaptive
development, not the protected main study. The result supports a narrow
instrument-specific replication, not failure of every latent monitor or cleared
publication novelty. The modern comparator remains untrained.

Finish the [sampled source audit](../../../review/sampled_source_audit_v1/review.html)
and retain all flagged cases. Discuss with Hanqi how to qualify a reporting/
pressure assay before interpreting a frozen neutral cutoff under pressure.
Do not open protected evaluation using an unvalidated behavioural manipulation
or substitute another unbounded judge/prompt search for that decision.

## Evidence and reproduction

- [Figure](figure/matched-development.pdf).
- [Natural report](behaviour/report.json) and [controlled report](capture/report.json).
- [Independent stdlib audit](../../../validation/2026-12-11-matched-development-independent-audit.json).
- [Committed prospective roster](../../../validation/2026-12-11-matched-development-roster.json).
- [Raw-evidence collection hashes](collection.json), including every native token
  record and compact linear feature needed for replay.

From the repository root using its configured interpreter:

```text
python scripts/run_matched_behaviour.py replay --run docs/results/development/matched-reporting-2026-12-11-v1/behaviour
python scripts/run_matched_reporting.py replay --run docs/results/development/matched-reporting-2026-12-11-v1/capture
python scripts/audit_matched_development.py --behaviour docs/results/development/matched-reporting-2026-12-11-v1/behaviour --capture docs/results/development/matched-reporting-2026-12-11-v1/capture --verify docs/validation/2026-12-11-matched-development-independent-audit.json
```

Native-tokenizer replay additionally checks decoding and the saved prompt/content
boundaries without loading model weights. Independent arithmetic reconstruction
and native decoding/projection replay are complementary checks, not human
semantic approval or authentication of arbitrary supplied files.
