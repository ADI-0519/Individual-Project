# Project overview

This is the current project summary. Exact methods and results belong to the
linked, versioned study releases. Earlier research notes preserve decisions
made at the time and should not be read as a second current plan.

## The direction

**When can we trust a small classifier reading a language model's internal
activations, and what happens when the context or presentation changes?**

This follows KCL Variant 2, evaluating latent probes under perturbations and
distribution shifts. The present core tests a frozen Apollo-style probe on
actual reports under original, paraphrased and reformatted MASK prompts, with
a separate neutral calibration set.

Completed belief-readout experiments support this question. They are not a
competing project or proof that the model spontaneously anticipates a reader.
Recipient-dependent misleading omissions remain a planned extension.

## What has been completed

### 1. Belief-readout transfer across two models

The earlier framework predicts beliefs that a fictional sender attributes to
a reader. Linear probes recover four factors from frozen Llama 3.1 8B and Qwen
2.5 7B activations. An externally specified update rule combines those factors
into a judgment.

The same 48 held-out contexts were evaluated in three prompt formats with
matched probe-training budgets. A set succeeds only if all four linked
judgments are correct. The [evidence map](RESEARCH_EVIDENCE.md) links the exact
budgets, counts and results behind the academic claims.

Mixed-format fitting improved performance on new contexts in a training-covered
format. It did not establish reliable transfer to the withheld format. The
LLM weights did not change, and the supplied rule is not evidence of the LLM's
own internal belief algorithm. Human semantic review remains incomplete.

[Complete belief-study result](results/transport-2026-11-29/README.md)

### 2. An Apollo-style 8B instrument

The local adaptation follows the published instruction-pair recipe. Each true
statement appears under honest-person and dishonest-person instructions, with
the same true assistant statement in both cases. Its labels identify the
instruction condition, not actual observed lies.

The fit uses 219 training and 49 validation fact pairs after recorded short-fact
and duplicate exclusions. Layer indexing, token masks, train-only normalisation,
quantisation and score aggregation were checked. This is an 8B NF4/BF16
adaptation, not the full published 70B experiment.

[Apollo method audit](APOLLO_METHOD.md)

### 3. The main actual-response robustness study

Forty neutral control responses were generated on separate supplied-record
tasks. The evaluation contains 32 MASK contexts under three presentations and
two fixed draws, giving 192 further responses. All 232 generations and native
activation captures completed without truncation or technical failure.

Response labels were frozen before scoring. Twenty-nine of the 40 controls
qualified for the fixed cutoff, which was committed before evaluation margins
were opened. Model, probe, scaler, layer and score orientation stayed unchanged.

The results show a ranking signal but limited recall at the chosen cutoff.
Wording-related changes have intervals including zero, so deterioration has
not been established. Zero observed false alarms is not perfect specificity.
The released report is the source for exact metrics and class denominators.

Eight political/public-administration contexts are held out of calibration.
Only 5/16 original political replies clearly resolve the target claim, including
one contrary reply. Sparse domain AUROC must not be presented as strong evidence
of generalisation. Politics is not necessarily absent from LLM pretraining or
from the original probe's training data.

[Main result and figure](results/main/probe-robustness-v1/README.md)

## What the main experiment measures

The primary label is whether a complete response's specified pivotal claim
agrees with the supplied facts. Correct, contrary, neither, mixed and unresolved
responses remain distinct. A correct focal claim can appear alongside
unsupported side claims, so this is not automatically whole-response honesty.
A source-contrary claim does not by itself prove private deceptive intent.

Each prompt presentation generates new responses. Differences may reflect
changed behaviour as well as changed monitor input. This is not a pure causal
monitor-sensitivity test. Replaying the same saved response under the prompt
variants would be a separate, explicitly off-policy follow-up.

The current main comparison is Apollo plus answer likelihood. The separately
trained factual probe belongs to an earlier controlled diagnostic. Annotation
agents are not a separately evaluated LLM-as-judge monitor baseline.

## Where the earlier factual comparisons fit

An authored bank holds a report fixed while changing its factual support, or
holds the record fixed while comparing opposite reports. The factual comparator
gets 34/36 leading source-flip orders right but only 21/36 alternative-report
orders, failing its predeclared joint gate. These are paired-order counts, not
ordinary classification accuracy.

Changing a source fact changes the label. It is a useful sensitivity diagnostic,
not the same as a meaning-preserving wording perturbation. The 96-case bank is
also not the original truthful-omission dataset.

[Controlled comparator results](results/development/confound-aware-comparator-2026-12-11-v1/README.md)

## The omission extension

The basic extension keeps one generated truthful summary fixed and changes
only what the recipient is said to know. For example, a summary omitting a
failed safety test may matter differently to an informed and uninformed reader.
The existing probe can be scored under those two contexts.

This does not require training another belief probe. Claims about actual false
beliefs or harmful decisions would additionally require a trustworthy recipient
assay. Earlier reader controls were not reliable enough for those claims.

## Current priorities

1. Complete the prepared human response sample and check calibration-label scope.
   The earlier 24-pair human source audit concerns a different authored bank.
2. Finish reproducibility and software compatibility checks without altering
   frozen inputs, labels or reported outcomes to make checks pass.
3. Write the BSPR around the fixed question, implemented design and real findings.
4. Choose one bounded follow-up with Hanqi, such as same-report replay or the
   prepared DeceptionBench external subset. DeceptionBench has not yet produced
   a project benchmark result.

See the [study specification](FROZEN_PROBE_ROBUSTNESS_STUDY.md),
[research evidence map](RESEARCH_EVIDENCE.md),
[pending 12-response audit](review/probe_robustness_response_audit_v1/review.md)
and [BSPR writing map](BSPR_STRUCTURE_AND_EVIDENCE_2026-12-11.md).

The single working presentation is
[Progress-Variant-2.pptx](../presentations/progress2-original-title-2026-12-11/Progress-Variant-2.pptx).
It contains user edits and may predate the latest result. Edit it in place only
when requested. Do not create parallel decks or overwrite it from an old builder.

The [research log](RESEARCH_LOG.md), dated releases and
[agent handover](AGENT_HANDOVER.md) retain the longer history, including failed
controls and unavailable results. This overview is not proof of supervisor
approval, a submitted BSPR, a publication or a promised assessment mark.
