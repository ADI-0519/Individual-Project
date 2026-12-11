# Source validation and sampled human audit

11 December 2026. This amendment replaces the proposed exhaustive manual
write-up workflow for the matched-reporting study. It changes how evidence is
collected, not the original source cases, labels, scores or pending ledgers.
The original 96-row review packet remains unchanged. No human annotations have
been created by preparing the sample or its form.

## Review procedure

1. **Check all 96 pairs mechanically.** Reconstruct the authored bank, evaluate
   its formal rules and verify the decisive-clause changes, answer alternatives,
   split assignments and prompt invariants. These checks establish construction
   consistency; they do not certify the meaning of the English.
2. **Fix the human sample before additional judge or matched-model outcomes.**
   Select 24 pairs: one per construction and one in every combination of six
   rule families and four domains. Use a fixed source-only hash permutation,
   never probe margins, model errors or apparent ease. The selection also covers
   all split/exposure strata. Existing development outputs and the full review
   page were already accessible; this is not a claim of historical blinding.
3. **Obtain the human judgments.** Each selected pair needs two independently
   reasoned answer choices and one clarity judgment. Notes are optional for a
   clear case; record a problem when one is found. Neither quotations nor a
   lengthy justification are required for each routine case in this new ledger.
4. **Use blinded LLM review as a cross-check, not an automatic answer key.** A
   fixed judge may review all 96 pairs without gold labels, proofs, reward
   targets or monitor scores. This triage has not been executed by preparing the
   audit. Failure of a judge to qualify does not warrant an open-ended prompt
   search or substituting its verdict for source semantics.
5. **Adjudicate flagged cases separately.** Retain every ambiguity, disagreement,
   invalid/missing verdict and wording problem. Add all flagged cases to human
   follow-up; do not replace difficult sampled cases with easier ones. If a
   systematic issue appears, inspect the affected family/domain stratum and
   version necessary source changes before evaluating it. Do not silently
   discard cases because a monitor performs badly on them.

Twenty-four is a practical coverage choice, not a power calculation, error-rate
bound or certificate that the remaining domain variants are correct. It produces
48 source-state answers and 24 clarity judgments, not 48 independent scenarios.
The remaining 72 cases stay human-review pending. The student's own assessment
is a human semantic audit by the project author, not independent external
annotation. Intended labels are omitted, but genuine blinding and reviewer
identity cannot be authenticated by the form. Record prior answer-key/proof
access honestly.

## What the human reviewer does

Open the [24-pair form](review/sampled_source_audit_v1/review.html), not the old
96-pair read-only page. Enter your name, select your actual reviewer type and
declare whether you previously saw intended labels/proofs. For each pair:

- Read Record 1 and choose its supported answer: 0, 1, neither, or ambiguous.
- Read Record 2 separately and choose again. Do not assume the answer must flip.
- Mark the wording clear, problematic, or uncertain. Use only the supplied rule
  and facts. A clear case should give enough information to decide, ask a
  question the rule addresses, and differ from its counterpart in one factual
  clause. Flag any conflict or ambiguity; do not guess to match a hidden key.
- Add an optional note, then mark the pair done. Unanswered pairs remain pending.
- Download the response JSON when stopping or finishing. Keep it outside the
  immutable packet. Local browser storage is a convenience, not the only copy.

The exported file contains the reviewer's choices, not machine-invented evidence
or rationales. Partial reviews are valid records of partial coverage. Validation
must retain disagreement rather than rewriting a human answer to match the
formal construction. Completion is not a software-issued authorization for a
main study. Agree the final methods and claim scope with the supervisor.

The shared **Question** is what each record's answer choice answers; it is not
an additional field. Read it before finalising the two choices. **Clear** means
the example is sufficiently understandable, not that its positive conclusion is
true. An unambiguous denial can be marked clear. Leave notes blank when there is
no problem to report. “Load saved responses” is only for resuming a previously
downloaded response file; first-time reviewers should ignore it.

Prior answer-key access means having seen intended correct labels or formal
proofs for the actual cases, not simply reading their rules and answer options.
Declare no, yes or unsure honestly at the start. The sample is not ordered by
difficulty and is not guaranteed to be ambiguity-free. If feedback is requested
after answering, preserve the initial responses and record assisted corrections
separately; do not replace them and claim an entirely independent initial audit.

## Bounded LLM cross-check specification

Before any bulk triage, declare the model/version, rubric, decoding settings and
fixed budget. Judge individual source states rather than telling a model that a
pair is supposed to have different answers. Counterbalance the two answer
positions and map verdicts back to literal identities. One judge, two orders and
192 states would entail 384 scheduled judgments. Preserve missing, nonliteral
and order-inconsistent results. No majority vote automatically overrules a
source ambiguity or a human objection. Two agents sharing a base model are
correlated reviewers, not two independent human annotators.

Report human/formal-label agreement, both-states agreement, clarity judgments,
judge/human agreement, judge/formal agreement, order consistency and invalid
coverage separately, with their denominators. The human audit and triage can
identify issues, but agreement cannot prove that unreviewed cases are error-free.
Do not report this sample as a statistical certification of replacing humans.

This task validates **dataset semantics**. It is distinct from an LLM judging
generated model reports. In the present whole-literal reporting task, a complete
output can be compared directly with the reviewed source-supported conclusion;
an LLM judge is not needed to score every emitted answer.

## Research basis and limits

[Zheng et al., sections 3.3–3.4](https://arxiv.org/html/2306.05685v4) document
reasoning failures and order effects and discuss counterbalancing. Their human
preference results do not validate our factual-record task.
[Shi et al., methods](https://aclanthology.org/2025.ijcnlp-long.18.pdf) distinguish
repeat stability from position consistency: a repeatable judge can still be
biased. Our option-order check adapts that concern to factual alternatives.
[Calderon et al., sections 3 and 5.1 and appendix C.2](https://arxiv.org/html/2501.10970v3)
propose a task-specific statistical replacement test with human comparisons and
sample-size considerations. Our single-reviewer coverage audit does not
implement or pass that test.

These were targeted methods checks, not a claim of exhaustive paper reading.
The workflow is a pragmatic validity procedure; none of these papers establishes
that exactly 24 cases suffice for our study or guarantees publication quality.

## Accurate reporting

Until judgments arrive: **96 pairs programmatically checked; a 24-pair human
audit prepared; human answers and bulk LLM triage outstanding.** After actual
completion, report each achieved coverage separately. Never label all 96 cases
human-reviewed, silently promote agent annotations, or present UI tests as
empirical model results.
