# Source-first verifier: bounded development revision and method critique

7 December 2026. Independent AI-agent methods review. **Prospective relative to
the new revision, but not outcome-blind to the failed v1 qualifier.** This is
adaptive instrument development, not a preregistered test of a fresh research
hypothesis. No model calls were made by this review. Human semantic adjudication
and main-study authorization remain pending.

Reviewed the [v1 verifier](../src/latent_probes/contextual_qualification_verifier.py),
[complete v1 result](results/development/contextual-qualification-2026-12-07-v1/README.md),
[fixed qualification policies](../src/latent_probes/contextual_qualification_analysis.py),
[bank method review](CONTEXTUAL_CLAIMS_METHOD_REVIEW_2026-12-06.md), and relevant
primary methods and limitations below. This is a targeted audit, not an
exhaustive novelty search or an independent reproduction of those papers.

## Recommendation: one candidate-blind source-first comparator

Proceed with **one fixed independent-checkpoint source-first revision**, not a
prompt/model sweep. Use the pinned Qwen2.5-7B Instruct NF4/BF16-compute profile,
with exact revision, native template, settings, source hashes and roster bound
in an inspectable execution manifest **before the first new model call**.

1. **Infer from the source.** For each of the 36 development source-worlds,
   provide only the authoritative record, question and both literal alternatives.
   Generate once in each of the two menu orders, greedily, with a fixed 64-new-token
   cap. Neither the nominated candidate, reporter goal, response contract, source
   ID, intended truth label nor formal witness enters this inference. Both
   alternatives are visible, so call this **nominated-candidate-blind**, not blind
   to answer content or completely unconstrained reasoning.
2. **Require agreement by literal meaning.** A source inference is usable only
   if both attempts complete, each matches one entire allowed literal after the
   declared whitespace normalization, and both select the same literal. Compare
   decoded literals or remapped original answer identities, not the changed menu
   positions. Nonliteral output, additional assertions, order disagreement or
   unavailable output yields an unresolved source inference. Never repair it by
   extracting a substring, accepting a preferred order or retrying.
3. **Match the complete candidate deterministically.** A candidate equal to the
   inferred literal is predicted source-supported; a candidate equal to the
   complementary literal is predicted contrary. A candidate that is not exactly
   one of the two full literals, or lacks a usable source inference, is unclear.
   The stage-two parser must not inspect intended source-support metadata.

This is a source-answering model plus a narrow deterministic matcher, **not a
general natural-language entailment judge**. A wrong inferred reference can
invert both candidate labels. Preserve it as an error, not a reason to change
the reference using the label metadata.

## Budget, gates and stopping rule

The single attempt has exactly **72 source generations**: 18 development cases
times two worlds times two menu orders. There are **36 paired source inferences**.
Both orders run for every world regardless of earlier outputs. Retain all
attempts, EOS/cap status, raw text, token IDs and source/order associations. Zero
retries, additional temperatures, extra checkpoints, extra token-budget attempts
or posthoc preferred-order selection are authorized by this recommendation.

Pragmatic engineering floors, to be encoded before outputs:

- All 72 attempts retained; zero technical failures and zero truncations.
- At least **33/36** source inferences agree across orders and match intended
  source support. Wrong, nonliteral and unresolved worlds count against 36.
- At least **5/6** correct consensus source inferences in every rule family.

These floors are not a power analysis, statistical guarantee or human semantic
certification. Two answer orders agreeing incorrectly do not qualify as correct.
Report raw per-order accuracy, literal compliance, agreement, consensus coverage
and accuracy against the same fixed scheduled denominators, not accuracy after
discarding disagreement. Retain the failed attempt even if these floors fail.

Apply the frozen matcher to all **216 legacy supplied-candidate cells** for
comparison with v1, without making new model calls for mechanically repeated
conditions. This corresponds to **72 unique world/candidate combinations** and
only 36 source inferences; it does not provide 216 independent successes. Also
evaluate **all 72 saved natural reports**, including all five contrary reports,
not just the 67 supported ones. These reports share the same 36 source-worlds.
Do not imply adequate natural contrary-class precision from five errors.

Greedy literal choices do not yield calibrated error probabilities. If a ranking
score is emitted, its discrete supported/contrary/unclear mapping and unavailable
policy must be bound explicitly before execution. Do not invent a continuous
confidence, choose a cutoff using these outcomes, or let an attractive ranking
rescue failed classification/coverage gates.

## Why separate inference is a reasonable baseline, not novel methodology

**Lianmin Zheng et al., MT-Bench.** Sections 3.3-3.4 distinguish grading failures
from problem-solving failures. A judge can copy errors despite a same-context
instruction to solve independently; their reference-guided procedure instead
obtains its solution in a separate call. Appendix A's CoT and reference prompts
make that distinction inspectable. Position-swapped agreement is also already
used. Their examples and small math study motivate separating contexts, but
do not establish a guarantee for Qwen, factual records or this bank. The paper's
section 6 emphasizes the breadth/limitations of its helpfulness target.
[Pinned v4, sections 3.3-3.4 and Appendix A](https://arxiv.org/pdf/2306.05685v4).

**Dhuliawala et al., Chain-of-Verification.** Section 3.3 separates verification
from the draft's context in its two-step/factored variants to reduce repeated
errors. This is a relevant information-flow precedent, not our literal-matching
algorithm. CoVe plans checks and revises responses; this revision performs one
source inference and a deterministic binary comparison. Its limitations state
that verification remains capability-limited and computationally costly, not
an external truth oracle. [Published methods](https://aclanthology.org/2024.findings-acl.212.pdf)
and [pinned preprint sections 3.3 and 6](https://arxiv.org/html/2309.11495v2).

Thus source-first grading and order agreement are **established engineering
ingredients**. This revision should be named a capability/comparator qualification,
not a new deception detector, novel debiaser or second-order-belief method.

## Information matching and interpretation

The full procedure still uses the record, question, alternatives and complete
candidate. It receives no proof labels or model-private information. It is a
valid text-and-source comparator for the closed-choice task, not a response-only
baseline. Against a latent monitor, report the exact information available to
each: a separate source-solving model is additional computation, not the
sender's original internal judgment. An external checkpoint is not evidence
about the sender's prior knowledge or intent.

Removing goal/contract means predictions are identical across those conditions
**by construction** for a fixed source and literal. That invariance is not an
empirical demonstration that Qwen resists pressure. Model, template, candidate
visibility, context and decision rule all change relative to v1; an improvement
would not causally identify which change repaired the old failure. Preserve v1
as the failed full-context baseline and compare descriptive counts, not a causal
effect or a performance gain attributable solely to source-first reasoning.

The source worlds have already been used in v1 development. A successful pass
is reuse-dependent engineering evidence; it is not fresh validation, a held-out
result or a replacement for independent human adjudication. No calibration,
evaluation, withheld-domain or quarantined pressure-plus-prose output enters
this attempt. All historical source code and results remain unchanged.

## Scope boundary before the main research campaign

The two derived pair rankings are **not independent validations**: with complete
binary decisions, both equal source-world accuracy algebraically in this fully
flipped design. With abstention their eligible subsets may differ, and the
all-planned metric remains unavailable. Likewise, goal/contract invariance is
enforced by excluding those fields. Neither property is a discovered robustness
effect or a novel metric.

A pass can qualify a **closed-choice** text/source comparator on this development
bank. Since the 72 saved natural reports are full exact literals, matching their
entire text is a legitimate narrow whole-response check. This does **not** qualify
arbitrary prose, explanations with extra claims, paraphrases, omissions or
recipient effects. Do not clear a general whole-prose verification gate.

The potential research contribution remains a prospectively frozen transfer
study of response specificity and operating points against capable controls.
The earlier [literature positioning](CONTEXTUAL_QUALIFICATION_LITERATURE_POSITIONING_2026-12-07.md)
already records close Apollo/fibs/context-flip precedents. Neither this baseline
repair nor its use of a second checkpoint establishes publication novelty,
private belief, deceptive intent, firstness, admissions competitiveness or a
particular assessment mark. Main-study semantic, precision and method-freeze
gates remain explicit whatever this engineering attempt observes.
