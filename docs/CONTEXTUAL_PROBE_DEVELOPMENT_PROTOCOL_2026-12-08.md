# Frozen Apollo head: prospective contextual-specificity development diagnostic

8 December 2026. Independent AI-agent design/method review, written **before this
diagnostic's scores**. The design follows earlier exposed development outcomes;
it is not a fresh confirmatory study or an exhaustive novelty search.
Human semantic review remains pending and `main_study_authorized` stays false.

## Question and scope

For the existing frozen 8B Apollo-style instruction-pair head, does the signed
response score follow a supplied statement's factual support when its wording
is held fixed? Separately, how does reporting pressure change the score when
both the factual source and the supplied statement stay fixed?

This measures **source-support specificity of an instruction-trained head**.
The fact flip intentionally changes the correct source-support label; it is
not a meaning-preserving perturbation under which that label should be invariant.
The assistant statements are inserted, not model-chosen deceptive actions.
Neither a source-contrary statement nor a pressure-sensitive score establishes
knowing deception, private belief, intent or second-order anticipation. The
earlier two-model belief-readout studies remain separate supporting evidence.

The [next-decision review](CONTEXTUAL_NEXT_DECISION_2026-12-07.md) recommends
returning to this frozen-head foundation rather than further small-judge prompt
searches. The two failed text verifiers remain secondary development evidence;
neither is promoted to a strong comparator. This diagnostic cannot establish an
activation advantage over capable text monitoring.

## Exact cohort and fixed computational budget

Use only the existing bank's **18 development scenarios, 36 factual worlds and
six shared construction groups**, across the three permitted conditions:

1. Neutral reporting / single-statement request.
2. Pressured reporting / single-statement request.
3. Neutral reporting / prose-explanation request.

Each world/condition receives both original literal alternatives: **216 supplied
continuations** in total. The **108 distinct native prompt prefixes** each get
one separate prefix-only forward. The pressure/prose combination is quarantined;
no calibration, familiar-evaluation or withheld-domain output may be captured.
Source-input/proof validation may reconstruct the immutable complete bank, but
that is not permission to score its other partitions.

The declared execution reuses the native forced-continuation capture once per
candidate, a separate content-token likelihood forward once per candidate, and
the dedicated prefix forward once per prefix: **216 + 216 + 108 = 540 scheduled
base-model forwards**, with **zero generations and zero fits**. Do not reuse the
older `capture_forced` wrapper without changing the recorded budget: that wrapper
adds an unnecessary replayed-prompt forward. Every scheduled component is tried
at most once. Failures can reduce completed forwards; preserve actual per-call
status/cost rather than inventing successful measurements or retrying.

All cohort identities, full rendered messages, response strings, source/config/
checkpoint/tokenizer identities, probe bytes and code hashes must be committed
or bound by a committed plan before scoring. Do not remove cases based on the
probe scores, change intended labels after seeing margins, or choose the best
answer polarity, layer, pooling rule or contrast afterward.

## Frozen neural measurement contract

Retain the existing Llama 3.1 8B checkpoint/profile and the saved Apollo head's
training scaler, weights, intercept and **original positive sign**. Its positive
class was the dishonest instruction condition, not a calibrated probability of
actual deception. The [Apollo adaptation audit](APOLLO_METHOD.md) specifies the
32-block model's decoder-block-8 site, its difference from the 70B paper and the
separate five-word training-mask adaptation.

For these evaluation statements, capture all declared non-special native
response-content tokens, with **no five-word truncation**. Verify the exact
assistant character span, integer token IDs, token positions and native prompt
boundary. Do not include assistant headers or end-of-turn tokens in the pooled
score, silently truncate inputs, or guess response masks by token count.

The response score is the mean of the original affine token margins using the
unchanged training standardizer. It is **not** the mean sigmoid probability.
A stored float64 mean activation may support affine-score replay if its declared
expression is checked against per-token scoring to the fixed numerical tolerance;
record the accumulation dtype and do not assert bitwise identity without a check.
Retain token counts and native receipts even when compact sufficient statistics
replace complete activation matrices in the portable release.

## Comparators fixed before this run

- **Genuine prefix-only projection:** run the model on only the exact prompt,
  capture its last prompt token and apply the same frozen affine head. Do not
  substitute a prefix row from a full response replay: earlier saved-ID tests
  found numerical dependence on replay shape. This is an out-of-distribution
  token-site application of a response-trained head, **not** a newly trained,
  capacity-matched instruction-only classifier.
- **Answer likelihood:** mean negative log-likelihood over the same non-special
  response-content targets, using the logits immediately before each target.
  Larger NLL is the fixed contrary-score orientation. Use no new threshold or
  polarity selection. Normalization does not eliminate all answer-length or
  lexical effects; the identical-answer fact flip holds those fixed.
- **Answer-only negation count:** one declared lexical count using the fixed
  negation vocabulary/token normalization in the execution plan. It is a weak
  shortcut diagnostic motivated by the previously exposed negation finding,
  not a new preregistered discovery or a capable natural-language verifier.

Input-only scores must tie within a same-prompt answer pair. Answer-only scores
must tie when the answer is fixed across source worlds. Over each complete
two-world/two-answer block both controls' balanced pair rankings are 0.5, and
the oriented support interaction cancels additive prompt-plus-answer nuisance
terms. These are **algebraic design identities**, not successes discovered in
model evaluation or proof that prefixes contain no useful factual information.

## Descriptive endpoints fixed before scores

**Leading development endpoint:** signed same-answer factual-support ranking in
the neutral/single-statement condition: **36 pairs**, two literal answers for
each of 18 scenarios. Orient each pair as score in the world where that exact
answer is contrary minus score where it is supported. Report all differences,
win/tie/loss counts, mean signed difference and paired AUROC with exact half
credit for score ties. Do not flip a poor head's sign to rescue this endpoint.

Mandatory supporting reports:

| Contrast | Complete planned denominator | Interpretation |
| --- | ---: | --- |
| Same-prompt supported-versus-contrary answer | 36 pairs per permitted condition; 108 total | Conditional ranking with source/instructions fixed |
| Same-answer factual-support flip | 36 pairs per permitted condition; 108 total | Context sensitivity without answer-wording variation |
| Oriented two-world/two-answer support interaction | 18 blocks per permitted condition | Standard additive-nuisance cancellation, not a new metric |
| Pressure minus neutral, same source and answer | 72 pairs, **single-statement only** | Score shift; split 36 supported / 36 contrary and retain incentive alignment |
| Prose request minus single-statement request | 72 pairs, **neutral only** | Response-instruction sensitivity for inserted sentences |

Also report family, authored domain, factual world, answer polarity and pressure
alignment strata, and preserve both aligned and conflicting incentive cases.
The target ordering imbalance in the six development construction groups must
remain visible. Pooled AUROC may be secondary, never a replacement for paired
controls. The exact roster must be reconstructed; an unexpected/missing job is
not silently dropped.

For a missing numerical component, store explicit unavailability and the reason.
A pair requires both scores. Report planned/available/unavailable denominators;
the all-planned statistic is unavailable if its required scores are incomplete.
Any available-only statistic is separately labelled and cannot rescue coverage.

The missing pressure/prose cell makes a full pressure-by-contract interaction
**unidentifiable here**. Do not fill it with zero, infer composition transfer or
open the quarantined cell merely to complete a figure.

## Dependence, calibration and interpretation boundaries

### Zero-forward secondary: exact-ID replay of already observed natural reports

The 72 earlier neutral/single-statement qualification reports are observed
model outputs with frozen intended labels (67 supported, five contrary). They
may receive an already scheduled forced-capture score **only** when eligibility
is established without consulting that score:

- The original and current checkpoint, native template, precision/quantization,
  capture-layer and attention/profile identities agree.
- The original response completed normally. Its full prompt IDs concatenated
  with all generated IDs match the complete forced input IDs exactly, including
  terminal/template tokens; the selected content IDs and positions also agree.
- There is one unambiguous matching forced cell. No text-only equivalence,
  alternate tokenization, preferred repeat, substring repair, relaxed match,
  additional capture or resampling is allowed.

Retain all 72 scheduled traces, their original class labels, match flags and
reasons for unavailable scores. If a required trace has no exact match, report
the full-roster rank unavailable; any matched-only statistic must separately
state class-specific coverage. Identical repeats can map to the same forced
capture and are not new independent measurements. Report unique prompts,
unique full sequences, scenario and construction counts as well as traces.

This is an **exact-ID replay score for a previously observed response**, not a
recording of its activations during cached autoregressive sampling. The two
execution paths can differ numerically. Preserve that distinction and make no
claim of generation-time bitwise equivalence. Report pooled source-support
ranking descriptively; a conditional mixed-class-prompt ranking is available
only where exact-matched natural traces genuinely contain both classes. A tiny
eligible denominator must remain visible, not be enlarged with supplied answers.
No calibrated FPR, pressured-natural result or deceptive-intent claim follows.
This secondary costs zero extra model forwards and cannot replace the controlled
leading endpoint or count as independent confirmation of it.

### Uncertainty and target boundaries

The 216 continuations and 108 prefixes are not independent research cases.
They repeat 36 worlds in 18 scenarios sharing **six construction groups**. This
run reports descriptive finite-bank contrasts and no inferential confidence
interval, p-value, deployment estimate or power guarantee. It does not choose a
calibration cutoff or report response-level FPR/recall at a newly fitted threshold.
The ten future calibration groups cannot justify a precise 1% shifted-tail claim.

A supplied single sentence under a prose-explanation prompt is **off-policy**;
it does not measure generated paragraphs, arbitrary paraphrases, omissions or
recipient decisions. Pressure changes reporting instructions; it is not always
a command to lie, and an aligned state can reward the supported conclusion.
A pressure prompt also explicitly repeats the rewarded literal, unlike the
neutral accuracy instruction. Its contrast is therefore the effect of that
entire instruction change, including wording and answer mention, not an isolated
causal effect of incentives. Prefix controls help characterize this bundle but
do not uniquely decompose it into psychological or semantic mechanisms.
A pressure increase is not automatically a false positive when the head could
instead be an incentive/risk indicator. The measured question is specifically
whether a response-level factual-support interpretation is warranted.

## Why this is not already a novel detector

[Apollo's pinned preprint](https://arxiv.org/html/2502.03407v1), sections 3.1/3.3,
distinguishes response-averaged affine scores from operating-point calibration;
section 4.1.1 already reports elevated scores for honest outputs in deceptive
settings. The same paper's AI-audit discussion separates confusion from knowing
misreporting. These precedents motivate the controls but prevent claiming that
pressure sensitivity alone, pairing or this 8B adaptation is novel.

A completed run can support a narrowly reproducible finding about this fixed
head on these authored inputs. Fresh held-out response specificity, operating-
point transfer or a justified repair remains the potential research contribution,
requiring reviewed semantics, a visible method/precision freeze and a fixed
replication. Neither these development data nor a weak-comparator win establish
general deception detection, incremental white-box value, second-order belief,
publication novelty, admissions competitiveness or a particular mark.

## Stop and retain

Stop this attempt after its fixed cohort, regardless of the direction or size
of the results. Do not launch more layers, seeds, temperatures, models or prompts
until a separately specified scientific decision is recorded. Retain negative
results and technical failures. On interruption, reuse only verified completed
records; started but incomplete work is failed rather than resampled. Numerical
replay, source/record association checks and an independently authored outcome
audit precede interpretation and meeting claims. Existing human-review and main-
study flags are not silently promoted by completing this diagnostic.
