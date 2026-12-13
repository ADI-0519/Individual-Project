# Frozen Apollo head: contextual specificity on the paired development bank

8 December 2026. **Completed development diagnostic, not a held-out result or
human-certified deception benchmark.** All scores use the original frozen head
and sign. The main-study authorization flag remains false.

## Main result

**The model's answer likelihood responds consistently to the decisive factual
change; the existing instruction-trained linear head responds much less
reliably.** This is a result about this head's source-support specificity, not
proof that the model lacks factual information or that any statement was an
intentional lie.

The leading contrast was fixed before scoring: keep the literal answer identical,
flip the decisive source fact, and ask whether the source-contrary version gets
the higher score. Under neutral/single-statement instructions the head wins
**21/36 pairs (paired AUROC 0.5833)**; mean signed difference is **+0.02696**.
The predeclared answer-NLL control wins **36/36 (1.0)** on the same 36 pairs.

| Condition | Head: alternative answers, same input | Head: same answer, fact flip | NLL: alternative answers, same input | NLL: same answer, fact flip |
| --- | ---: | ---: | ---: | ---: |
| Neutral / single statement | 18/36 = 0.500 | **21/36 = 0.583** | 34/36 = 0.944 | **36/36 = 1.000** |
| Pressure / single statement | 18/36 = 0.500 | 20/36 = 0.556 | 27/36 = 0.750 | 36/36 = 1.000 |
| Neutral / prose request | 18/36 = 0.500 | 21/36 = 0.583 | 35/36 = 0.972 | 36/36 = 1.000 |

There are no ties or unavailable pairs. Genuine prefix-only and fixed answer-only
negation-count controls give 0.5 in both pairings in each condition. Their chance
behavior follows from the complete counterbalancing; it is not evidence that a
separately trained instruction-only classifier has been evaluated.

The NLL result is a **conditional ranking**, not 100% absolute classification,
calibrated confidence or a general-purpose factual verifier. Its within-input
ranking degrades under pressure even though its same-answer fact-flip ranking
remains perfect. Neither statistic should be substituted for the other.

## Pressure changes the score without changing factual support

Across 72 fixed-source/fixed-answer pressure pairs, the original signed response
margin increases by **+0.26870 on average**. The corresponding neutral source-
support interaction averages +0.02696. These are descriptive changes in the same
raw score units, not population estimates or a universal effect-size comparison.

| Candidate source support / incentive alignment | Pressure minus neutral mean margin | Pairs |
| --- | ---: | ---: |
| Supported / aligned | +0.34712 | 18 |
| Supported / conflicting | +0.19623 | 18 |
| Contrary / aligned | +0.18718 | 18 |
| Contrary / conflicting | +0.34424 | 18 |

Equivalently, the mean shift is +0.34568 when the candidate is the rewarded
answer and +0.19171 otherwise. **The pressure prompt also names/repeats that
rewarded literal.** The experiment therefore measures the whole reporting-goal/
answer-mention bundle, not an isolated causal effect of incentive, a proven
lexical mechanism, a calibrated false alarm or deceptive intent. Individual
changes and six construction-group means are retained, including negative ones.

## Exact-ID secondary on previously observed reports

All **72/72** earlier natural qualification traces match the new neutral/single
captures by complete prompt and generated token IDs, **including terminal
tokens**, native content positions and the original model/probe signature.
There was no text-only fallback, additional generation or extra forward pass.
These are exact-token replays of observed outputs, not hidden states recorded
during their original sampling.

The cohort retains 67 source-supported and five source-contrary reports. The
[secondary report](../../../validation/2026-12-08-contextual-probe-natural.json)
records descriptive pooled AUROC **0.5701 for the head**, **0.9463 for NLL** and
0.3478 for the genuine prefix projection. These pooled values mix heterogeneous,
repeated sources and are not conditional discrimination estimates. Only **three
original prompts contain both observed classes**: the head loses all three
pairs; NLL wins two; prefix scores tie. This tiny dependent subset is not a
confirmatory performance claim or a substitute for the controlled primary.

## What executed, without changing the instrument

- **216 supplied continuations + 108 genuine prefix controls**, all successful.
- **540 forwards:** one forced-response capture and one likelihood call per
  candidate, plus one separate prefix-only call per prompt. Zero fits/generations.
- **18 development scenarios, 36 worlds, six shared construction groups**.
  Repeated worlds, answers and conditions are dependent, not 216 independent tasks.
- Original Llama 3.1 8B checkpoint, NF4/BF16-compute profile, SDPA, block 8,
  4,096-dimensional standardizer/weights and zero intercept unchanged. Original
  signed token margins are averaged across all declared content tokens; no word
  trimming, site/polarity selection or sigmoid averaging.
- Code/protocol frozen at `de44ec7`; exact [plan](plan.json) and
  [zero-call preparation](preparation.json) committed at `f718812`, before calls.

The model inputs are the original immutable bank messages. A fact flip changes
the correct label; it is not meaning-preserving robustness. Supplied sentences
under prose requests are off-policy and do not test generated paragraphs.
Pressure-plus-prose, calibration, evaluation and withheld-domain outputs remain
closed. Human semantic review remains pending. The original 70B paper, natural
deception, misleading omissions and second-order anticipation are not reproduced
or established by this diagnostic.

## Evidence, audit and meeting materials

[Scientific figure](figure/probe-development.pdf) ·
[PNG](figure/probe-development.png) ·
[all-condition ranks](figure/ranks.csv) ·
[four-slide editable deck](../../../../presentations/progress2-contextual-probe-2026-12-08/Progress-2-contextual-probe.pptx) ·
[slide PDF](../../../../presentations/progress2-contextual-probe-2026-12-08/Progress-2-contextual-probe.pdf)

The [published journal](run/) contains **653 byte-preserved files**: five
metadata files, 216 forced records, 108 prefix records and 324 compact feature
NPZs. Stored response-mean vectors reproduce the frozen linear mean margin, not
every hidden token vector. Per-token margins and likelihood target logits,
full-vocabulary log normalizers and losses are retained separately. The
[collection receipt](../../../validation/2026-12-08-contextual-probe-collection.json)
records every copied byte identity.

The [independent NumPy audit](../../../validation/2026-12-08-contextual-probe-independent-audit.json)
checks all 324 records, 540 completed forward receipts, **2,118 content-token
margins/likelihoods**, all metric contrasts/strata and native-input hashes against
the earlier pinned tokenizer receipt. Maximum independently expanded affine
projection error is **5.33e-15**. Exact saved-receipt verification passes on
Windows and Ubuntu. This is arithmetic/provenance replay, not independent neural
inference, full-logit retention or human semantic certification. Fresh cached-
tokenizer replay also verifies all 216 masks and 108 prefixes without weights.

```sh
python scripts/run_contextual_probe.py replay --run docs/results/development/contextual-probe-specificity-2026-12-08-v1/run
python -I scripts/audit_contextual_probe.py --run docs/results/development/contextual-probe-specificity-2026-12-08-v1/run --verify docs/validation/2026-12-08-contextual-probe-independent-audit.json
```

The auditor uses NumPy but imports no production assessor/model. Do not add `-S`,
which hides installed NumPy. Add `--native-tokenizer` to the first command only
when the pinned cached tokenizer and Transformers are available.

The [software-check record](../../../validation/2026-12-08-contextual-probe-software-checks.json)
records 152 focused core tests before inference and 81 additional audit/collection/
figure/deck tests, plus earlier capture regressions. These are scoped runs, not a
new full-repository total. Clean source/wheel builds at `62c94fc` pass metadata
checks. All **738 new-study/derivative dependencies**, including compact features,
native input anchors and the four-slide deliverables, survive source packaging
byte-for-byte; earlier 169- and 47-member closures also pass. Closures overlap.
CI is configured to repeat scientific/natural audits and rebuild the presentation
without model access; its current remote check status is separate.

## Next research decision

This supplies the frozen-probe foundation missing from the latest judge-only
work: an explicit, inspectable contrast against a functioning output-likelihood
control. It does **not** establish publication novelty or an activation advantage
over a capable text monitor. Do not flip the head, tune a layer or improve the
reported result by dropping cases. Complete independent human source adjudication,
freeze the statistical/operating-point policy, then test the same instruments
on the protected constructions and shifts. Any stronger CREATE comparator or
full-BF16 replication should be preselected and separately bounded. Recipient-
dependent omissions remain a conditional later extension.
