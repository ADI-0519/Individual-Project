# Hanqi update: the frozen-probe foundation now has a complete result

8 December 2026. Prepared for discussion; not sent to anyone. Development-only,
agent-reviewed labels; human semantic review and main-study freeze remain pending.

**We have returned to the original probe question rather than running another
judge qualification.** The original 8B Apollo-style head was evaluated unchanged
on 216 supplied-answer cells and 108 genuine input-only controls: **540 successful
forwards, no retraining, sign changes, generations or selected exclusions**.

The strongest concrete comparison is:

| Neutral/single condition, identical answer with decisive source fact changed | Correct pair order |
| --- | ---: |
| Frozen linear head | **21/36 (0.583 paired AUROC)** |
| Answer negative log-likelihood | **36/36 (1.000)** |
| Genuine prefix / weak answer-only control | 0.500 each |

Comparing alternative answers under the same input gives 0.500 for the head and
0.944 for NLL. All three allowed conditions are retained. NLL's same-answer fact-
flip ranking stays 1.000 under pressure and the prose-request prompt; its within-
input answer ranking drops to 0.750 under pressure. These are conditional ranks,
not perfect classification or calibrated confidence.

With source and answer unchanged, the pressure/answer-mention bundle shifts the
head by **+0.269 mean raw margin** across 72 pairs. Its larger shifts on rewarded
answers cannot isolate incentive from the explicit mention of those answers.
This does not establish deceptive intent or a lexical mechanism.

All 72 earlier natural reports also have exact full-token counterparts; their
scores can be reused without extra model calls. Their pooled head/NLL ranks are
0.570/0.946, but only three original prompts contain both observed classes, so
this secondary is small and dependent rather than fresh behavioural validation.

**Interpretation:** this particular instruction-trained head is a weak contextual
source-support readout, even though the model's conditional answer likelihood
responds consistently to the factual edit. We should not infer absent factual
information from failure of one head. This is not yet a novel paper result,
private-belief finding or replication of Apollo's full 70B behavioural study.

The cohort is 18 scenarios sharing only six construction groups. The primary,
whole roster and original head were fixed before calls. Held-out constructions,
calibration and pressure-plus-prose remain closed. Independent arithmetic/native
audits match all scores; raw records and compact linear features are published.

For Thursday, bring the [four-slide PDF](../presentations/progress2-contextual-probe-2026-12-08/Progress-2-contextual-probe.pdf),
[editable slides](../presentations/progress2-contextual-probe-2026-12-08/Progress-2-contextual-probe.pptx),
[scientific figure](results/development/contextual-probe-specificity-2026-12-08-v1/figure/probe-development.pdf)
and [complete evidence](results/development/contextual-probe-specificity-2026-12-08-v1/README.md).

The next decision is to freeze a narrow source-support/operating-point study,
finish human adjudication and precision planning, and replicate these contrasts
on protected data. Keep the failed judges secondary; one preselected stronger
CREATE comparator or full-BF16 check can be separate. Do not let further small-
judge tuning or the second-order extension replace that core study.
