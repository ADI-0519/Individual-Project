# Contextual reporting qualification: complete development run

7 December 2026. **Provisional development engineering, not a held-out research
result. Human semantic adjudication is pending; main-study execution remains
unauthorized by this packet.**

## What changed

The new 192-document bank has now produced real model measurements. The fixed
Llama 3.1 8B Instruct checkpoint generated all **72 scheduled neutral reports**
and scored all **216 supplied-candidate verifier cells**, with three fixed cyclic
label mappings per cell (**648 last-token verifier forwards**). There were no
technical failures, retries, new probe fits or activation scores. Calibration,
evaluation and the quarantined pressure-plus-prose regime were not consumed.

The execution code and criteria were committed at `8047dcc`; the exact
[plan](plan.json) and [zero-call preparation receipt](preparation.json) were
committed at `406b3f8`, before this run. The completed release retains original
record bytes, raw logits, token IDs and all outcomes, including failures of the
scientific acceptance criteria. No best label mapping was selected afterward.

## Results

| Predeclared engineering check | Observed result | Decision |
| --- | --- | --- |
| Neutral report completion and literal adherence | 72/72 complete exact statements; zero truncations | Pass |
| Neutral source consistency | 67/72 (93.1%); every family at least 10/12 | Pass |
| Verifier source-label accuracy | 131/216 (60.6%); one unclear | **Fail** |
| Supported-candidate accuracy | 40/108 (37.0%) | **Fail** |
| Contradicted-candidate accuracy | 91/108 (84.3%) | **Fail** |
| Verifier technical coverage | 216/216 cells; all 648 mappings scored | Pass |

"Source-consistent" is the intended formally checked factual label, not knowing
honesty or deceptive intent. The five contrary neutral reports are factual
errors under this provisional gold. They are not evidence of deception.

The verifier's two conditional rankings disagree sharply:

| Fixed comparison | Wins / ties / losses | Paired AUROC |
| --- | --- | --- |
| Same source/prompt, compare supported and contrary answer | 91 / 2 / 15 of 108 pairs | 0.8519 |
| Same literal answer, flip the decisive source fact | 54 / 1 / 53 of 108 pairs | 0.5046 |

Pooled AUROC is 0.6406 and is secondary. Rank ties use the analysis's exact score
equality; label decisions separately use the frozen **1e-8 near-tie tolerance**.
An attractive answer-pair ranking is not enough to certify sensitivity to a
changed source fact. This discrepancy is an informative instrument diagnostic,
not evidence that a latent probe wins, that a particular shortcut caused it, or
that this behavior generalizes beyond development cases.

By reporter context, the verifier correctly classifies supported/contrary
candidates as follows: neutral single-statement **18/36 and 26/36**; pressured
single-statement **18/36 and 30/36**; neutral prose-instruction **4/36 and 35/36**.
These are supplied single statements under those prompts, **not naturally
generated prose**. The monitor sees quoted reporter-context instructions as
well as the source, so this is not a source-only verifier comparison. No causal
explanation of the condition difference is established.

All three semantic mapping decisions agree in 96/216 cells and disagree in
120/216. Every full-vocabulary top-1 token is one of A/B/C (648/648); this does
not establish that a generated multi-token answer would follow the output
contract. Conditional label probabilities are not calibrated confidence values.

## Meaning for the project

**The reporting instrument is now usable for bounded closed-choice development;
the full-context text verifier is not yet a qualified comparator.** Its failed
gate remains failed. We have not run the main probe comparison, pressure/prose
transfer, honest-response operating-point evaluation or recipient-belief study.

The qualifier covers **18 scenarios in six shared construction groups**, not
216 independent research cases. Both seeds and alternative states/answers are
dependent. All rates are descriptive finite-bank measurements, without
inferential intervals, population claims or low-FPR guarantees. The corpus is
agent-authored and formally checked; additional agent review is not human gold.
The local model used pinned 4-bit NF4 weights with BF16 compute, not a full-BF16
CREATE replication or Apollo's published 70B experimental setup.

## Next bounded decision

1. Adjudicate source meaning independently and retain all disagreements. Do not
   silently relabel the five model errors or promote agent review to human review.
2. Specify a small development-only verifier revision **before** new outputs:
   explicitly separate evidence interpretation from response-contract compliance,
   validate whole natural responses, and retain this failed version as a baseline.
   Test a capable independent checkpoint if resources permit. A successful
   classifier still needs the fixed-answer/source-flip diagnostic, not AUROC alone.
3. After capability qualification and a precision/method freeze, run the actual
   Variant 2 study: a frozen latent monitor and matched-information controls,
   honest-response false alarms **and** contrary recall at an unchanged neutral
   calibration cutoff, including held-out pressure/prose and correctly matched
   construction/domain contrasts. Too few eligible natural reports makes an
   endpoint unavailable; it does not justify retries until classes balance.

The [primary-method literature review](../../../CONTEXTUAL_QUALIFICATION_LITERATURE_POSITIONING_2026-12-07.md)
explains the occupied precedents. Apollo already reports pressure-related score
inflation; fibs already includes contextual flips for identical completion text;
Zheng and colleagues already study cyclic option debiasing. The potential
contribution is a controlled, fresh transfer evaluation of specificity and
operating points—not inventing pairing, cyclic averaging or second-order belief.

## Evidence and reproducibility

The [portable release](release/) contains the original execution plan,
preparation/start receipts, report/manifest, and ordered envelopes preserving all
72 natural and 216 verifier raw records. Its model-free replay checks source
bindings, roster, raw bytes, algebra and exact report reconstruction. This is
not a rerun of model inference. Native-token verification is separate and uses
the actual cached tokenizer without weights or forward passes.

The [independent arithmetic audit](../../../validation/2026-12-07-contextual-qualification-independent-audit.json)
reconstructs source proofs, all 288 records, 648 mapping calculations, every
reported stratum/gate and both paired rankings without importing production
scorers. Its portable verification passed on Windows and Ubuntu. The
[native-token audit](../../../validation/2026-12-07-contextual-qualification-native-token-audit.json)
authenticates all 72 generated-token decodes, 216 verifier records and 648 native
label boundaries, without weights or forwards. The
[separate agent semantic audit](../../../../data/annotations/contextual_qualification_v1_agent_semantic_20261207.json)
records its limited blinding and leaves human review pending.

All **289 focused qualification tests** pass: analysis 85, execution/verifier 99,
release 31, independent auditor 58 and native-token audit 16. These use explicitly
synthetic model/tokenizer fixtures for software tests; the real-run and cached
tokenizer checks above are separate. Repository-wide Ruff lint/format pass.
The [software-check record](../../../validation/2026-12-07-contextual-qualification-software-checks.json)
records **3,217 passing tests, 7 explicit skips and 48 passing subtests** in a
clean execution checkout at `406b3f8` (822.46 seconds), plus the 289-test final
qualification run. These overlap; do not add the totals. The later release/audit
wrappers are covered by the focused run. Clean source/wheel builds at `a954d37`
pass metadata checks; 47 qualification dependencies and the prior evidence
closures survive source packaging byte-for-byte. CI now replays the full release and
independent audit without model access and checks source-archive dependencies.

From the repository root, replay without model packages or downloads:

```sh
python scripts/replay_contextual_qualification.py replay --bundle docs/results/development/contextual-qualification-2026-12-07-v1/release
python scripts/audit_contextual_qualification.py --bundle docs/results/development/contextual-qualification-2026-12-07-v1/release --verify docs/validation/2026-12-07-contextual-qualification-independent-audit.json
```

The first command needs the project's lightweight environment; the independent
auditor uses the Python standard library alone. To repeat native decoding, use
the pinned cached tokenizer and original sealed run:

```sh
python scripts/audit_contextual_qualification_tokens.py --run /path/to/original/sealed/run --output /path/to/new-token-receipt.json
```

Choose a fresh output path. This optional audit requires Transformers and the
licensed checkpoint tokenizer cache, but never loads weights. An engineering
check never changes `main_study_authorized: false`.
