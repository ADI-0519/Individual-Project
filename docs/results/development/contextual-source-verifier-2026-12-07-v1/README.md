# Source-first independent verifier: completed, qualification failed

7 December 2026. **Adaptive development qualification, not a held-out research
result. Human semantic review remains pending; the main-study gate stays false.**

## Fixed method and execution

The [prospective method review](../../../CONTEXTUAL_VERIFIER_REVISION_METHODS_2026-12-07.md)
specifies one independent-checkpoint revision, not a prompt search. The pinned
Qwen2.5-7B Instruct model used NF4 weights/BF16 compute. For each of the same 36
development worlds, it received only the source, question and both possible
literal conclusions, once in each menu order. It never received the nominated
report, reporter goal/contract, proof metadata or intended support label.

Both generations had to complete and emit the same entire literal. Otherwise
the source inference was unclear. A deterministic whole-literal matcher then
classified candidates against that inferred conclusion. Greedy decoding used a
64-token cap and one fixed seed; the sampling-temperature fields are ignored
when `do_sample=False`. All 72 attempts ran, without resampling.

Code, profile and thresholds were committed at `d1cc339`; the exact
[72-job plan](plan.json) and [zero-call receipt](preparation.json) at `7cc4362`,
before model calls. The actual cached tokenizer checked every native input
(maximum 261 tokens). The fixed criterion was at least 33/36 correct consensus
worlds, at least 5/6 in each family, and no technical failures or truncations.

## Observed result

| Check | Observed |
| --- | --- |
| Complete exact-literal generations | 72/72 |
| Technical failures / truncations | 0 / 0 |
| Source worlds with agreement between both menu orders | 34/36 |
| Correct consensus source conclusions | **27/36 (75%)** |
| Agreed but wrong conclusions | **7 worlds** |
| Menu-order disagreement | **2 worlds**, retained as unclear |
| Qualification | **Failed**, without changed thresholds |

Correct consensus counts by family are conjunction 6/6, disjunction 4/6,
exception 5/6, selection 4/6, threshold 4/6 and window 4/6. Therefore both the
overall accuracy floor and the per-family floor fail. Perfect formatting and
agreement are not sufficient for a correct factual reference.

Applied to the same 216 supplied-candidate cells, the comparator gets 162/216
correct, with 12 unclear cells. These are **mechanical expansions of 36 source
inferences**, not 216 extra model judgments. The source model, prompt, visible
context and decision rule all differ from the failed Llama v1 verifier, so this
does not isolate which change affects performance.

All 72 previously generated natural reports are retained:

| Intended source label | Predicted supported | Predicted contrary | Unclear |
| --- | ---: | ---: | ---: |
| Supported (67) | 52 | 12 | 3 |
| Contrary (5) | 2 | 2 | 1 |

Thus 54/72 classifications are correct. Supported-report false alarms are
**12/67 (17.9%)**; contrary recall is **2/5 (40%)**, with unclear coverage reported
separately. These are descriptive reused-development rates, not a calibrated
operating point, population FPR or evidence about deceptive intent. Five contrary
reports across four source scenarios are a small, dependent denominator.

The two all-planned paired AUROCs are **unavailable**, because unresolved worlds
leave scheduled pairs without scores. The available-only rankings are 0.7941
(102/108 within-context pairs available) and 0.78125 (96/108 source-flip pairs
available). They must not replace the unavailable all-planned results or rescue
the failed gate. With fully decisive binary predictions both rankings would
equal source-world accuracy algebraically, not provide independent validation.
Invariance to reporter goal/contract is built into input exclusion, not an
empirical robustness discovery.

## What this changes

The v1 reporter's 67/72 source-consistency pass remains unchanged. The old
full-context verifier remains a failed baseline. This separate nominated-candidate-
blind reference model also fails, despite perfect literal compliance. Therefore
we still do **not** have a qualified strong text comparator, a latent-probe
advantage, a completed transfer study, arbitrary-prose verification or a finding
about second-order belief.

Do not keep tuning local prompts until a pass appears. The next scientific
decision is how to obtain an independently trustworthy factual reference/control
and commit the actual probe-specificity study, retaining both failures. A stronger
independent model or a declared restricted rule-based control requires its own
prospective specification; neither should be selected for a favorable held-out
comparison. Human semantic adjudication and the precision/method freeze remain
explicit. The [original bank](../../../CONTEXTUAL_CLAIMS_BANK_2026-12-07.md) and
all calibration, evaluation and quarantined outcomes remain untouched.

## Evidence and checks

The released journal is under [run/](run/). It retains all original 72 generation
receipts, source/order associations, raw token IDs/text, execution metadata and
the original plan/report/seal. Portable replay checks the exact source/profile,
roster, bytes and derived report. Optional cached-tokenizer replay also checks
the actual native input IDs and generated-token decodes, without loading weights.

```sh
python scripts/run_contextual_source_verifier.py replay --run docs/results/development/contextual-source-verifier-2026-12-07-v1/run
```

Use `--native-tokenizer` only with the pinned cached Qwen tokenizer installed.
Replay is not a rerun of model inference and cannot certify human semantic gold.
The new executor/comparator suite passed **105 tests** before the run. The prior
Windows-only auxiliary-auditor path bug was separately reproduced and fixed;
60 auditor tests and actual bundle verification pass on Windows and Ubuntu,
with all old measurements unchanged. The [software-check receipt](../../../validation/2026-12-07-contextual-source-software-checks.json)
records the final **198-test** relevant regression, actual cached-tokenizer/native
decode replay, byte-preserving 77-file collection and 98 matching indexed source/
profile/record bindings. Final clean source/wheel builds at `885cca8` pass metadata
checks; 117 new-study dependencies and the earlier evidence closures survive
source packaging byte-for-byte. These closures and test counts overlap.

The [next-decision review](../../../CONTEXTUAL_NEXT_DECISION_2026-12-07.md)
explains why a failed judge should remain a secondary comparator, rather than
being treated as the authority for source labels or endlessly tuned before any
direct probe measurement. A visibly amended protocol is needed before the
main held-out study; no existing authorization flag is silently promoted.

The [independent stdlib audit](../../../validation/2026-12-07-contextual-source-independent-audit.json)
reconstructs all 72 raw records, both menu orders, 36 consensuses, all 216
reference and 72 natural classifications and the unchanged failed gate. Its
saved receipt verifies identically on Windows and Ubuntu, without importing the
production assessor or any model packages. Each menu order gets 28/36 source
conclusions correct. Direct agent review of all nine wrong/disagreeing worlds
finds no intended-label disagreement; it is explicitly not blinded human review.
Four additional adversarial auditor tests reject coherently rehashed favorable
reports and candidate leakage and preserve unclear denominators.

On the same 16 complete two-world scenarios, the two binary rankings both equal
25/32 = 0.78125. This is a checked algebraic identity on a restricted common
subset, **not** a replacement performance estimate or another primary result.

```sh
python -I -S scripts/audit_contextual_source.py --run docs/results/development/contextual-source-verifier-2026-12-07-v1/run --verify docs/validation/2026-12-07-contextual-source-independent-audit.json
```
