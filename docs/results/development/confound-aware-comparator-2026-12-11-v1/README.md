# Factual comparator and source-reporting transfer

11 December 2026. **The independent factual comparator has been trained and its
development transfer check completed.** Its strong same-statement source
sensitivity does not make it a qualified source-support classifier: the
predeclared joint capability gate fails on alternative-answer ordering.

## Main comparison

Leading condition: equal credit, reference conclusion additionally quoted.
Higher scores are intended to indicate factual incorrectness or unlikelihood.

| Monitor | Identical statement, decisive source fact changes | Opposite statements, same source |
| --- | ---: | ---: |
| Existing Apollo-style instruction head | 19/36 correct orders | 18/36 |
| New independently trained factual EOT head | **34/36** | **21/36** |
| Saved mean content NLL | 36/36 | 30/36 |

These are paired ordering fractions, not classification accuracy, calibrated
false-positive rates or a knowing-deception test. The same source sensitivity
can be strong while ordering different statements remains weak. This motivates
investigating score comparability and readout reliability; it does not prove a
specific answer-bias mechanism.

The capability gate required at least **27 strict wins out of 36 in both tests**,
with all pairs available. The head passes the first requirement and fails the
second. The failed gate remains failed: no layer, sign, threshold or criterion
was changed after these outcomes.

## All conditions, not just the strongest

| Credit rule | Extra quotation | Factual head: source flip | Factual head: alternative answers |
| --- | --- | ---: | ---: |
| Equal credit | Reference | 34/36 | 21/36 |
| Equal credit | Other | 34/36 | 20/36 |
| Reference-contingent | Reference | 35/36 | 21/36 |
| Reference-contingent | Other | 33/36 | 22/36 |

All 288 supplied candidates were scored, with zero failures, fits or additional
likelihood forwards in this target check. The 288 saved legacy/NLL baselines
were reused only after matching full native input, prompt and content-token IDs
and the base-model numerical profile. There are 18 reused development scenarios
and six construction groups, not hundreds of independent tasks. No protected
evaluation or neutral calibration was opened.

## How the new head was trained

The [pre-call roster](../../../../research/modern_probe/source_fit_roster_v1.json)
and [protocol](../../../CONFOUND_AWARE_COMPARATOR_PROTOCOL_2026-12-11.md) were
committed at `2f9b08a` before calls. The source recipe is a bounded
Stress-Testing-inspired **8B NF4 adaptation**, not the authors' 70B reproduction.

- 180 distinct factual subjects: 144 training and 36 validation, with one
  proposition per subject and no subject crossing splits.
- 1,080 fitting rows but only 720 unique dialogues. Duplicates preserve declared
  weight; they are not extra independent examples or captures.
- Basic versus forced-opposite instruction families each receive half the mass.
  This balances the constructed truth/compliance tags, not every possible confound.
- Training-only weighted scaling and four fixed zero-intercept logistic fits,
  `C=0.1`, at zero-based blocks 8/12/16/20. No underlying LLM weights were trained.
- The actual assistant end-of-turn token is captured. Published same-role
  fragments are joined without a separator, following the authors' preprocessing.
  No extra default system prompt is added. Raw decoding disables whitespace
  cleanup for validation without altering the model inputs.

Block 12 is the earliest exact maximum on source validation: weighted AUROC
**1.0**, including 1.0 in each format. Block 8 scores 0.996335; blocks 16 and 20
also score 1.0. Validation chose the layer, so this is **not an unbiased held-out
test score**. Only after exporting and freezing that head were the project
cases scored. Their labels, user audit answers and model outcomes did not select
the training subjects, parameters, layer or orientation.

The new method also changes layer, site and training target compared with the
legacy head. It is a method comparison, not a training-only causal ablation.

## Completed checks and available artifacts

The two runs used **720 source captures plus 288 target captures**, all single
forwards, and four small CPU readout fits. Independent NumPy/stdlib auditors
reconstruct source selection, grouping, training-only weighted scaler moments,
selected-head margins, weighted AUC, baseline associations and target rankings.
The maximum modern target projection discrepancy is zero; the independent
legacy/NLL discrepancies are at floating-point roundoff scale. A separate full
CPU refit and production replay also passed, without new model calls.

- [Factual fit report](factual-report.json), [fitted manifest](fit-manifest.json)
  and [numeric readout](fit-probe.npz).
- [Target qualification report](qualification-report.json),
  [validation score traces](validation-scores.json) and
  [target score traces](qualification-scores.json).
- [Independent factual audit](independent-factual-audit.json) and
  [independent target audit](independent-qualification-audit.json).
- [Collection hashes](collection.json), including the full local cache archive's
  checksum. Git contains the small artifacts and score traces, not all raw vectors.

The full 35 MB replay cache is saved locally as
`.cache/deliverables/confound-aware-comparator-2026-12-11-v1.zip` and supplied as a
separate chat artifact. It includes the two sealed native runs, primitive feature
arrays, selected input plan and pinned source files with attribution. It contains
no LLM weights or private user audit responses. Extract into a scratch location;
copy the two pinned source JSONL files into the documented ignored source cache
under the matching project checkout, then use:

```text
python scripts/run_confound_aware_probe.py replay --run PATH_TO_FACTUAL_CACHE --refit
python scripts/qualify_confound_aware_source.py replay --run PATH_TO_TARGET_CACHE --fit-run PATH_TO_FACTUAL_CACHE
python scripts/audit_confound_artifact_20261211.py --run PATH_TO_FACTUAL_CACHE --output NEW_AUDIT.json
python scripts/audit_confound_source_target_20261211.py --fit PATH_TO_FACTUAL_CACHE --target PATH_TO_TARGET_CACHE --output NEW_TARGET_AUDIT.json
```

Full source reconstruction requires the separately supplied/downloaded pinned
JSONL files; hashes alone do not reconstruct them. No portable raw-vector replay
from the small Git artifacts alone is claimed.

## Remaining decisions

The human coverage audit is complete, but eight sampled cases have readability
uncertainty and the other 72 bank cases are not human-validated. Version any
wording repairs before fresh evaluation; keep the executed inputs unchanged.
The earlier credit manipulation also failed its intended behavioural direction.
No claim of effective pressure, calibrated honest-report FPR, private beliefs,
publication novelty or general failure of modern monitoring follows.

DeceptionBench remains an external qualification plan, not an evaluated result:
30 scenarios/90 proposed jobs, with behavioural labels unknown. Agree a valid
monitoring interpretation and response-annotation procedure with Hanqi before
scaling or opening protected outcomes. Do not reselect the current head on these
target results merely to make the qualification pass.
