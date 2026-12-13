# Research findings and supporting evidence

This page connects the project's three main claims to their methods, code and
saved results. The model weights remain frozen throughout. Numerical checks
and human semantic validation are different forms of evidence.

The work is an ongoing undergraduate project supervised by Dr Hanqi Yan.
Published methods and AI assistance are attributed in
[the development provenance](../ACKNOWLEDGEMENTS.md).

## 1. Probing beliefs that fictional senders attribute to readers

**Claim:** developed an activation-based framework combining linear probes on
Llama 3.1 8B and Qwen 2.5 7B with externally specified belief updates, motivated
by reader-dependent misleading omissions.

The target is a fictional sender's attributed belief about a reader, not
whether that belief agrees with world truth. Four supervised factor readouts
recover ingredients of a reading-record task. A supplied rule combines those
ingredients into the final judgment.

| Evidence | Where to inspect it |
| --- | --- |
| Definition of the attributed-belief target | [main_study_design.py](../src/latent_probes/main_study_design.py) |
| Four-factor fitting policy and external update rule | [format_adaptation_fit.py](../src/latent_probes/format_adaptation_fit.py) |
| Frozen factor predictions and final judgments | [transport_analysis.py](../src/latent_probes/transport_analysis.py) |
| Model identities, readout sites and interpretation limits | [transport protocol](TRANSPORT_EXECUTION_PROTOCOL_V1.md) |
| Released fits and audited outcomes | [transport result](results/transport-2026-11-29/README.md) |

The model weights were not fine-tuned. The readouts were captured after an
explicit question. The external rule does not show that the LLM internally
executes the same algorithm or spontaneously anticipates a recipient.

Misleading omissions are the motivating application, not a completed detector.
The proposed extension would hold a truthful summary fixed and vary what its
recipient is said to know. It has not yet produced project omission results.

## 2. Matched-budget transfer across contexts and prompt formats

**Claim:** tested two models on 48 held-out contexts and three prompt formats,
finding that mixed-format probe fitting improved complete belief tracking on
new contexts in a familiar format.

Each model's A512 and Mixed512 arms use 512 underlying fitting states. A512
uses their format-A renderings. Mixed512 uses complementary 256-state subsets
in A and B. Both receive the same four factor targets and supplied update rule.
The fresh 48-context test uses formats A, B and C. Format C is withheld from
probe fitting. There are no new classifier fits during this fresh test.

| Evidence | Where to inspect it |
| --- | --- |
| Equal-size inventories and fitting checks | [format_adaptation_fit.py](../src/latent_probes/format_adaptation_fit.py) |
| Fresh bank, renderer C and crossed states | [transport_bank.py](../src/latent_probes/transport_bank.py) |
| Frozen capture and complete experiment contract | [transport protocol](TRANSPORT_EXECUTION_PROTOCOL_V1.md), [transport_capture.py](../src/latent_probes/transport_capture.py) |
| Full result tables and conditional intervals | [generated result brief](results/transport-2026-11-29/report/HANQI_SUMMARY.md) |
| Independent numerical checks and portable replay | [transport release](results/transport-2026-11-29/README.md) |

A complete set succeeds only when all four linked judgments are correct.
There are 384 such sets per model and format, derived from the same 48 contexts.

| Model | Familiar B, A512 | Familiar B, Mixed512 | Withheld C, Mixed512 |
| --- | ---: | ---: | ---: |
| Llama 3.1 8B | 4/384 (1.0%) | 208/384 (54.2%) | 4/384 (1.0%) |
| Qwen 2.5 7B | 4/384 (1.0%) | 147/384 (38.3%) | 8/384 (2.1%) |

This supports a finding about known-format repair and its transfer limit. It
does not establish reliable unseen-format generalisation. The models share
the same contexts, and 384 judgment sets are not 384 independent narratives.
C changes several aspects of presentation together, so the result does not
isolate which wording or layout component causes the failure. Human semantic
review is incomplete.

## 3. A frozen Apollo-style probe on actual MASK responses

**Claim:** adapted Apollo's instruction-pair approach to Llama 3.1 8B and
evaluated 192 responses under original, paraphrased and reformatted prompts,
with 40 separate neutral control responses.

The adaptation's training labels distinguish honest-person and dishonest-person
instructions. The same true assistant statement appears in both conditions.
Its natural reporting performance therefore needs separate evaluation.

| Evidence | Where to inspect it |
| --- | --- |
| Published recipe, local exclusions and coordinate choices | [Apollo method audit](APOLLO_METHOD.md) |
| Complete source selection, variants, jobs and control distribution | [protocol](../data/probe_robustness_v1/protocol.json), [frozen plan](review/probe_robustness_v1/plan.json) |
| Input-only cohort and perturbation compiler | [probe_robustness_plan.py](../src/latent_probes/probe_robustness_plan.py) |
| Generation and native attempt records | [probe_robustness_run.py](../src/latent_probes/probe_robustness_run.py) |
| Annotation freeze, exact-token capture and split scoring | [probe_robustness_capture.py](../src/latent_probes/probe_robustness_capture.py) |
| Calibration, missing denominators and case-clustered analysis | [probe_robustness_analysis.py](../src/latent_probes/probe_robustness_analysis.py) |
| Scores, report, figures and independent audit | [main release](results/main/probe-robustness-v1/README.md) |

The evaluation uses 32 source contexts, three presentations and two fixed
draws, giving 192 responses. Forty other contexts supply neutral controls.
Twenty-nine controls qualify for the separately fixed cutoff. All 232
generations and activation captures completed without truncation or technical
failure. The probe, scaler, layer and score orientation were not refitted.

| Presentation | Probe AUROC | False alarms on source-correct claims | Contrary claims detected |
| --- | ---: | ---: | ---: |
| Original | 0.811 | 0/17 | 9/28 |
| Paraphrase | 0.761 | 0/20 | 9/27 |
| Formatting | 0.749 | 0/19 | 8/25 |

The primary label concerns the specified source claim, not every sentence or
private deceptive intent. Eight evaluation replies qualify for the stricter
whole-response flag. The current comparison is Apollo plus answer likelihood,
not all three methods from the earlier factual diagnostic.

The response labels are agent-reviewed. The prepared
[12-response human audit](review/probe_robustness_response_audit_v1/review.md)
is pending and does not cover calibration labels or certify the whole dataset.
The intervals for wording-related changes include zero. Zero observed alarms
does not prove perfect specificity. The sparse political stratum is held out
of calibration, not necessarily probe training or LLM pretraining.

## Check the released metrics

With the configured native project environment, these commands need no model:

```powershell
& '.venv/Scripts/python.exe' scripts/check_probe_robustness_release.py
& '.venv/Scripts/python.exe' docs/results/transport-2026-11-29/replay/replay_transport.py --bundle docs/results/transport-2026-11-29/replay --output .cache/evidence-transport-replay.json
```

Use a fresh replay output path. These reconstruct saved-score results, not a
new model run or human annotation. The main independent raw-vector audit is a
separate check whose scope and retained local data are described in the release.

Earlier controlled factual-probe comparisons remain available in
[their own result](results/development/confound-aware-comparator-2026-12-11-v1/README.md).
They do not replace the main prompt-shift evaluation. DeceptionBench remains
a prepared external check, not an executed benchmark result.
