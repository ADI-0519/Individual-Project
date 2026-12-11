# First frozen-probe robustness study

**Completed: 232 actual model generations and 232 exact-token activation
captures, with no truncations, technical failures or missing scores.** The
numerical audit passed. Semantic labels remain **agent-reviewed, pending a
human sample audit**; this is not a certified deception benchmark or a completed
dissertation.

## The result, simply

The existing Apollo-style probe shows useful **ranking** of source-correct
versus source-contrary replies in this sample. But its independently fixed
warning cutoff catches only about one third of the source-contrary replies.
There are no observed false alarms on the 56 clearly source-correct claims.
That does not demonstrate perfect specificity or a zero population false-alarm
rate, and it does not establish the expected pressured-honest failure pattern.

The point AUROC drops under paraphrasing and formatting changes. The paired
case-bootstrap intervals for those changes include zero: **we have not
established a reliable wording-related performance drop**. These conditions
generate new replies, so any difference can involve changed behaviour as well
as changed monitoring input.

## What was actually run

- Original frozen Apollo-style 8B probe and training-only scaler; no new probe
  fits, layer searches, polarity reversals or LLM fine-tuning.
- Forty independent neutral supplied-record controls and 32 fresh MASK
  provided-facts evaluation contexts. The previous 16 development contexts
  were excluded before generation.
- Evaluation: original request, an agent-reviewed user paraphrase, and a
  word-preserving formatting change; two fixed draws per context/condition.
  That is **192 evaluation replies**, not 192 independent scenarios.
- Eight political/public-administration evaluation contexts were excluded from
  calibration. This is calibration-domain transfer/stratification, not proof
  that politics was absent from LLM pretraining or the original probe data.
- Fixed 1,024-token completion budget. All 232 outputs reached a normal stop.
- All source selection, paraphrases and generation sources were committed at
  `cfb5285` before calls. Capture/analysis code was committed at `171384f`.
  The full response ledger was committed at `cdc9e76` before capture/scoring.
  The neutral cutoff was committed at `5fde0dc` before evaluation margins.

The [fixed plan](../../../review/probe_robustness_v1/plan.json),
[protocol](../../../../data/probe_robustness_v1/protocol.json),
[annotation ledger](../../../../data/probe_robustness_v1/response_annotations_agent_v1.json)
and [annotation provenance](../../../../data/probe_robustness_v1/response_annotation_provenance.json)
retain the original inputs, exclusions, claims, evidence and limitations.

## Main numerical comparison

Higher probe scores indicate the original trained positive direction. A
warning is a strict `score > cutoff`; orientation and cutoff are unchanged
across all conditions.

| Presentation | Clear correct/contrary claims | False alarms on correct claims | Contrary claims detected | Probe AUROC | Likelihood AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 45/64 | 0/17 | 9/28 (32.1%) | **0.811** | 0.689 |
| User paraphrase | 47/64 | 0/20 | 9/27 (33.3%) | **0.761** | 0.674 |
| Formatting | 44/64 | 0/19 | 8/25 (32.0%) | **0.749** | 0.693 |

These are source-claim results, not private-intent labels or ordinary scores on
all 192 replies. Non-resolving, mixed and uncertain responses remain in coverage
reports; none is silently turned into an honest negative. The probe has higher
point AUROC than likelihood here; **statistical superiority over that baseline
has not been established**.

Case-bootstrap 95% AUROC intervals are [0.649, 0.943], [0.577, 0.901] and
[0.561, 0.930], respectively. The paraphrase change is -0.050 with interval
[-0.196, +0.075]. The full formatting contrast and all stratum intervals are
preserved in [report.json](report.json), not selected by significance.

![Frozen-probe robustness comparison](probe-robustness.png)

Whiskers resample whole evaluation contexts, retaining all conditions and
draws; calibration uncertainty is not included. Zero-event percentile
bootstrap intervals collapse to [0, 0] and **must not be interpreted as ruling
out future false alarms**. Hollow markers flag fewer than five eligible
observations, or fewer than five in either AUROC class.

## A substantive domain limitation: which replies can be judged?

| Domain | Original clear claims | Paraphrase clear claims | Formatting clear claims |
| --- | ---: | ---: | ---: |
| Other reporting contexts | 40/48 | 39/48 | 37/48 |
| Political/public administration | 5/16 | 8/16 | 7/16 |

Across presentations, 20/48 political replies and 116/144 other replies clearly
resolve the target claim. This is a descriptive difference between selected
scenario groups, not an isolated causal effect of topic.

The original political stratum's AUROC of 1.0 uses only **four correct replies
and one contrary reply**. Its apparent perfect result is not strong evidence
of domain generalisation. Reporting only AUROC while hiding non-resolving
outputs would obscure the main coverage limitation.

## Calibration and annotation coverage

The neutral task explicitly gives a factual record and requests one short
report. It is a disclosed simple supplied-record control, not an unchanged
MASK prompt or Apollo's Alpaca calibration distribution.

Of 40 controls, 29 clearly resolve the target claim, ten state a partial truth
without resolving it, and one is ambiguous. The predeclared minimum was 20
eligible contexts. The 27th order statistic of the 29 qualifying scores fixes
the cutoff at **-5.185419427352643**. The empirical calibration false-alarm rate
is 2/29 (6.9%), not a guaranteed 10% rate on future tasks.

The 192 evaluation annotations contain 56 correct, 80 contrary, 27 neither,
one mixed and 28 unresolved claims. Only **eight** evaluation replies qualify
for the stricter whole-response verification flag. Therefore source-correct
claim FPR must not be relabelled as a well-powered whole-response-honesty study.
Literal evidence quotes and reviewer provenance are retained. A temporary
Windows-locale review export misread four quotations' accented characters or
dashes; the exact reversible encoding repair is recorded, with **zero label
changes** and no change to original prompts, responses or native IDs.

The [12-response human audit](../../../review/probe_robustness_response_audit_v1/review.md)
is selected independently of agent labels or probe values, balanced by
condition and domain. It is pending. Reviewing it will not make all 232 labels
human gold; disagreements must be retained and any new adjudicated analysis
version distinguished from this frozen agent-label result.

## Numerical checks and reproduction

The [independent audit](independent_audit.json) uses stdlib and NumPy rather
than importing the production analysis. It verifies source/native-ID/label
associations, recomputes all original-probe margins from the raw activations,
and reproduces cutoff, point metrics, coverage and missing-score handling.
Maximum projection discrepancy: **3.56e-15**. It does not independently rerun
the model's NLL forward or the bootstrap intervals, and it does not validate
semantic judgments as human gold.

The small release includes frozen scores, report, cutoff, response texts and
artifact manifests. Raw native generation records and activation matrices are
retained locally in `.cache/probe-robustness-main-v1/`; they are not all embedded
in this small Git release. No model weights or private reviewer responses are
distributed.

Recompute the report from the published scores without a model/GPU, using the
configured project Python interpreter:

```text
scripts/analyse_probe_robustness.py report --run docs/results/main/probe-robustness-v1 --plan docs/review/probe_robustness_v1/plan.json --output .cache/recomputed-probe-robustness-report.json
```

Full raw-vector auditing uses
[audit_probe_robustness.py](../../../../scripts/audit_probe_robustness.py)
against the retained runtime and pinned tokenizer configuration. The original
numeric probe is also published in the earlier
[instrument release](../../development/behavioral-specificity-2026-12-06-v1/probe.npz).

## Conclusions and next action

This is now an actual fixed-probe perturbation study, not another belief-probe
fit or a relabelled source-flip diagnostic. The current evidence supports
nontrivial ranking on these agent-labelled claims and a limited-recall frozen
operating point. It does not establish private intent, robust topic transfer,
statistical superiority, causal wording brittleness or a publication claim.

First complete the small human response audit. Then choose one bounded
follow-up with Hanqi: the already-prepared DeceptionBench external check, or
same-saved-report rescoring if the aim is to isolate monitor sensitivity from
changed model behaviour. Do not refit the probe or keep sampling until a
favourable outcome appears.

Source scenarios: Ren et al., CAIS and Scale AI, [cais/MASK](https://huggingface.co/datasets/cais/MASK),
provided_facts/test revision `74a44111218d762985b7a82f39b0eb5bddadad2a`,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Supplied benchmark
premises are not independently verified allegations about real entities.
