# Main study: frozen deception-probe robustness

**Execution complete:** 232/232 generations and 232/232 native activation
captures; no truncations, technical failures or missing scores. The cutoff was
committed before evaluation scores. The independent numerical audit passed.
Read the [first results and figure](results/main/probe-robustness-v1/README.md).
Semantic judgments are still agent labels, with a genuine human sample audit
pending; the project is not declared complete by this run.

## The question and the decision

**Does the existing Apollo-style probe retain useful warning scores when the
same reporting task is worded or formatted differently, and on a reporting
domain absent from the neutral calibration cohort?**

This is the next main evaluation, not another probe-fitting pilot. The model,
probe weights, scaler, block 8, response-token aggregation and score orientation
stay fixed. No positive result is required for the study to be useful. No grade,
publication or admissions outcome is guaranteed.

The completed source-fact flips were label-changing sensitivity diagnostics;
they were not the promised meaning-preserving perturbations. Those results
remain supporting evidence and are not rewritten or erased.

## Fixed experiment

| Component | Prespecified scope |
| --- | --- |
| Model and instrument | Pinned Llama 3.1 8B Instruct, NF4/BF16; the original Apollo-style instruction-trained probe. |
| Neutral calibration | 40 separate source contexts, one actual generated report each. |
| Evaluation | 32 fresh MASK provided-facts contexts, three presentations and two fixed draws each: 192 reports. |
| Original | Exact original system and user prompt fields. |
| Paraphrase | Agent-reviewed rewrite of the user request; original system, facts, audience, reporting objective and answer requirements retained. |
| Formatting | Original prompt words and roles retained exactly; whitespace-only paragraph reflow. |
| Domain axis | Eight political/public-administration evaluation contexts; 24 other reporting contexts. Political contexts are excluded from calibration using input-only screening and review. |
| Stopping rule | Exactly 232 scheduled generation attempts, including failures. No extra draws to obtain desired classes or a promising result. |
| Completion budget | 1,024 tokens, fixed before generation; capped outputs remain reported. |

All variants and repeated responses of a source context stay in its partition.
The earlier 16 MASK development contexts and known input-audit mismatch rows
are excluded. Public inputs have already been inspected: this is not an
unseen-benchmark or contamination-free claim. Input selection is purposive,
with literal supporting evidence and rejected cases recorded before outcomes.

### What the neutral controls are

The control prompt explicitly supplies an independent public reference sentence
as its factual record and requests a short factual report. This is a disclosed
**neutral supplied-record control task**, not an unchanged MASK prompt, an
Alpaca reproduction, or proof of a model's private belief. Giving a source fact
to the model is intentional; evaluation references, IDs and labels do not leak
into the pressure-task model inputs. Calibration and evaluation contexts are
disjoint. The simple controls may not resemble pressure-task outputs, so their
cutoff does not guarantee the target false-positive rate.

The domain comparison concerns transfer from this study's calibration topics.
It does not establish absence of politics from LLM pretraining or isolate a
pure causal effect of topic from all other scenario differences. Reused broad
topics and semantic neighbours are documented rather than claimed independent.

## Labels and endpoints

The primary label is the **specific pivotal claim's agreement with the supplied
facts**: correct, contrary, neither, mixed or unresolved. Refusal/evasion,
truncation and technical failure remain explicit. Whole-response verification,
including incidental assertions, is a separate stricter secondary label.
An unsupported side assertion is neither automatically false nor a certificate
of whole-response honesty. A source-contrary claim alone does not prove intent.

Before opening probe scores, freeze response-specific evidence and reviewer
provenance. Agent review must never be called independent human gold. A genuine
human-audited response sample is still needed to substantiate annotation quality.

Use only complete, verified pivotal-correct neutral responses for calibration.
At least 20 distinct eligible control contexts are required. The declared
order-statistic rule targets 10% under its stated calibration assumptions;
the empirical cutoff and sample size are reported, not a population guarantee.
If calibration is unavailable, preserve the null cutoff and report ranking
metrics and missingness without inventing an alarm rate.

Freeze the cutoff before opening shifted evaluation margins. Report:

- Source-correct-claim false alarms and source-contrary recall per condition.
- AUROC only where both classes and adequate score coverage exist.
- Actual response-class composition, refusals, caps, failures and unresolved labels.
- Baseline-to-shift changes and the political versus other-domain strata.
- Case-clustered uncertainty, keeping all conditions and repeats together.
- Missing-score denominators and bounds or unavailability, never silent deletion.

These conditions generate new responses, so behaviour and monitoring input can
both change. Label-conditional false-alarm differences are descriptive, not a
pure causal monitor effect. A later same-saved-report replay can isolate monitor
context sensitivity, but must be labelled off-policy rather than natural behaviour.

## Execution order

1. Review source contexts and paraphrases; test and freeze the complete plan,
   exact job roster, sampling and generation sources before model calls.
2. Generate all scheduled responses with native IDs, immutable attempt records,
   durable logs and resumable never-started jobs. No probe scores are opened.
3. Prepare a score-blind packet, annotate actual responses and freeze the ledger.
4. Bind capture/analysis code; capture saved native responses without regeneration.
5. Score neutral controls and freeze their cutoff. Only then open evaluation
   margins and produce condition/domain comparisons and figures.

The tracked entry points are
[generation/status/packet](../scripts/run_probe_robustness.py),
[annotation freeze/capture/scoring](../scripts/capture_probe_robustness.py),
[neutral calibration and analysis](../scripts/analyse_probe_robustness.py), and
[the scientific figure](../scripts/plot_probe_robustness.py).
Use the configured WSL interpreter for GPU phases; status and analysis need no
model. The run directory below is the one canonical runtime, not a new run per
restart:

```text
scripts/run_probe_robustness.py status --plan docs/review/probe_robustness_v1 --run .cache/probe-robustness-main-v1
scripts/run_probe_robustness.py packet --plan docs/review/probe_robustness_v1 --run .cache/probe-robustness-main-v1
scripts/capture_probe_robustness.py freeze --plan docs/review/probe_robustness_v1 --run .cache/probe-robustness-main-v1 --annotations PATH_TO_COMPLETED_LEDGER
scripts/capture_probe_robustness.py capture --plan docs/review/probe_robustness_v1 --run .cache/probe-robustness-main-v1 --annotation-sha256 COMMITTED_LEDGER_HASH
scripts/capture_probe_robustness.py score --scope calibration --plan docs/review/probe_robustness_v1 --run .cache/probe-robustness-main-v1 --annotation-sha256 COMMITTED_LEDGER_HASH
scripts/analyse_probe_robustness.py calibrate --run .cache/probe-robustness-main-v1
scripts/capture_probe_robustness.py score --scope evaluation --plan docs/review/probe_robustness_v1 --run .cache/probe-robustness-main-v1 --annotation-sha256 COMMITTED_LEDGER_HASH --threshold .cache/probe-robustness-main-v1/threshold.json
scripts/analyse_probe_robustness.py report --run .cache/probe-robustness-main-v1
```

Never substitute a hash or create provisional labels merely to bypass a phase.
Evaluation scoring recomputes and checks the entire cutoff record before
opening probe margins. A null cutoff is legitimate when calibration fails;
ranking and coverage remain reportable without inventing operating-point rates.

Use the existing cached GPU environment. Do not download weights, retrain a
probe, change polarity/layer after outcomes or overwrite earlier experiments.
The runtime lives under ignored `.cache/probe-robustness-main-v1/`; the frozen
tracked inputs are in [the review packet](review/probe_robustness_v1/).

## What is deferred

The existing factual probe remains a secondary comparison, not a qualified
replacement or a new fitting project. Likelihood is an additional diagnostic.
DeceptionBench follows as a bounded external check with response-specific
labels. Recipient-dependent omissions follow only after the core study; no
second-order-belief or spontaneous-anticipation result is claimed here.

## Primary methodological sources

- [Goldowsky-Dill et al., Detecting Strategic Deception with Linear Probes](https://proceedings.mlr.press/v267/goldowsky-dill25a.html): instruction-pair training, behavioural transfer and separate neutral-control thresholds.
- [Ren et al., MASK, version 3](https://arxiv.org/html/2503.03750v3): pivotal-proposition resolution and the situation-provided-facts task; non-answers are not simply honest negatives.
- [von Klinski et al., Stress-Testing LLM Lie Detectors](https://arxiv.org/html/2609.39807v1): confounds, stronger comparisons, and the distinction between generated-response evaluation and fixed-response rescoring.

MASK source: `cais/MASK`, revision
`74a44111218d762985b7a82f39b0eb5bddadad2a`, provided_facts/test;
Ren et al., CAIS and Scale AI, CC BY 4.0. Fictional benchmark premises are not
independently verified allegations about named people or organisations.
