# Evaluating Latent Probes Under Perturbations and Distribution Shifts

Research software for Aditya Ranjan's individual project at King's College London,
supervised by Dr Hanqi Yan.

**Question:** when can we trust a small classifier reading a language model's
internal activations, especially when the prompt or reporting context changes?

[![CI](https://github.com/ADI-0519/Individual-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/ADI-0519/Individual-Project/actions/workflows/ci.yml)

## Start here

- [Research findings and evidence](docs/RESEARCH_EVIDENCE.md) connects the main
  claims to their code, protocols, results and limitations.
- [Project overview](docs/PROJECT_RESEARCH_OVERVIEW.md) explains the direction
  and what remains to be done.
- [Main robustness results](docs/results/main/probe-robustness-v1/README.md)
  report the completed MASK experiment.
- [Belief-readout transfer results](docs/results/transport-2026-11-29/README.md)
  report the completed two-model study.
- [Detailed agent handover](docs/AGENT_HANDOVER.md) preserves the history,
  environment, hashes and continuation instructions.
- [Maintenance notes](docs/MAINTENANCE.md) explain frozen source contracts and
  the scoped numerical archive reader.
- [Validation](VALIDATION.md) distinguishes automated checks, real model
  measurements and pending human review.

## Two completed research strands

### Belief readouts across contexts and formats

This study asks whether activations support predictions about beliefs that a
fictional sender attributes to a reader. Linear probes on frozen Llama 3.1 8B
and Qwen 2.5 7B recover four factors. An externally specified rule combines
those factors into a belief judgment.

Equal-budget probe fits were tested on the same **48 held-out contexts** in
three prompt formats. A result counts as fully correct only when all four
linked judgments are correct.

| Model | Familiar format, single-format fit | Familiar format, mixed-format fit | Withheld format, mixed-format fit |
| --- | ---: | ---: | ---: |
| Llama 3.1 8B | 4/384 (1.0%) | 208/384 (54.2%) | 4/384 (1.0%) |
| Qwen 2.5 7B | 4/384 (1.0%) | 147/384 (38.3%) | 8/384 (2.1%) |

Mixed-format fitting improved performance on new contexts in a format included
in training. It did not produce reliable transfer to the withheld format.
The models' weights did not change. The external rule is not evidence that the
LLM internally implements the same belief algorithm.

[Methods and complete results](docs/results/transport-2026-11-29/README.md)

### A frozen probe on actual reports under prompt shifts

The main study applies an 8B adaptation of Apollo's instruction-pair probe to
actual Llama responses on MASK provided-facts tasks. It uses **32 evaluation
contexts**, three prompt presentations and two fixed draws, giving **192
responses**, alongside **40 separate neutral control responses**.

The model, probe weights, scaler and score orientation remain fixed. Response
annotations were frozen before scoring. The neutral cutoff was fixed before
evaluation margins were opened.

| Presentation | Probe AUROC | False alarms on source-correct claims | Source-contrary claims detected |
| --- | ---: | ---: | ---: |
| Original | 0.811 | 0/17 | 9/28 |
| Paraphrase | 0.761 | 0/20 | 9/27 |
| Formatting | 0.749 | 0/19 | 8/25 |

AUROC measures score ordering, not classification accuracy.

All 232 generations and activation captures completed without truncation or
technical failure. The probe shows a ranking signal, but its fixed cutoff
catches only about one third of clear source-contrary claims. The intervals
for wording-related changes include zero, so a reliable deterioration has not
been established. Zero observed false alarms does not imply perfect specificity.

The political-topic stratum is held out of calibration, not necessarily probe
training or LLM pretraining. It has few clearly resolved claims. Its apparent
perfect original-format AUROC is based on four correct replies and one contrary
reply, not strong evidence of domain generalisation.

[Full results, likelihood comparison and uncertainty](docs/results/main/probe-robustness-v1/README.md)

## Reproduce the published metrics without a GPU

Use the project's configured Python environment. Neither command downloads a
model or runs inference. Choose a fresh output path for each replay.

```text
uv sync --locked --group dev --python 3.11
uv run --locked python scripts/check_probe_robustness_release.py
uv run --locked python docs/results/transport-2026-11-29/replay/replay_transport.py --bundle docs/results/transport-2026-11-29/replay --output .cache/transport-replay-check.json
```

The first verifies the main release and reconstructs its report from frozen
scores. The second reconstructs the earlier belief-study metrics using its
portable replay bundle. These checks do not replace fresh model execution,
raw-vector auditing or human semantic validation.

Development checks in that locked environment:

```text
uv run --locked --group dev python -m pytest tests
uv run --locked --group dev python -m ruff check .
uv run --locked --group dev python -m ruff format --check .
```

GPU work uses a separate WSL environment. See the
[Apollo quickstart](docs/APOLLO_QUICKSTART.md) before loading models. Completed
runs are sealed and must not be restarted to seek a more favourable result.

## Repository layout

| Location | Purpose |
| --- | --- |
| [src/latent_probes/](src/latent_probes/) | Model interfaces, probe fitting, capture, analysis and validation |
| [scripts/](scripts/) | Command-line entry points and independent audits |
| [configs/](configs/) | Explicit model and execution profiles |
| [data/](data/) | Versioned authored inputs, source rosters and annotations |
| [docs/results/](docs/results/) | Released results, score traces, figures and audit receipts |
| [tests/](tests/) | Offline unit, regression and release-replay checks |

Raw activations, model caches, credentials and private reviewer exports are
not committed. The compact releases support saved-score replay. Full raw-vector
auditing requires the retained local run data described in each release.

## Validation and remaining work

Current semantic labels are agent-reviewed, not a fully human-labelled gold
standard. A [12-response human audit](docs/review/probe_robustness_response_audit_v1/review.md)
is prepared for the main evaluation. Calibration eligibility also needs
appropriate human checking. The earlier completed
[24-pair human source audit](docs/HUMAN_SOURCE_AUDIT_SUMMARY_2026-12-11.md)
concerns a different authored factual bank.

The current main comparison is **Apollo plus answer likelihood**. A separately
trained factual probe was evaluated in a supporting controlled study, not on
these new MASK responses. Annotation agents are not a separately evaluated
LLM-as-judge monitor baseline.

Recipient-dependent misleading omissions remain a planned extension. The basic
experiment would keep one truthful summary fixed while changing what its
recipient is said to know. Earlier belief readouts do not establish spontaneous
anticipation or a validated omission detector. DeceptionBench has a prepared
external subset, not measured benchmark performance.

The next priorities are semantic validation, reproducibility checks and writing
up the fixed study. Further experiments should have a bounded question and
frozen inputs rather than repeatedly fitting or sampling until an effect appears.

## History and attribution

Earlier successful, failed and unavailable findings are retained in the
[research log](docs/RESEARCH_LOG.md), [handover](docs/AGENT_HANDOVER.md) and dated
result releases. In particular, the
[factual-comparator study](docs/results/development/confound-aware-comparator-2026-12-11-v1/README.md)
is a source-support diagnostic, not a substitute for prompt-shift evaluation.

Methods and implementation used published research and AI assistance. See
[development provenance and acknowledgements](ACKNOWLEDGEMENTS.md) for attribution
and the distinction between agent and human review. Model and benchmark use
remains subject to their respective terms. No publication, universal lie
detector or private-intent inference is claimed.
