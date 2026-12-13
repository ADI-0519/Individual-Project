# Validation

This project separates software checks, numerical reproduction, actual model
measurements and semantic review. Passing one does not establish the others.
The initial 18 November record covered 78 fixture tests and no real model run.
That record remains in Git history and does not describe the present state.

## Reproduce the reported results without models

From the repository root, using the configured native environment:

```powershell
& '.venv/Scripts/python.exe' scripts/check_probe_robustness_release.py
& '.venv/Scripts/python.exe' docs/results/transport-2026-11-29/replay/replay_transport.py --bundle docs/results/transport-2026-11-29/replay --output .cache/fresh-belief-replay.json
```

Use a fresh replay output path. The main checker verifies the release hashes
and reconstructs the full report from frozen scalar scores. The belief replay
reconstructs the two-model transfer metrics and their saved-data analysis.
Neither command downloads a model or runs inference.

## Software checks

CI runs the offline suite on Linux with Python 3.11 and 3.12, and Windows with
Python 3.11. It also runs numerical replay, lint, formatting, package and
presentation checks. The [workflow](.github/workflows/ci.yml) and repository
badge show the current results rather than a permanently copied pass count.

The maintenance review added focused checks for cross-runtime archive replay
and exact integer/boolean audit identities. All 63 compatibility, qualification
and auditor checks passed on both Python 3.11 and 3.12. The historical producers
and their saved results were not rewritten to obtain those passes.

For development:

```text
uv run --locked --group dev python -m pytest tests -m "not model"
uv run --locked --group dev python -m ruff check .
uv run --locked --group dev python -m ruff format --check .
```

Use a clean checkout for a repository-wide run. An older local belief-review
packet has a pre-existing edit that fails its frozen hash guard. The committed
packet validates. Do not discard user work or weaken the guard to obtain a
green local run. See the [isolation receipt](docs/validation/2026-12-11-robustness-legacy-packet-isolation.json).

Offline fixtures are explicitly marked and do not provide evidence about a
real language model. Model integration checks require an explicitly selected
runtime and belong to separately recorded experiments.

## Actual model evidence

| Study | Recorded evidence | Interpretation limit |
| --- | --- | --- |
| Attributed-belief transfer | Two frozen checkpoints, 48 shared fresh contexts, three formats, complete score traces and independent audits | Familiar-format gains do not establish reliable withheld-format transfer or the model's internal belief algorithm |
| MASK robustness | 232 actual responses and native activation captures, fixed source roster and cutoff, no truncation or technical failure | Focal source-claim labels are not whole-response honesty or private-intent labels |

The [research evidence map](docs/RESEARCH_EVIDENCE.md) links each claim to code,
protocols and results. The [main result](docs/results/main/probe-robustness-v1/README.md)
retains class counts, missingness, operating-point behaviour and uncertainty.
The independent raw-vector audit reproduced main projections to about
`3.6e-15`. The strengthened structural auditor also checks integer identities
without float tolerance. Its [new receipt](docs/validation/2026-12-13-merge-main-numerical-audit.json)
is separate from the original published audit.

The compact releases support saved-score replay. Full raw-vector auditing
requires the retained local activation/native-token cache and pinned public
tokenizer configuration. It is not a fresh checkpoint execution or an
independent repetition of the model's likelihood forward.

## Archived numerical precision

The Python 3.12 issue was traced to three old matched-report means differing
by at most `1.11e-16`. The [portable reader](src/latent_probes/archived_matched_replay.py)
retains the original validator and exact artifact hashes, with a narrowly
bounded comparison for finite mean values only. It rejects changed counts,
types, rates, signs, schemas and reference identities.

The [maintenance guide](docs/MAINTENANCE.md) explains the contract and the
[field-level diagnosis](docs/validation/2026-12-13-python312-matched-difference.json).
Receipts distinguish [exact Python 3.11 replay](docs/validation/2026-12-13-matched-portable-py311.json)
from [Python 3.12 numerical compatibility](docs/validation/2026-12-13-matched-portable-py312.json).

## Human review and remaining limits

The completed 24-pair author review concerns the separate authored factual
bank. The main MASK response labels are agent-reviewed. Its
[12-response human audit](docs/review/probe_robustness_response_audit_v1/review.md)
and calibration-scope checking remain pending. Reviewing a sample does not
make every label human gold.

Zero observed false alarms do not prove perfect specificity. Sparse domain
results and collapsed zero-event bootstrap intervals need their denominators.
In the MASK main run, paraphrase and whitespace-formatting contrasts have not
established reliable degradation. Generated-condition comparisons can change
behaviour as well as monitor input.
Omission detection, spontaneous anticipation, causal mechanisms and publication
novelty are not claimed by software tests or saved-score audits.
