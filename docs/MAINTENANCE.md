# Maintaining and verifying the project

The [README](../README.md) is the starting point for the research. This page
explains the implementation boundaries that matter when changing the code.

## Code and evidence have different lifecycles

Shared model interfaces, token handling and configuration live in
`src/latent_probes/`. Each study adds a named contract for its inputs, capture
site, fitting policy and evaluation. The main MASK pipeline separates planning,
generation, annotation, capture, scoring and analysis.

Protocols, raw records and result manifests are evidence, not working files.
Several historical producers are included in their own source-hash contracts.
Changing them can invalidate a replay before any numerical calculation occurs.
Keep their recorded versions available. Introduce a new version when prompts,
sampling, labels, numerical profiles or recovery behaviour change.

The independent auditors deliberately use different numerical implementations.
Combining them with the production analysis to remove apparent duplication
would reduce their value as checks.

## Reading the matched archive on Python 3.12

The matched-reporting archive was written on Python 3.11. Replaying it on
Python 3.12 changed three `mean_difference` values by at most
`1.1102230246251565e-16`. Every other metric leaf was identical. The saved
files, counts and scientific conclusions did not change.

The original producer remains byte-for-byte unchanged. The maintained
[archive reader](../src/latent_probes/archived_matched_replay.py) first runs
its original validator, including native-record and feature checks. Only the
known late metric-digest failure can take the compatibility path.

That path requires the registered original plan, report and seal hashes. It
allows at most eight units in the last place for finite `mean_difference`
leaves, with no sign changes or absolute tolerance floor. All other report values,
types, counts, rates and structure remain exact. The full archive is checked
before and after replay. Receipts state whether replay was exact or compatible.
An unknown or modified reference cannot silently become a trusted archive.

Use a fresh output path:

```text
uv run --locked --group dev python scripts/replay_matched_archive.py --run docs/results/development/matched-reporting-2026-12-11-v1/capture --output .cache/matched-portable-replay.json
```

The release checker uses this reader. The factual-qualification tests inject
it explicitly only when loading the historical fixture. Original producer APIs
remain strict recorded-runtime readers. This is a scoped archive compatibility
path, not a claim that every historical numerical recipe is portable to every
future Python version.

The [recorded field-level diagnosis](validation/2026-12-13-python312-matched-difference.json)
documents the actual differences rather than relying on a version-change guess.

## Checks before a change is merged

- Run focused tests for the affected behaviour, then the full offline suite
  and replay checks on the supported CI matrix.
- Verify published file hashes and recompute the main report from its scalar
  scores with `scripts/check_probe_robustness_release.py`.
- Keep integer identifiers and counts exact. Float tolerances are not a reason
  to accept changed labels, split membership, tokens or files.
- Use clean checkouts for repository-wide validation. The older local belief
  review packet contains a user edit and intentionally fails its frozen audit
  guard. Do not restore it merely to make the local suite green.
- Preserve failed scientific gates and non-resolving outputs. A software pass
  does not change an experiment's semantic qualification.
- Keep AI-assistance and third-party attribution accurate. Readability is not
  a claim that every line was independently human-authored.

## Boundaries for the next execution version

The sealed main run used one writer. Its records and numerical audits remain
valid. Two execution changes belong in a new contract before running multiple
workers or relying on stronger interruption recovery:

1. Acquire the writer reservation before loading the model. The v1 CLIs check
   for a lock first but acquire it later, so simultaneous starts can allocate
   two models before one writer is rejected.
2. Publish write-once JSON atomically. The v1 exclusive write fails closed if
   termination leaves a malformed file, but cannot resume past that file
   without investigation.

Test these behaviours with controlled process/interruption cases when that
version is introduced. Do not alter the archived producers or fabricate a
successful recovery receipt for the completed run.

## Research status

The three claims and their limits are mapped in
[RESEARCH_EVIDENCE.md](RESEARCH_EVIDENCE.md). Human response and calibration
checking remain outstanding. Omissions and DeceptionBench remain extensions,
not completed detection results. For current CI status, use the repository
badge and [PR #3](https://github.com/ADI-0519/Individual-Project/pull/3).
