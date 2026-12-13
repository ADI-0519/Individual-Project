# Fresh transport campaign: execution and continuation

**Completed 29 November 2026.** All three captures and both analyses finished;
both independent audits passed. The main worker exited zero at 21:22:42 UTC;
reporting and native portable replay exited zero at 21:23:13. Relocated Windows
saved-score replay also passed. These workers no longer need monitoring. See the
[completed evidence package](results/transport-2026-11-29/README.md) and
[Hanqi update](HANQI_RESEARCH_UPDATE_2026-11-29.md). The paths below preserve
execution history and are not restart instructions for a new cohort.

The scientific source and both independent auditors were frozen at commit
`91dff7df37950798e87ecb4ad22cde13469cbd3f`, before any new-cohort forward.
The branch is `research/matched-belief-main-study-v1`; PR 3 remains a draft.
The [execution protocol](TRANSPORT_EXECUTION_PROTOCOL_V1.md) is authoritative.

## Historical worker and frozen inputs

The Windows-owned detached WSL worker started on **29 November 2026 at
18:55:22 UTC**. Its Windows process ID at launch was 46348, parent 22672;
identify it using creation time and command line, not PID alone. It runs
`transport_main_runner_20261129_v1.sh` from native Linux storage. The runner's
SHA256 is `efe8598d1fcbbce3de648d99e18cc13b9d0dbbadaf0f3006064897a271219e38`.
It exports the offline model cache and the existing WSL Python environment.
Closing the invoking terminal does not own this worker. Process termination,
reboot or WSL shutdown still can stop it.

Native paths all start with `/home/adirj/kcl-latent-probes-runs/`:

| Purpose | Directory/file |
| --- | --- |
| Durable worker logs and heartbeat | `transport_v1_20261129_control_v1/` |
| Main execution authorization | `transport_v1_20261129_control_v1/authorization.json` |
| Three frozen prepared plans | `transport_v1_20261129_prepared_v1/` |
| Full main campaign | `transport_v1_20261129_campaign_v1/` |
| Independent latent reconstruction | `transport_v1_20261129_campaign_v1_audit/` |
| Independent prose reconstruction | `transport_v1_20261129_campaign_v1_prose_audit/` |
| Old A/B qualification, completed | `transport_v1_20261129_qualification_v1/` |
| Independent raw qualification audit, passed | `transport_v1_20261129_qualification_audit_v1/` |
| Historical immutable fitted instruments | `format_adaptation_v1_20261127_campaign/` |
| Waiting export worker | `transport_v1_20261129_finalize_control_v1/` |
| Completed report destination | `transport_v1_20261129_campaign_v1_report/` |
| Portable saved-score replay destination | `transport_v1_20261129_campaign_v1_replay/` |

On Windows these are accessible through
`//wsl.localhost/Ubuntu/home/adirj/kcl-latent-probes-runs/`.
The launch receipt is in the ignored repository cache at
`transport-main-cim-launch-20261129-v1.json`.

A second Windows-owned worker (launch PID 32880, 19:13:11 UTC) waits for the
main runner's zero exit status. It then checks its reporting-source hashes,
exports the audited report and figures, exports the portable saved-score bundle
and executes that bundle with isolated Python. Its own logs and terminal status
are separate from model collection. Failure stops and preserves the output;
there is no automatic retry. It makes zero model calls. Its runner SHA256 is
`b9a3457898e51163a5eb24a55ede4e9c92a5e5b98f9abe173fff0a0efaF105f3`
(hexadecimal case is insignificant). Reporting code was committed at
`0a9b27c365415cb6def0e10f35b3b54af8a87f75`; it is outside the scientific
capture closure. Waiting for this worker alone does not establish completion.

## Progress without examining outcomes

Read the control directory's `heartbeat.txt`, `stdout.log`, `stderr.log` and
`finished.json` if present. Read the campaign's `campaign_state.json` and each
stage's `manifest.json`: completed counts and timestamps are execution evidence,
not scientific scores. A heartbeat alone does not prove model progress. Do not
open model predictions, calculate partial endpoints or change the fixed sources.

The fixed sequence is Llama capture (14,976), Qwen capture (14,976), Qwen prose
capture (3,072), both latent analyses, the independent latent reconstruction,
prose analysis, then independent raw prose reconstruction. Two historical
alignment calls are separately excluded; the 512 old qualification calls are
also outside the fresh cohort. There are zero new classifier fits.

`complete_audited` in the campaign state, all eight completed stages, both
passing audit receipts and a zero runner exit status are required for the
final scientific report. Hash bindings must still match. A historical `running`
field is insufficient, and no partial outcome can substitute for completion.

## What the qualification established

All 512 prescribed old A/B generations completed and passed independent
raw-output reconstruction. **Neither candidate met the capability gate.**
The deterministic selection chose R1, which remains `qualified: false`.
R1 uses the frozen reasoning prompt, greedy decoding and a 128-token cap.
No fresh C outcome was used to choose it. The full fresh comparator will run
as specified, but its failure cannot support superiority over a capable neural
text monitor. The audit pass verifies counting and parsing, not capability.

The independent qualification receipt binds result SHA256
`535629b7ef73da36393ac236025bdeb3d8a38e6754add492d46fa574658cf80b`.

## Preserved failures and later reporting

Do not restart an existing campaign directory or repeat a partly attempted
forward. An execution failure preserves started/raw/complete/failed journals
and halts the fixed coordinator. Inspect the precise failed stage and review a
versioned recovery before further calls. Analysis/reporting defects, if any,
must be distinguished from measurement defects; correcting an analysis need
not repeat intact model measurements or permit refitting.

Do not terminate the unrelated native Windows coursework process, edit the
frozen source closure, weaken the integrity checks or silently repair the
older user-edited review packet. Its pre-existing local whitespace edit is
outside this new bank and must remain visible.

After both audits pass, export the actual results, all negative controls,
qualification failures, intervals and trace provenance. Report 48 authored
context clusters, shared across checkpoints; 29,952 rows are not 29,952
independent narratives. Human semantic review remains incomplete. The scope
is an explicitly queried attributed-belief readout and its externally supplied
factor rule, not spontaneous anticipation or natural deception detection.
