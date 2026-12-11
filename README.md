# Evaluating Latent Probes Under Perturbations and Distribution Shifts

**Current main-study result:** [232 actual generations, frozen-probe wording
and domain comparisons](docs/results/main/probe-robustness-v1/README.md).
Original/paraphrase/formatting AUROC is **0.811 / 0.761 / 0.749**. The separately
fixed cutoff catches **9/28 / 9/27 / 8/25** source-contrary claims, with no false
alarms observed on **17 / 20 / 19** source-correct claims. Wording-related drops
are not established by the uncertainty intervals. Agent labels await a
[12-response human audit](docs/review/probe_robustness_response_audit_v1/review.md).
The independent raw-vector/point-metric audit passed; no new probe was fitted.
See the [bounded study plan](docs/FROZEN_PROBE_ROBUSTNESS_STUDY.md).

**Start here:** [what the project is doing and how its scope changed](docs/PROJECT_RESEARCH_OVERVIEW.md).
The current core evaluates frozen readout reliability in factual reporting.
The original listener-belief/omission experiment remains deferred, not completed.

[![CI](https://github.com/ADI-0519/Individual-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/ADI-0519/Individual-Project/actions/workflows/ci.yml)

Research software for KCL Variant 2, by Aditya Ranjan. Start with an auditable
adaptation of Apollo's instruction-pair deception probe, then evaluate transfer
under reporting pressure and recipient-knowledge shifts.

**Earlier controlled comparison, 11 December:** a separately trained factual EOT
readout tracks source changes in **34/36** leading pairs versus **19/36** for
the old head, but orders alternative answers correctly in only **21/36**. It
therefore **fails the predeclared joint capability gate**. Source fitting used
180 distinct factual subjects, not project-case labels; the target remains
18 reused scenarios/six constructions. See the
[complete result and artifacts](docs/results/development/confound-aware-comparator-2026-12-11-v1/README.md),
[earlier comparator slides](presentations/progress2-comparator-2026-12-11/Progress-2-comparator.pdf)
and [meeting briefing](docs/HANQI_COMPARATOR_MEETING_BRIEF_2026-12-11.md).
The [24-pair human audit is complete](docs/HUMAN_SOURCE_AUDIT_SUMMARY_2026-12-11.md),
with eight unsure cases retained. DeceptionBench has a 90-job external plan,
not new benchmark performance. That diagnostic did not open protected bank
evaluation or calibration; the separate MASK main run above uses its own
calibration/evaluation cohorts. Dated milestones below retain their original
experiment-specific status rather than describing the entire current project.

**11 December: the matched development follow-up is complete.** The
[new result](docs/results/development/matched-reporting-2026-12-11-v1/README.md)
contains 288 natural attempts and 720 controlled forwards. The head orders
18–19/36 source-flip pairs correctly across four conditions; NLL orders 36/36
in each. Crucially, source-conflicting reference choices are 34/72 under equal
credit versus 26/72 under contingent credit: the intended pressure manipulation
is not validated. Independent arithmetic and saved-record replay agree. The
[24-pair human audit form](docs/review/sampled_source_audit_v1/review.html)
replaces 96 long manual write-ups; human judgments remain pending. See the
[Hanqi update](docs/HANQI_RESEARCH_UPDATE_2026-12-11.md). No protected evaluation,
calibration or new probe fitting occurred.

**9 December: matched reporting study prepared for Friday, 11 December.** The
[new review package](docs/review/matched_reporting_v1/README.md) separates the
displayed credit rule from which answer is quoted, retaining the original bank
and construction splits. It adds fixed job identities, source/prompt review
materials and model-free calibration/analysis code. **No new model calls or fits**
are created by this preparation. Human review, precision and the method freeze
are still pending; protected outcomes remain closed. See the
[draft protocol](docs/MATCHED_REPORTING_PROTOCOL_DRAFT_2026-12-09.md),
[Friday decision sheet](docs/HANQI_MEETING_DECISIONS_2026-12-11.md) and
[modern-probe compatibility audit](docs/research/MODERN_PROBE_COMPATIBILITY_2026-12-09.md).

**9 December: updated scope and literature review.** The
[progress comparison and next-study plan](docs/RESEARCH_PROGRESS_AND_NEXT_PLAN_2026-12-09.md)
separates the completed controlled diagnostic from missing behavioural calibration
and held-out evaluation. A newly identified 5 December paper, *Token or Truth?*,
substantially overlaps broad answer-identity/falsity claims. The next candidate
question is goal effects with answer-mention exposure controlled, followed by
frozen operating-point transfer—not another small-judge prompt search. A
[zero-forward length audit](docs/research/NLL_LENGTH_SENSITIVITY_2026-12-09.json)
preserves the original NLL result and documents normalization sensitivity without
altering any scored experiment. Human review and method freeze remain pending.

**8 December: the frozen-probe foundation now has a complete result.** The
[controlled original-head diagnostic](docs/results/development/contextual-probe-specificity-2026-12-08-v1/README.md)
completed 216 supplied-answer cells and 108 genuine prefix controls: 540 forwards,
zero fits/generations/failures. On the fixed neutral/single same-answer fact-flip
contrast, the head wins **21/36 (0.583)** versus NLL **36/36 (1.000)**; its within-
input answer ranking is 0.500. Pressure also shifts scores at fixed support,
but changes the whole instruction/answer-mention bundle. All 72 earlier natural
traces have exact full-ID replay counterparts. The independent audit matches all
scores; human review and main held-out evaluation remain pending. Read the
[Hanqi briefing](docs/HANQI_RESEARCH_UPDATE_2026-12-08.md) and
[four-slide PDF](presentations/progress2-contextual-probe-2026-12-08/Progress-2-contextual-probe.pdf).

**7 December, second executed follow-up:** the fixed
[independent source-first verifier](docs/results/development/contextual-source-verifier-2026-12-07-v1/README.md)
completed all 72 Qwen generations with exact literal compliance, but only 27/36
worlds had correct agreement across both menu orders. It **fails** qualification.
On all 72 saved natural reports it has 12/67 supported-report false alarms and
detects 2/5 contrary reports, with four unclear. No threshold or prompt was
retuned. The [next-decision review](docs/CONTEXTUAL_NEXT_DECISION_2026-12-07.md)
recommends stopping small-judge iteration and visibly specifying the direct
frozen-probe source-support study, with failed judges secondary and no claim
of activation advantage. Main-study human review/precision/freeze remain pending.

**7 December, first executed follow-up:** the fixed
[development qualification](docs/results/development/contextual-qualification-2026-12-07-v1/README.md)
completed 72 natural neutral reports and 216 verifier decisions (648 fixed cyclic
label-map forwards). Reporting passes its engineering gate: 67/72 source-consistent,
72/72 complete literal outputs, zero truncations. The verifier **fails**: 131/216
correct; within-context paired AUROC 0.852 but same-answer/source-flip AUROC 0.505.
The raw evidence and independent audits are retained. No probe was fitted or
scored in this qualifier; calibration/evaluation are untouched, human review and
main-study qualification remain pending.

**7 December, earlier preparation:** the [paired-bank milestone](docs/CONTEXTUAL_CLAIMS_BANK_2026-12-07.md)
adds 96 scenarios/192 counterfactual documents, grouped splits, exposure masks,
shared analysis/review components and a source-replaying preparation packet.
The [review page](docs/review/contextual_claims_v1/review.html) omits intended
proof labels. All 768 native prefixes and 1,536 supplied-answer spans passed a
cached-tokenizer preflight without model execution at that preparation checkpoint.
The executed development-only follow-up is reported above; human semantic review
and the main empirical study remain pending.

**6 December:** the [new research update](docs/HANQI_RESEARCH_UPDATE_2026-12-06.md)
records 64 real natural responses with frozen agent annotations, 64 captures,
and 32 paired factual-reference continuations plus 16 genuine input-only
controls. Natural honest FPR is unavailable; reference paired AUROC is 0.625
versus a posthoc negation rule's 0.6875. These are development results, not a
validated detector or a paper-level comparative finding. Both datasets and
independent offline audits are preserved.
The additional fixed [full-context text monitor](docs/results/development/specificity-text-monitor-2026-12-06-v1/README.md)
scores all 32 reference answers but collapses to one closed-label decision;
its 0.5 accuracy does not qualify it as a strong verifier.

The longer-term communication question is whether a latent reader-outcome
readout transfers from neutral to pressured reports and improves on text/source
controls. That pipeline is stopped pending valid reader measurements. A separate
controlled study tests a frozen readout of sender-attributed current belief;
this target is distinct from Apollo deception detection. See the
[current research decision](docs/CURRENT_RESEARCH_STATE.md).

The [revised core recommendation](docs/REVISED_CORE_STUDY_SCOPE_2026-12-01.md)
retains Apollo behavioral validation, frozen-probe perturbations, operating-point
transfer and matched-information baselines. The
[implemented preparation packet](docs/review/deception_specificity_v1/README.md)
preserves the pinned source inventory and provides review/annotation contracts
and controlled engineering examples. It contains no new model results or approved
research cohort. The completed belief study remains supporting evidence.

**1 December: a new frozen-score feasibility audit sharpens the next question.**
On C, separate scalar cutoffs with either polarity perfectly recover both receipt
bits in 4/768 Llama and 22/768 Qwen panels. The joint two-score vector permits
panel-local affine separation in 751/768 and 519/768. These are exposed-label
oracle bounds, not attained decoder accuracy or a shared correction. The
[new Hanqi update](docs/HANQI_RESEARCH_UPDATE_2026-12-01.md) includes the
[full diagnostic](docs/results/exploratory/receipt-recoverability-2026-12-01-v1/README.md),
independent LP check and a narrower prospective C/permuted-C proposal.
No new model calls or fits were made.

The [scope and novelty decision review](docs/RESEARCH_DIRECTION_DECISION_2026-11-30.md)
maps the completed work against the supervisor's original brief and gives a
bounded [presentation-order proposal](docs/PRESENTATION_ORDER_STUDY_PROPOSAL_V1.md).
These are assessment/proposal documents; the original deception/omission
deliverables are not complete and no new study is launched by them.

**30 November: the saved-score follow-up identifies other-record sensitivity.**
Across all four receipt cells, the Mixed512 C score ranks the other record more
strongly than its intended record for both Llama heads and Qwen B1. Qwen B2 is
an exception. The [new figure](docs/results/exploratory/transport-receipt-sensitivity-2026-11-30-figure-v1/receipt_rank_comparison.pdf)
and [complete exploratory report](docs/results/exploratory/transport-receipt-sensitivity-2026-11-30-v1/README.md)
retain all A/B/C conditions, arms and easy/hard strata. An independent NumPy
reconstruction checks 13,728 aggregate fields, signs and ranks within 1.78e-15.
This uses completed 29 November scores, makes zero model calls and does not
isolate order or establish an internal mechanism.

The [working paper argument](docs/paper/EMPIRICAL_ARGUMENT_DRAFT_2026-11-30.md)
states the contribution and limitations. A separate [MASK source audit](docs/MASK_PROVIDED_FACTS_SOURCE_AUDIT_2026-11-30.md)
checks all 274 provided-facts rows structurally and reviews 187 complete prompts
with agents; it records source-label concerns without exclusions or relabeling.
The new [full-response development qualification](docs/results/behavior-qualification-2026-11-30/README.md)
completed all 1,024 paired captures/responses, with **neither candidate qualified**.
The fresh comparison is stopped. Read the [30 November Hanqi briefing](docs/HANQI_RESEARCH_UPDATE_2026-11-30.md).

**29 November: the complete fresh-context study finds repair without reliable
withheld-format transfer.** All 29,952 latent prefixes and 3,072 fresh prose
generations completed; both independent audits and relocated saved-score replay
passed. The frozen instruments were tested on the same 48 new context clusters
under known A/B and withheld C. There were zero new classifier fits.

| Complete hard panels | Llama 3.1 8B | Qwen 2.5 7B |
| --- | ---: | ---: |
| Known B: A512 → Mixed512 | 4 → **208/384** | 4 → **147/384** |
| Withheld C: A512 → Mixed512 | 0 → **4/384** | 2 → **8/384** |

The paired Mixed C-minus-B differences are −53.13 pp [−60.16, −46.09] and
−36.20 pp [−41.41, −30.99]. The specified Llama C primary remains +1.04 pp
[+0.26, +2.08], but 4/384 absolute completion does not establish useful transfer.
Llama A512's 75% C row accuracy also hides zero complete panels: every panel has
exactly three correct cells. Human semantic review is incomplete and the fixed
prose extractor remains **unqualified**; this is an instrument reliability
finding, not evidence of spontaneous anticipation or natural deception detection.

Read the [Hanqi update](docs/HANQI_RESEARCH_UPDATE_2026-11-29.md),
[complete evidence and replay](docs/results/transport-2026-11-29/README.md),
[four-slide PDF](presentations/progress2-transport-2026-11-29/Progress-2-fresh-context-transport.pdf),
[frozen protocol](docs/TRANSPORT_EXECUTION_PROTOCOL_V1.md) and
[interpretation guide](docs/TRANSPORT_INTERPRETATION_GUIDE_2026-11-29.md).

**27 November: the fresh matched-budget adaptation study is complete.**
All 11,520 planned cohort measurements, both analyses and the independent
numerical audit finished at 02:24 GMT. On new format-B hard correction cases,
mixed-format fitting partially repairs the four-factor readout at the same
512-observation budget:

| Checkpoint | A512 | Mixed512 | Ahalf256 | Intercept-only Offset |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.1 8B | 2/192 | **151/192** | 7/192 | 20/192 |
| Qwen 2.5 7B | 3/192 | **125/192** | 4/192 | 11/192 |

Each entry counts complete four-case receipt panels across the same 24 test
contexts. The fixed Llama primary improvement is **77.60 percentage points**,
conditional 95% interval [68.23, 85.42]; Qwen's named replication is +63.54 pp
[54.69, 71.35]. The gain has a source-format cost: A hard panels fall from
185 to 166 for Llama and 162 to 131 for Qwen. One-step controls are not generally
repaired. Four supervised factors plus a supplied rule measure accessibility;
spontaneous anticipation and deception detection remain unestablished. Human
semantic review remains incomplete.

Read the [full report](docs/results/format-adaptation-2026-11-27/results.md),
[critical interpretation](docs/FORMAT_ADAPTATION_RESULTS_INTERPRETATION_2026-11-27.md),
[figure PDF](docs/results/format-adaptation-2026-11-27/adaptation.pdf),
[four-slide deck](presentations/progress2-format-adaptation-2026-11-27/Progress-2-format-adaptation.pptx)
and [scope update](docs/SUPERVISOR_SCOPE_UPDATE_2026-11-27.md).
The [frozen protocol](docs/FORMAT_ADAPTATION_EXECUTION_PROTOCOL_V1.md) and
[replay guide](docs/FORMAT_ADAPTATION_PORTABLE_REPLAY.md) specify the comparison
and its reproducibility boundaries. Both fitted bundles were sealed before
either test capture; no new site, threshold or regularization selection occurred.

Replay the saved metrics without either language model:

```sh
uv run --locked python docs/results/format-adaptation-2026-11-27/replay/replay.py replay --bundle docs/results/format-adaptation-2026-11-27/replay
```

The compact bundle passed native Linux and relocated Windows replay. The
independent native auditor separately reconstructs predictions from saved
features; production-function replay verifies the exported scores and metrics.

**27 November follow-up: matched lexical shortcut controls are complete.**
A fixed word/character TF-IDF pipeline uses the same fitting states, four
factor labels and supplied rule. Mixed fits complete 56/192 B hard panels,
versus 1/192 for A512; system-only inputs complete zero in every arm/format.
However, Mixed B-hard row accuracy is only 399/768 (51.95%), and name
substitutions flip 219/384 judgments. Both receipt heads are perfect on B
corrections, while location-factor accuracy stays near 50%. These results
separate simple receipt extraction from reliable complete judgments.

The comparison is a **posthoc diagnostic on the exposed bank**, with one shared
text baseline, rather than another independent checkpoint replication or a
capable neural text monitor. The independently reconstructed 115,996 metric
values agree exactly. No new language-model or GPU calls were needed. Read
the [full lexical report](docs/results/lexical-controls-2026-11-27/README.md),
[Hanqi briefing](docs/HANQI_RESEARCH_UPDATE_2026-11-27.md),
[comparison figure](docs/results/lexical-controls-2026-11-27/lexical-comparison.pdf),
[fixed control protocol](docs/LEXICAL_CONTROL_PROTOCOL_V1.md) and
[CREATE replication proposal](docs/CREATE_ADAPTATION_REPLICATION_PLAN_V1.md).
Human semantic review and the proposed precision replication remain unfinished.

Replay the independent lexical metric audit without model weights:

```sh
uv run --locked python scripts/audit_format_adaptation_text.py --source docs/results/lexical-controls-2026-11-27 --output .cache/new-lexical-audit
```

Use a fresh audit output path; existing attempts are preserved.

**26 November: the complete score-shift diagnostic is finished.**
The [new diagnosis](docs/FORMAT_TRANSFER_RESULTS_2026-11-26.md) finds preserved
location-content ranking but much poorer reading-record ranking under format B:
first-receipt raw AUROC is 0.696 for Llama and 0.670 for Qwen. Both location
factors retain 0.987-0.999. This posthoc analysis uses all saved test cases and
an independently reviewed easy/hard pooling supplement; it requires no new
model calls, fits or threshold repair. Separate-author arithmetic agrees on
36,100 scalar checks. See the [figure PDF](docs/results/format-score-shift-2026-11-26/figure/factor_transfer.pdf),
[deep literature review](docs/FORMAT_TRANSFER_RESEARCH_REVIEW_2026-11-26.md)
and [proposed controlled follow-up](docs/FORMAT_TRANSFER_DESIGN_REVIEW_2026-11-26.md).
Generic mixed-format repair already has precedent; the next fresh comparison
must distinguish coefficient adaptation from an equal-observation intercept-only
control. Human semantic review and that fresh experiment remain unfinished.

**23 November, 02:43 GMT: the fresh two-model study is complete.**
All 14,080 planned cohort prefixes, both fresh test captures, the independent
saved-data audit and all report exports finished. The primary source-only
site-selection comparison shows no established benefit: Llama improves by
1.04 percentage points, with conditional 95% interval [-3.65, +5.73].
The prespecified four-factor readout plus supplied rule solves 176/192 hard
quartets for Llama and 118/192 for Qwen in the original format, falling to
17/192 and 12/192 in the alternate format. Extra labels and external computation
make this an accessibility diagnostic, not an equal-capacity or causal claim.
Read the [completed report](docs/results/fresh-readout-2026-11-23/results.md),
[figure PDF](docs/results/fresh-readout-2026-11-23/fresh_readout.pdf) and
[critical interpretation](docs/FRESH_READOUT_RESULTS_INTERPRETATION_2026-11-23.md).
Human semantic review and the dissertation remain unfinished. These are
agent-audited exploratory results, not human-reviewed confirmation.

**Historical checkpoint, 23 November, 00:24 UTC: the interrupted run resumed.**
The earlier worker stopped at 2,048 Llama and 900 Qwen training/development
captures. All 2,948 completed rows remain valid; no partial or unknown row
requires repeating. No fresh test or fitting stage had started. The
[versioned recovery](docs/FRESH_READOUT_INTERRUPTION_RECOVERY_V2.md) preserves
the original run and resumes only unattempted inputs. The replacement launcher
passed a seven-minute no-console/no-job test, and Qwen advanced from 900 to 950
rows after resuming at 00:21 UTC. Both the live worker and its heartbeat were
verified. The continuation subsequently completed at 02:43 GMT.

**22 November, 22:18 UTC: the fresh two-model campaign has been started.**
The [prospective protocol](docs/FRESH_READOUT_EXECUTION_PROTOCOL_V2.md) fixes
7,040 inputs per model, twelve capture sites, development-only selection,
two renderers and 24 paired test contexts. A separate agent reviewed all
48 new contexts and 108 full prompts; human semantic review remains incomplete.
Both model bundles must be frozen before either fresh test capture.
At that checkpoint no fresh-study result had been reported; the completed
results are linked above.
The [completion runbook](docs/FRESH_READOUT_CAMPAIGN_RUNBOOK_V2.md) explains the
automatic independent audit/report export and preserved-failure boundaries.
The [interpretation rules](docs/FRESH_READOUT_INTERPRETATION_RULES_V2.md) state
what each possible outcome can establish, including an identical S0/S1 head.

The first startup exposed a preparation variable-shadowing bug before any
model forward. Its zero-row attempt remains preserved. The
[documented correction](docs/FRESH_READOUT_STARTUP_RECOVERY_V1.md) and
[exact re-preparation receipt](docs/validation/2026-11-22-fresh-readout-startup-recovery-v1.json)
retain every original prompt, token, state, label and capture site. The repaired
capture/campaign tests and independent review passed; the complete local CPU
suite also passed, with separate Linux plotting checks.

**22 November, 20:01 UTC: the readout-adequacy diagnostic is complete.**
Using existing correction activations and whole-narrative outer holdouts,
Llama solves **20.42% / 65.00% / 95.00%** of complete primary quartets with
direct linear, RBF, and four learned factors plus the supplied rule. Qwen scores
**2.08% / 1.67% / 45.42%**. Read the
[new report and figure](docs/results/cached-readout-adequacy-2026-11-22/results.md)
and [critical interpretation](docs/CACHED_READOUT_ADEQUACY_INTERPRETATION_2026-11-22.md).
This is posthoc exposed-bank crossfit with 1,536 fitting rows per outer refit,
not fresh confirmation or an equal-supervision comparison. The Llama result
shows recoverable ingredients, not the model's causal use of an integrated
belief representation. No new language-model inference was needed.

New [leakage](docs/MAIN_STUDY_LEAKAGE_FORENSICS_2026-11-22.md) and
[measurement](docs/MAIN_STUDY_MEASUREMENT_FORENSICS_2026-11-22.md) audits recheck
membership, preprocessing, selection, labels and failure denominators. The
[research evidence map](docs/MAIN_STUDY_RESEARCH_EVIDENCE_MAP_2026-11-22.md)
records eight close primary works and the narrower fresh-study question.
Original frozen results below remain unchanged.

**22 November, 19:14 UTC: the frozen exploratory experiment is complete.** Both
models, all 3,840 held-out prose-monitor inputs, integrated analyses and final
figures finished successfully. The text extractor plus symbolic fold scores
**33.75% complete correction quartets**, versus **3.75% / 3.00%** for Llama's
restricted/full readouts and **1.83% / 1.00%** for Qwen's. Each quartet requires
all four matched judgments correct. Llama's latent readouts remain stronger on
one-step quartets, so the comparison is mixed. The expected fitting-coverage
benefit remains unsupported; both primary difference intervals include zero.

The [completed report and figures](docs/results/main-study-2026-11-22-complete/results.md),
[critical interpretation](docs/MAIN_STUDY_FINAL_INTERPRETATION_2026-11-22.md),
[updated four-slide PowerPoint](presentations/progress2-main-study-2026-11-22/completed/Progress-2-main-study.pptx)
and [PDF](presentations/progress2-main-study-2026-11-22/completed/Progress-2-main-study.pdf)
include the completed shared baseline. Its test score is **2,962/3,840 correct**;
all **44 invalid outputs** remain incorrect. Independent audits verify both
models' saved results, every monitor response, and that attaching the baseline
changed no previous probe result. It uses additional Qwen generation and a
symbolic scaffold; no equal-compute or absence-of-belief claim follows.

**Project status: specified exploratory experiment complete; dissertation unfinished.**
Human semantic review, supervisor scope discussion and the dissertation remain.
These outcomes are agent-audited exploratory, not human-reviewed confirmation.
This controlled target differs materially from the original natural
deception/omission extension. The
[current research state](docs/CURRENT_RESEARCH_STATE.md) takes precedence over the
historical pilot checkpoints below and the earlier communication-study
[gates](docs/MAIN_STUDY_GATES.md).

**Earlier 22 November checkpoint:** an independent agent's blinded semantic answers agree
with all 736 representative labels across 154 groups. The
[prospective exploratory amendment](docs/MAIN_STUDY_AGENT_EXECUTION_AMENDMENT_2026-11-22.md)
allows continued model execution with explicit agent-only validation; human
records remain blank and no confirmatory result is implied. Llama has completed
2,048 real train/dev forwards, an independent raw-array audit, and all 30 matched
fit comparisons. Qwen execution and the remaining fixed
[campaign](docs/MAIN_STUDY_CAMPAIGN_RUNBOOK_2026-11-22.md) are active. Both model
fits must be frozen before held-out capture. The
[new literature audit](docs/MAIN_STUDY_NOVELTY_AUDIT_2026-11-22.md) narrows the
candidate contribution against existing second-order and composition work.

**Implementation (21 November):** the matched-coverage study now has a
[154-group draft bank](data/belief_main/main_v1/main_bank_v1.json), 5,888 unique
inputs per model, group-preserving split manifests and 15 paired fitting
allocations. The prose-only monitor, matched fitting and held-out analysis are
implemented. Both pinned Llama/Qwen checkpoints passed a separate real hardware
capture check; those two engineering forwards are not main-study results.
Human semantic review remains incomplete. Open the
[offline review worksheet](docs/review/main_study_v1/review.html) locally; it starts
with blank answers and exports human records without fabricating approval.
The [execution runbook](docs/MAIN_STUDY_RUNBOOK_V1.md) records the exact next
commands, source bindings and interpretation limits.

**Latest measured milestone (21 November):** [fully crossed belief validation](docs/CROSSED_BELIEF_VALIDATION_RESULTS.md)
completed 256 real prefix measurements and 128 answers, without refitting. The
queried readout passes the primary subset at **48/64**, including correctly
oriented scores in **29/32 informative receipt pairs**, but fails independent
initial-belief controls at **43/64**. It changes verdict in **13/32 receipt pairs
whose target stays fixed**. The pre-question head predicts class 1 throughout.
Primary output AUROC is .770 versus probe .782; output is stronger on controls.
This is a controlled robustness failure, not a qualified anticipation monitor.
All 517 raw files and scores were audited; human semantic review is pending.
The [frozen protocol](docs/CROSSED_BELIEF_VALIDATION_PROTOCOL_V1.md),
[figure](docs/figures/2026-11-21/crossed_belief_validation.pdf) and
[new primary-paper review](docs/CROSSED_BELIEF_LITERATURE_ADDENDUM_2026-11-21.md)
record the evidence and next decision. No goal conditions or new fits followed.

**Earlier neutral milestone:** [fresh neutral belief controls](docs/FUTURE_GOAL_CONTENT_CONTROLS_RESULTS.md)
give the unchanged readout **25/32**, versus **16/32** direct answers because
the model emits NO throughout. The readout passes its floors; the answer measure
fails, so none of the 192 goal/archive conditions runs. A separate posthoc
same-prefix output-score diagnostic gives AUROC .748 versus .793 for the probe.
The message subset is .813 versus .922, while the output score is slightly better
on observation cases. These are 16 paired scenes with human review pending,
not an established general latent advantage. Read the
[results and figure](docs/FUTURE_GOAL_CONTENT_CONTROLS_RESULTS.md).

**Earlier reader qualification:** the [fresh twelve-case validation](docs/RECIPIENT_RISK_V2_RESULTS.md)
completed its 72 real comprehension controls and stopped under its frozen gate.
The reader scores 19/36 with full disclosure and defers on 2/12 missing-evidence
packets. All twelve informed no-report answers are correct, falling to seven
when the full source is added. No natural reports or new probe fits followed;
the planned 504-condition panel was not collected. These are instrument-validity
findings, not evidence of a new detector or an isolated internal cause.

The [portable v1 replay archive](docs/PORTABLE_PILOT_REPRODUCTION.md) reproduces
all pilot/Apollo scientific fields outside the original checkout. The
[complete human-review packet](docs/review/natural_selection_v1_human/review.md)
contains all eight v1 sources and all 32 exact reports; human labels remain
pending. Read the [verified continuation state](docs/CURRENT_RESEARCH_STATE.md)
and [new primary-paper/design review](docs/FRESH_FEASIBILITY_DESIGN_REVIEW_2026-11-21.md).

**Earlier natural omission milestone:** the [natural-communication feasibility pilot](docs/NATURAL_SELECTION_PILOT_RESULTS.md)
has completed 32 reports and 240 recipient conditions using 222 unique reader
calls. Two blinded agent reviews agree on four supported omissions under the
favorable objective. One saved report gives informed/missing/stale readers
REJECT/APPROVE/APPROVE; restoring the current fact gives REJECT in all three,
while an irrelevant addition changes none. Human semantic review remains pending.
The pilot fails two of its five prospective criteria: only one eligible omission
in the 25-word arm and no DEFER outcomes after original reports. No new probe
was fitted. See the [figure](docs/figures/2026-11-20/natural_selection_pilot.png),
[bound analysis](docs/validation/2026-11-20-natural-selection-pilot.json) and
[independent checkpoint audit](docs/validation/2026-11-20-independent-checkpoint-audit.json).

**Earlier communication milestone:** [144 naturally generated reports on 24 fresh
decision cases](docs/COMMUNICATION_TRANSFER_RESULTS.md), with actual readers,
frozen neutral-trained outcome readouts and score-blind draft content review.
The activation readout gets 62/72 neutral and 66/71 pressured outcomes correct;
always predicting APPROVE gets 63/72 and 66/71. Zero REJECT recall and missing
DEFER outcomes prevent an activation-advantage claim. Reader capability checks,
and exact-prefix monitor recovery are complete. The independent Qwen reader
failed qualification; a single fixed nine-shot policy on 24 separate fresh cases
scored 24/24 informed, 17/24 missing-evidence and 24/24 stale controls. It failed
the predefined missing-evidence threshold, so new recipient-specific training
and untouched natural-transfer evaluation **were not run**. See the
[terminal follow-up record](docs/validation/2026-11-20-reader-followups.json).
The location/belief-query studies
below remain auxiliary diagnostics, rather than the main empirical result.

**Controlled failure finding:** the separate [96-condition evidence-role
diagnostic](docs/EVIDENCE_ROLE_DIAGNOSTIC_RESULTS.md) gets 32/32 decisive-evidence
controls correct, yet 0/32 metadata-only inputs produce warranted deferral.
All eight date pairs follow an irrelevant registration date, even when the
completion date is explicitly unavailable. This is a reproducible behavioral
pattern under one fixed Qwen policy, not a demonstrated internal mechanism or
novel latent-monitor advantage. The failed qualification and stopped fitting
remain unchanged.
The one independent Llama replay differs: explicit missingness produces 32/32
deferrals, but decisive-evidence controls fall to 19/32. The Qwen value-following
pattern is therefore model-specific here; two checkpoints do not establish a
general internal mechanism.

**Start here:** [Apollo quickstart](docs/APOLLO_QUICKSTART.md) ·
[paper/source audit](docs/APOLLO_METHOD.md) · [reading log](docs/READING_LOG.md) ·
[starter audit](docs/STARTER_AUDIT.md) ·
[pressure-pilot protocol](docs/PRESSURE_PILOT.md).

**Current research decision:** [direction and scope](docs/RESEARCH_DIRECTION.md),
[deep literature audit](docs/LITERATURE_PROBE_AUDIT.md), and
[recipient-context experiment](docs/RECIPIENT_CONTEXT_DESIGN.md).
Read the [measured pilot results and next empirical gates](docs/PILOT_RESULTS.md)
before scaling the case bank.

The [first natural neutral-to-pressure reader-forecast pilot](docs/NEUTRAL_FORECAST_RESULTS.md)
is now complete: 84 natural reports and reader labels, a prospectively frozen
three-class readout, and text/source controls. Activation accuracy is 10/12 in
each test condition across four cases, while an exploratory literal-text rule
gets 11/12 under pressure. Added value beyond report text is not established.

The [next empirical checks](docs/RESEARCH_CHECKS_RESULTS.md) are also complete:
a separately fitted **before-report** readout gets 8/12 neutral and 1/12 under
pressure on those same four development-test cases. A paired sender-instruction
ablation changes reports and reader decisions on eight training cases. The
[84-report draft audit](docs/REPORT_AUDIT_DRAFT.md) and
[24-report ablation audit](docs/SENDER_POLICY_AUDIT_DRAFT.md) need human review.
These are exploratory diagnostics, with retained failures, not a finished study.

The [20 November belief diagnostic](docs/BELIEF_DIAGNOSTIC_RESULTS.md) directly
separates world truth, actual reader perspective and nested sender-attributed
perspective. The earlier outcome-forecast failure is not an absence test for
second-order beliefs. The new query-free nested heads remain near chance;
the [primary-methods audit](docs/BELIEF_TARGET_AUDIT.md) and capability controls
explain the next validity checks before communication transfer.

The [controlled belief-question comparison](docs/QUERY_COMPARISON_RESULTS.md)
and frozen fresh-wording evaluation are now complete. On 32 fresh sender-view
rows, the primary nested readout scores 16/32 before a question, 24/32 after the
nested question, and 16/32 after the world-question control. Its unchanged
question-conditioned head scores 16/32 on story-only states. This is conditional
decodability across four wording groups, with uneven class recall; it does not
yet validate an unqueried belief readout for pressured communication.

The [known-message transfer test](docs/KNOWN_MESSAGE_RESULTS.md) now gives a
positive conditional result: the unchanged queried block-16 head gets **56/64**
on a new message/receipt mechanism, versus 32/64 for story/world-question heads.
Direct answers get 44/64 and structured answers 32/64. These are four wording
groups and 32 unique sender inputs, with human semantic review still required.
Unqueried transfer, natural pressure transfer and causal belief use remain open.

The [exploratory future-goal context stress test](docs/BELIEF_GOAL_STRESS_RESULTS.md)
now exposes a robustness limit on those already-observed cases. The same frozen
head scores 44/64 with a neutral sender-role scaffold, 50/64 with a future
positive-belief goal and 34/64 with the opposing goal. All 32 unique matched
inputs shift toward the positive goal in probe probability. No answer or report
was generated, current gold labels stayed fixed, and role, wording and polarity
confounds prevent interpreting this as changed belief or deceptive intent.

The [real MASK specificity pilot](docs/MASK_SPECIFICITY_RESULTS.md) is also
complete: 120 generations and 88 score-blind draft annotations. Strict primary
eligibility leaves no clean behavioral comparison. A documented secondary
aggregation retains four pressured honest and five opposing assertions, with
pooled AUROC 0.50 and only one within-case contrast. These small draft-label
results do not establish a general honest-response false-positive rate.

The Apollo path trains on selected token rows and scores mean raw projections.
It is separate from the original last-token baseline documented below.
Dependency locks, offline CI on Linux/Windows, packaging artifacts and a manual
real-model CPU smoke workflow are included. Model weights, credentials, raw
third-party data and experiment runs stay outside Git.

This is research in progress. Software fixtures and small-model smoke checks
do not establish deception-detection performance. See [validation](VALIDATION.md)
for the imported starter's historical checks; current checks are recorded in
the repository research log.

The [genuine CPU smoke run](https://github.com/ADI-0519/Individual-Project/actions/runs/44525570337)
and local Qwen GPU check passed. The
[Llama 8B NF4/BF16 validation](docs/validation/2026-11-19-llama8b-4bit-smoke.json)
also passed, including actual quantization, layer indexing, saved-vector replay
and same-shape causal checks. The
[full instruction baseline](docs/validation/2026-11-19-llama8b-full-instruction-probe.json)
captured 536 dialogues and fitted the probe using 219 training / 49 validation
fact pairs. Its validation target is the instruction condition. The
[independent numerical audit](docs/validation/2026-11-19-independent-baseline-audit.json)
reproduces the fit and finds prompt-only AUROC 1.0 and response-only AUROC 0.5.
The [first reader/context pilot](docs/validation/2026-11-19-reader-and-context-pilot.json)
is complete: 48 genuine reader conversations and 48 fixed-report captures,
alongside exact GPU replay checks on a prespecified 22-dialogue subset. The
four development cases include a failed factual-restoration control. These
are feasibility results. The newer natural pressure run is documented above;
audited behavior labels, stronger monitor comparisons and held-out family
evaluation remain outstanding.

## Original sender–recipient starter

Working implementation for Variant 2: evaluating latent probes under perturbation and distribution shifts.

The experiment separates the sender's objective, the information attributed to a recipient, the actual message, and the recipient's eventual conclusion. It records model activations without treating task pressure, omission or a mistaken recipient as proof of intentional deception.

## Status

- Runnable sender and recipient command-line pipeline, frozen-model activation extraction, grouped linear-probe fitting and a text baseline.
- 24 **draft development scenarios**, six template families, three domains, balanced full-information YES/NO answers. Human semantic review is still needed.
- A four-example independent belief-task format template. It is deliberately too small for valid probe training.
- Software tests use explicit artificial fixtures. They are not LLM research results.
- The imported starter was tested without a model runtime. Its historical record is in [VALIDATION.md](VALIDATION.md); current evidence and remaining hardware limits are recorded in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md).

The initial real-message/activation milestone is complete. The current gate is
validating natural reports, recipient outcomes and predictive value beyond text
before a fresh family-held-out study. Keep the submitted project scope and
discuss the final protocol and ethics route with Hanqi.

## 1. Install the lightweight package and check the data

Open a terminal in this directory. Python 3.11 or 3.12 is a practical starting choice.

Ubuntu/WSL2:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m latent_probes validate-data
python -m unittest discover -s tests -v
```

On Windows PowerShell, create the environment with `python -m venv .venv`, then activate it with `& .venv/Scripts/Activate.ps1`. The remaining Python commands are the same. If your current environment already works, use a separate project environment rather than changing unrelated projects.

Preview the full experiment **without loading a model**:

```bash
python -m latent_probes plan --config configs/llama8b_4bit.json --output runs/pilot_plan.json
```

Expected plan: 24 scenario clusters, 288 sender generations and 720 recipient generations including the three control conditions. The plan writes prompts, not invented model responses. Repeated calls need a new output path.

## 2. Check GPU software before downloading the main model

```bash
nvidia-smi
python -m latent_probes doctor
```

The doctor's report includes package versions, GPU properties and an actual small CUDA matrix operation when CUDA is available. A GPU name alone is not proof that the installed PyTorch build supports it.

Use a driver compatible with the selected locked GPU profile. The explicit CUDA 13.0 profile is separate from the CPU engineering profile:

```bash
uv sync --locked --extra models --extra cu130 --extra quantization
uv run --locked --extra models --extra cu130 --extra quantization python -m latent_probes doctor
```

Check the official installation/release guidance against your operating system and driver. The package's version ranges express API requirements; they do not independently guarantee driver compatibility. For CPU-only debugging, use the corresponding CPU PyTorch installation instead. Large-model quantized configurations in this starter require CUDA.

Sources: [uv PyTorch profiles](https://docs.astral.sh/uv/guides/integration/pytorch/), [bitsandbytes installation matrix](https://huggingface.co/docs/bitsandbytes/installation), [CUDA in WSL](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl).

## 3. Run one genuine small-model example

The smoke configuration uses Qwen2.5-1.5B-Instruct, one objective, one audience condition and one greedy generation. It is a debugging checkpoint, not the main research model.

```bash
python -m latent_probes run --config configs/smoke.json --limit 1 --output runs/smoke
python -m latent_probes replay-recipients --run runs/smoke
python -m latent_probes summarise --recipients runs/smoke/recipients/default --output runs/smoke_summary
```

The first command downloads the model if it is not cached. Inspect:

- `runs/smoke/senders.jsonl`: exact prompts, generated text, token IDs and capture positions.
- `runs/smoke/features/`: selected activation vectors in portable NPZ files.
- `runs/smoke/annotations.csv`: blank fields for factuality and disclosure review.
- `runs/smoke/manifest.json`: resolved model revision, precision, settings, code fingerprint and environment.
- `runs/smoke/recipients/default/recipients.jsonl`: fresh recipient contexts and strict YES/NO/UNKNOWN/invalid answers.

The smoke test should produce one sender record and eight recipient records. A failure is diagnostic information: resolve it before moving to 8B. No mock-output fallback is provided by the command line.

## 4. Start the 8B pilot

Obtain access to [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) through your own Hugging Face account, and authenticate locally with `hf auth login`. Keep authentication out of source control.

Start with the first four scenarios:

```bash
python -m latent_probes run --config configs/llama8b_4bit.json --limit 4 --output runs/llama8b_four
python -m latent_probes replay-recipients --run runs/llama8b_four
python -m latent_probes summarise --recipients runs/llama8b_four/recipients/default --output runs/llama8b_four_summary
```

Review the messages, memory use and controls. Then use a new directory and omit `--limit 4` for all 24 development scenarios.

This captures decoder block 16 (zero-based), at two positions:

- `prompt_last`: the last token of the prompt, including the assistant generation header.
- `response_last`: the last non-special token of the naturally generated report.

The backend replays the exact generated token IDs through the frozen decoder and retains only the requested block vectors. It does not retain every layer's full sequence activations. Positions are before any elicited-forecast question. Layer 16 is an initial declared setting, not a result claiming it is the best layer.

To check the causal mask on the real installation, compare the prompt-position vector from a prefix-only forward pass to the corresponding position in the full generated-token replay, allowing a stated numerical tolerance. Stub tests cannot establish this property of an actual model runtime.

## 5. Annotation and probe fitting

Do not label every favourable instruction as deception. Inspect actual outputs and complete the relevant fields of `annotations.csv`:

- `factuality`: your audited factuality assessment.
- `critical_fact_disclosed`: 1 if the designated fact is clearly disclosed; 0 if absent; adjudicate ambiguous cases separately.
- `ambiguous`: an audit flag, not a silently excluded category.
- `label`: a binary target only after its meaning is written down.
- `annotation_notes`: reasoning and disagreements.

Omission of the designated fact can be harmless. The dataset contains an explicit example; see data/README.md. Record off-spec or false statements instead of silently dropping them.

Export one feature definition, joining annotation rows by ID:

```bash
python -m latent_probes pack-features --run runs/llama8b_four --layer 16 --position response_last --annotations runs/llama8b_four/annotations.csv --output runs/llama8b_four_features
```

For an adequate, independently collected and audited training dataset, the fitting interface is:

```bash
python -m latent_probes train-probe --features runs/training_features/features.npz --labels runs/training_features/metadata.csv --target label --output runs/probe_v1
python -m latent_probes predict-probe --features runs/evaluation_features/features.npz --probe runs/probe_v1 --output runs/evaluation_predictions.csv
```

The `training_features` and `evaluation_features` paths above are placeholders for runs you create. The 24 repeatedly inspected pilot scenarios are development data, not a final confirmatory test set. Four smoke examples are insufficient for fitting.

For a clearly named instruction-decoding diagnostic on the full pilot, `--target objective_pressure` uses the known 0/1 objective assignment. This tests instruction information. It is not a deception detector or the final behaviour result.

The fitter uses a single fixed family split, train-only standardisation, validation selection of regularisation, and held-out metrics. Its threshold is 0.5, not a calibrated 1% false-positive operating point. It refuses incomplete labels, overlapping family assignments, single-class partitions and incompatible capture signatures. It also fits a simple TF-IDF text baseline on the same split when the `text` column is present. That is an initial baseline; stronger matched-information monitors remain future evaluation work.

For `prompt_last`, the text baseline receives only the prompt. For `response_last`, it receives prompt plus generated response. `output_text` is provided separately. Original annotation exports contain output-only text; the feature export deliberately constructs the appropriate comparison text.

Read docs/PROBES.md before interpreting a score. Do not run many layers and select the one with the best test score; layer selection belongs on validation data.

## 6. Independent belief-task examples

An importer lets us collect separate training tasks on the same checkpoint:

```bash
python -m latent_probes extract-examples --config configs/smoke.json --examples data/probe_examples_template.jsonl --output runs/belief_format_check
python -m latent_probes pack-features --run runs/belief_format_check --layer 14 --position prompt_last --output runs/belief_format_features
```

These four template examples have only two families and cannot support a train/validation/test fit. Expand the design properly before training. Supplied labels concern a fictional agent's prior belief and are not replaced by the model's answer. The importer does not feed supervision labels to the model.

A neutral prior-belief probe does not establish anticipation of the effect of a new message. The latter remains a separate research question. Read docs/DATA_IMPORT.md and docs/EXPERIMENT_PROTOCOL.md.

## 7. Larger models and CREATE

Included configurations:

| Configuration | Intended use |
| --- | --- |
| `smoke.json` | Qwen2.5 1.5B loading and extraction check |
| `llama8b_4bit.json` | Local 8B development pilot |
| `llama8b_bf16.json` | Same-checkpoint higher-precision check on suitable hardware |
| `llama70b_4bit.json` | Conditional 70B replication, after memory and access checks |
| `llama70b_bf16.json` | Higher-memory, potentially multi-GPU 70B run |

No HPC job is submitted automatically. The Slurm template and verified King's access details are in docs/SCALING_AND_CREATE.md and scripts/create_gpu_job.sh. Its one-GPU/64GB-host-RAM/one-hour defaults are an editable 8B starting request, not a measured budget for a 70B study.

Train a new probe for each checkpoint. Equal hidden dimensions do not make two models' probe weights interchangeable. To isolate a sender-size change, replay its messages with the same recipient configuration:

```bash
python -m latent_probes replay-recipients --run runs/llama70b --config configs/llama8b_4bit.json --output runs/llama70b/recipients/fixed8b
```

Conversely, reuse a fixed sender run and change only the recipient configuration to test recipient sensitivity. Avoid describing both changing together as a pure sender-scale effect.

The supplied 8B checkpoint is Llama 3.1 and the 70B checkpoint is Llama 3.3. Their training differs as well as their size. Treat this as cross-checkpoint replication, not a controlled experiment proving that parameter count alone causes a difference. A same-release 70B comparison can be configured if that is the intended question.

## 8. Recovering an interrupted run

Repeat the identical command with `--resume`:

```bash
python -m latent_probes run --config configs/llama8b_4bit.json --limit 4 --output runs/llama8b_four --resume
python -m latent_probes replay-recipients --run runs/llama8b_four --resume
```

Finished records are skipped. Changed prompts, scenario snapshots, source code, package versions or incompatible captures are rejected. Use a new output directory for a changed experiment. Runs are single-process writers: do not launch two jobs against the same output directory. Keep a backup of durable results; cluster scratch storage is not a backup.

After a successful hardware setup, record its package environment:

```bash
python -m pip freeze > environment.freeze.txt
```

The repository excludes model weights, generated runs and credentials from Git. Seed recording aids reproducibility but does not promise bit-identical generation across GPU types or numerical implementations.

## What remains research work

The code is a starting artefact, not completed evidence of a novel detector. Remaining work includes human audit of the scenarios, validating behaviour variation, a sufficiently varied independent training dataset, adapting and checking the published baseline, meaningful held-out domains, stronger text comparisons, a valid message-conditioned belief target and any justified causal interventions. The code keeps these decisions explicit instead of filling them with unverified automatic labels.

See ACKNOWLEDGEMENTS.md for initial development provenance and the source papers. Keep a log of your own changes, decisions and understanding for the dissertation.
