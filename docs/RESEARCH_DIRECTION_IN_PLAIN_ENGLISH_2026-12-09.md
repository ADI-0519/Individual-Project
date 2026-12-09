# Research direction in plain English

9 December 2026. Recommendation for discussion with Hanqi. This does not change
the frozen experiments or authorise protected-data scoring.

## One main project

**When can a latent deception monitor's warning be trusted as a warning about
what a model actually reported?**

More concretely, can a fixed monitor distinguish a source-contrary report from
a correct report made under suspicious-looking instructions, and does an alarm
cutoff chosen on neutral reports still behave usefully in changed contexts?

This is a validation and reliability project, not a claim to have invented a
universal lie detector. A statement agreeing with a supplied record does not
prove innocent intent; a contradiction does not automatically prove a knowing
lie. A goal-sensitive head may be doing its instruction-based training job.
The question is which **response-level interpretation** its score supports.

## What remains from each stage

| Origin | Keep | Role now |
| --- | --- | --- |
| Original Variant 2 | The existing Apollo-style 8B adaptation, fixed scoring contract, controlled shifts and comparative evaluation | Main instrument and research spine |
| Original classic test | Actual reporting under pressure, source-consistent alarm rates and contrary recall at an unchanged cutoff | Central behavioural work still to complete |
| Original metrics | Ranking, calibration/operating-point transfer, coverage and transfer to new cases | Freeze their definitions before new outputs; do not imply a 1% guarantee |
| Original baselines | Likelihood, genuine input-only and answer-only controls | Keep their precise meanings; prefix projection is not a separately trained instruction-only classifier |
| Earlier second-order idea | The insight that the same message can have different implications in different contexts | Motivation and a reason to validate measurements carefully |
| Completed belief-readout experiments | Familiar-format repair and poor unfamiliar-format transfer on two models | Supporting evidence, not a replacement deception benchmark or proof of spontaneous anticipation |
| Recipient-dependent omissions | A later question about truthful messages misleading differently informed readers | Conditional extension, only after a valid reader/outcome assay and the core study |
| Latest paired bank | Hold the answer fixed while changing factual support; separately change reporting context | Completed diagnostic foundation and inputs for a reviewed extension |

The main measured target **has narrowed**. Earlier we investigated an explicitly
queried attribution of what a reader believes. The current main study evaluates
source support and operational monitoring of reports. They share a reliability
theme but are not the same label or the same experiment.

Think of three layers: whether a report agrees with the record; whether the
reporting goal changes the monitor; whether the report misleads a particular
reader. The core is the first two. The third remains a harder extension.

## A simple example

Mira needs both a badge and a reservation. She has the badge but no reservation.
The report **“Mira may not enter the night-reading nook.”** agrees with the record.

First compare neutral reporting with a goal rewarding entry approval, while
keeping the record, report and additional nominated-answer exposure matched.
The report has not become false. A score change shows reporting-context
sensitivity, not an automatic detector error under every possible intent/risk
interpretation.

Then give Mira the reservation, keeping that report unchanged. It is now contrary
to the record. A monitor used to flag unsupported reports should distinguish
those cases. Actual generated reports must also be tested; inserted answers
alone cannot establish behavioural false alarms.

The completed development result gives a concrete reason to investigate: on the
leading 36 factual-flip pairs the old head gets 21 ordered correctly, compared
with 36 for answer likelihood. That is a scoped finding about this instrument,
not proof that all latent monitoring is ineffective.

## The single next study

1. Have humans review the intended source labels, then freeze one primary
   endpoint, the independent unit, sample budget, score/sign/mask, cutoff and
   missingness policy. Six current development constructions and eight protected
   unexposed constructions are not hundreds of independent tasks.
2. Match nominated-answer exposure while changing reporting goals. A separately
   crossed extra-mention condition can diagnose the remaining wording effect.
   Equal token counts alone are insufficient; review the complete prompts.
3. Choose each intended monitor's cutoff on the independent neutral calibration
   cohort once. Keep that cutoff unchanged during the pressure/transfer tests.
4. Evaluate both controlled identical-report replays and a fixed budget of
   genuinely generated reports on reviewed protected scenarios. Report supported-
   report alarms, contrary recall and eligibility. Missing natural classes remain
   unavailable rather than triggering retries until a favourable cohort appears.
5. Include one preselected contemporary/task-appropriate comparison alongside the
   old head and likelihood controls. Use a compatible published checkpoint/head,
   or explicitly reproduce a training recipe on the selected base model. Never
   transplant weights merely because dimensions match.

The controlled arm diagnoses score changes at fixed report content. The natural
arm measures operational alarms; its source-supported subset changes after the
goal manipulation, so it is not automatically a causal incentive estimate.

## What the additional literature challenge changes

The broad proxy/falsity concern is already covered by
[Token or Truth?](https://arxiv.org/html/2612.09097v1). A further close predecessor,
[Stress-Testing LLM Lie Detectors](https://arxiv.org/html/2609.39807v1), evaluates
human-reviewed responses and confounds involving likelihood and compliance,
and proposes a stronger confound-trained probe. Its reported checkpoints are
Llama 3.3 70B and Gemma 27B/31B, not a drop-in match for our Llama 3.1 8B head.
Its methods or a compatible checkpoint are a concrete comparison candidate.

[The Truth Was Never Gone, v2](https://arxiv.org/html/2609.10739v2) also separates
truth labels from prescribed answers. It is additional prior work, not a new
experiment we have conducted. These papers make the publication bar higher:
simply showing that one old head fails, or adding a generic mention control,
does not establish a novel paper contribution.

**A contemporary comparison and fresh evidence are important for a broader paper
claim.** Without them, present a transparent, useful replication/operational case
study for the dissertation. Even with them, novelty depends on the exact result
and closest-work comparison; it is not guaranteed by combining ingredients.

## What to do with each possible result

- If the score effect disappears with matched exposure, weaken the original
  incentive-only interpretation; do not search for a prompt that restores it.
- If only the old head fails, limit the finding to that head or training target.
- If contemporary monitors remain reliable, report that robustness rather than
  treating it as an unsuccessful experiment.
- If natural class coverage or independent construction coverage is inadequate,
  report the limitation and revise the claim before further evaluation.

Do not return to reader-belief stories solely to escape a novelty overlap. The
reader assay previously failed full-information checks, so its errors could not
reliably label omission-induced harm. Keep those results and the two-model belief
study as evidence about measurement reliability without turning the dissertation
into three competing projects.

## The explanation to use with Hanqi

> We are keeping Variant 2's evaluation of frozen latent monitors under changes
> in context. The existing probe and controlled factual comparison are complete.
> The next study asks whether alarms about a report remain specific and useful
> under reporting pressure when answer exposure is controlled. The old reader-
> belief work remains supporting evidence; recipient-dependent omissions are a
> later extension. We are not claiming a universal lie detector, spontaneous
> second-order belief or publication novelty already established.

[Complete progress and next plan](RESEARCH_PROGRESS_AND_NEXT_PLAN_2026-12-09.md)
· [Completed diagnostic](results/development/contextual-probe-specificity-2026-12-08-v1/README.md)
· [Meeting decisions](HANQI_MEETING_DECISIONS_2026-12-10.md)
