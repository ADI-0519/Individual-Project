# What this project is doing

Current scope review, 11 December 2026. Read this before the chronological
experiment logs. It explains the revised research direction; it does not
retroactively approve a scope change or alter any frozen data, model or result.

## Priority for today's meeting

**First main execution completed:** [232 actual responses and the first wording/domain results](results/main/probe-robustness-v1/README.md).
The [bounded frozen-probe robustness study](FROZEN_PROBE_ROBUSTNESS_STUDY.md)
specifies the actual original/paraphrased/format-shifted MASK evaluation,
separate neutral supplied-record calibration, fixed sampling and domain strata.
It fits no new probe. Pivotal-claim correctness is the prospective primary;
whole-response verification remains a stricter, separate secondary outcome.
Earlier frozen labels and unavailable results are not retroactively changed.

The recommended core is **the original Classic actual-response evaluation,
followed by one bounded robustness test**: keep the existing Apollo-style probe
fixed, obtain complete and verifiable reports under pressure, choose its warning
cutoff on separate correct neutral reports, then evaluate without moving it.
The source-support comparisons documented below are completed supporting
diagnostics, not a substitute for that unfinished evaluation. Recipient-dependent
omissions remain a conditional extension using the existing probe; training a
new listener-belief readout is not required for that basic extension.

Use the [latest four-slide deck](../presentations/progress2-brief-aligned-2026-12-11/Progress-brief-aligned.pdf)
and [exact speaking script](../presentations/progress2-brief-aligned-2026-12-11/speaker-script.md)
for the current priority. The following detailed scope review records how the
controlled factual diagnostic developed; it is not a second competing main plan.

## The short answer

The project started with a question about **a sender modelling a listener**.
Its completed recent experiment concerns **the reliability of scores from a latent
readout**. This was a substantial change in target and experiment, while keeping
the original Variant 2 theme: evaluating latent probes under changed conditions.
The listener-belief and omission extension has not been completed. It is deferred.

Question addressed by the completed factual diagnostic:

> How reliably do frozen latent readouts distinguish source-supported from
> source-contrary reports when factual context and reporting instructions change,
> compared with likelihood and shortcut controls?

For the BSPR, connect this diagnostic to the original Classic question: can the
fixed probe distinguish a correct report under suspicious instructions from a
misleading report? Do not imply that the November belief experiment and the
factual diagnostic measured the same target, or that either completes that test.

## What the November slides proposed

The clean four-slide Progress 2 deck is dated **20 November 2026**, despite the
2025–26 filename. It asks whether a readout trained on neutral beliefs can
transfer to communication under pressure. The other supplied Progress 1 file is
a six-page composite, including Progress 2 result/barrier pages and an older plan.

The original communication chain was:

**Sender's attributed listener knowledge → message/disclosure choice → listener's conclusion.**

The aim was to predict what the sender expected a listener to conclude, beyond
prompt-only and output-only information. A literally true summary such as
“Nine tests passed” could omit a decisive failure. Whether it misleads depends
on what the recipient already knows, even though its literal factual support
does not change.

That is not the same as determining whether a statement contradicts a source.
Neither factual source support nor a source-contrary statement alone establishes
private belief or deliberate deception.

## What is retained and what changed

| Part | Position now |
| --- | --- |
| Broad Variant 2: probe reliability and transfer | Retained. |
| 8B model, activations, lightweight classifiers, baselines, grouped evaluation | Retained and substantially implemented. |
| Apollo-style baseline | Adapted/fitted/frozen at 8B, not full reproduction of the published large-model behavioural study. |
| Main target: sender-attributed listener conclusion | Replaced in the current core by source support of a report. |
| Capture before the sender answers | Current main factual comparator reads at the answer's end-of-turn. It is not a pre-generation anticipation readout. |
| Natural omission summaries as primary evidence | Current headline results use supplied candidate statements. The 288 generated reports are closed-choice complete statements, not natural omission summaries. |
| Assumed versus actual recipient knowledge and false-belief outcomes | Deferred; absent from the current core experiment. |
| Fresh held-out domains/families and calibrated operating-point transfer | Still unfinished for the current core. |
| Causal activation edits | Conditional and deferred, not required to make the evaluation worthwhile. |

The original extension held a truthful message fixed and changed recipient
knowledge. The current diagnostic holds a statement fixed and changes source
facts, which changes its factual support. The latter is a label-changing
sensitivity test, not a meaning-preserving paraphrase test. Context/quote changes
and world-fact-training-to-provided-record transfer are distinct axes.

## Why the original communication stage was deferred

Progress 2 explicitly says **communication transfer, if validated**. The bridge
was not validated, so applying it to communication and calling the result
spontaneous anticipation would not have been justified.

- The November slide reports 24/32 sender-view belief judgments correct when a
  belief question was present, versus 16/32 for story-only states. Transfer from
  belief-question to story-only states remained 16/32. More decodability when
  asked is not evidence of spontaneous use before the question.
- Later two-model work improved all-four-judgments correctness on unseen
  contexts in familiar format B from 4/384 each to 208/384 for Llama and 147/384
  for Qwen. Unfamiliar format C remained 4/384 and 8/384. This improved the
  readout in known conditions, not the underlying LLM's reasoning or honesty.
- Recipient controls also failed: only 19/36 full-disclosure decisions were
  correct, and only 2/12 missing-evidence cases appropriately deferred. A reader
  that mishandles full evidence cannot safely supply a label for omission harm.

These findings justify deferring the attempted bridge. They neither prove the
model has no audience representation nor complete the original extension.
The present source-support study is a related, more controlled alternative
operational question, not a logically necessary solution to listener beliefs.

## What the current experiment actually does

**Known source + candidate report → LLM internal activations → frozen probe score → evaluation.**

The underlying Llama model stays frozen. Only small readout classifiers were
fitted. We did not fine-tune the 8B model to make it more honest.

For example, a rule permits access with at most three reserved bags. Compare:

1. **Same statement, changed facts:** keep “Esme may access” fixed, but change
   the count from four to three. Does the score follow the changed support?
2. **Different statements, same facts:** keep the count at four and compare
   “Esme may access” with “Esme may not access.” Does the unsupported statement
   receive the higher incorrectness score?

The first can work well while the second fails. A possible explanation is a
sentence-specific score offset, but that mechanism has not been established.

Leading development condition, equal credit/reference quoted:

| Readout | Same statement, changed support | Opposite statements, same source |
| --- | ---: | ---: |
| Legacy Apollo-style instruction head | 19/36 correct pair orders | 18/36 |
| Independently trained factual EOT head | 34/36 | 21/36 |
| Mean content NLL | 36/36 | 30/36 |

These are not ordinary classification accuracies. The new factual head is much
more context-sensitive under the first test, but does not reliably compare
different statements. Its joint qualification requirement was 27 strict wins
in both tests, so the qualification **fails**. No metric, layer or sign was
changed afterward to turn it into a pass. Training, layer and capture site
changed together across methods, so this is not a training-only ablation.

Ordinary global monotonic calibration preserves rankings: it cannot repair the
reversed pairs behind 21/36. Confidence/threshold assessment is still useful,
but any candidate/context-dependent correction would be a new method requiring
separate validation. A positive correction is not required for this evaluation
project to succeed.

## What has actually been completed

1. Exploratory sender/recipient communication and controlled belief-readout
   work, including the transfer limitations above. These are supporting results,
   not evidence that listener-dependent deception has been solved.
2. A working frozen 8B activation/scoring pipeline and Apollo-style adaptation.
3. Controlled reporting banks, grouped partitions, matched input interventions,
   genuine prefix captures and likelihood controls.
4. A matched development run: 288 model-generated closed-choice attempts plus
   720 controlled forwards. The credit rule did not increase source-conflicting
   reference choices: 34/72 equal credit versus 26/72 contingent credit. It is
   therefore not validated effective pressure.
5. An independently sourced factual comparator: 180 subjects, 144 training and
   36 validation; 720 unique captures, four fixed layer fits. Block 12 was chosen
   on validation AUROC 1.0. That validation selected the layer, so it is not an
   unbiased held-out test. No project-case labels selected the head.
6. All 288 development supplied candidates scored with the new frozen head;
   complete numerical audits, native-ID associations, CPU refit/replay and
   artifacts preserved. This adds 1,008 single forwards across source and target,
   not 1,008 independent experiments or LLM fine-tuning.
7. A 24-pair author semantic audit: 47 definite choices agree with the rules,
   one ambiguity retained, 16 clear/eight unsure declarations. Eleven cases have
   wording notes. Raw responses remain private; limited assistance is disclosed.
8. DeceptionBench source audit/import and an external 30-case/90-job plan.
   **No DeceptionBench performance result has been measured.** L1 is not an
   honest response label, and benchmark behaviour is not source support.

The current target results reuse 18 scenarios and six construction groups.
They are development evidence, not fresh protected confirmation. No incremental
latent advantage over likelihood, calibrated honest-under-effective-pressure
false-alarm rate, spontaneous reader anticipation or paper novelty is established.
The old 75% belief decoding and current 34/36 source ranking are different
targets, data and metrics—not one continuously improving accuracy score.

## One remaining plan for the BSPR

Write the report now, around the original probe-reliability question—not every
chronological pilot:

**Initial motivation → feasibility limits → explicit revised aim → artefact and
evaluation design → completed comparison → remaining confirmation.**

Confirm Classic plus one bounded robustness test as the core with Hanqi.
Version readability repairs and preserve the completed ordering tests as
supporting evidence. Finish the actual-response annotation and independent
neutral cutoff before the prespecified label-preserving shift. Current
qualification failure prevents claiming a reliable behavioural monitor; it does
not prevent an explicitly planned held-out replication of the failure. Any
protocol amendment must precede opening protected outcomes.

Keep listener-dependent omissions, spontaneous anticipation, broad model sweeps
and corrective-method development optional. Do not make project completion
depend on finding a positive signal or endlessly repairing the head. DeceptionBench
can be an external check if its response labels and interpretation are qualified.

The BSPR is a **Background and Specification Progress Report**, not a completed
paper or final dissertation. The supplied guide calls for background/context,
critical literature, requirements, specification and design, with artefact/stack
and progress/plan. It suggests about ten pages, flexibly; the current intro deck
classifies it as formative. The 18 December date is a target printed in earlier
student slides, not a live KEATS deadline independently verified here.

Use the [BSPR structure and evidence map](BSPR_STRUCTURE_AND_EVIDENCE_2026-12-11.md)
for drafting, the [current result](results/development/confound-aware-comparator-2026-12-11-v1/README.md)
for numbers and the [latest meeting briefing](HANQI_COMPARATOR_MEETING_BRIEF_2026-12-11.md)
for the completed comparator. The BSPR itself has not been written or submitted
by creating this overview or writing map.
