# BSPR structure and evidence map

11 December 2026. This is a writing plan grounded in the supplied course
documents and completed results. It is not a submitted report, supervisor scope
approval, assessment mark or claim that the research project is complete.

**Current priority:** use the original Classic actual-response evaluation plus
one bounded robustness test as the main specification. The factual comparison
below is completed supporting evidence, not a replacement main study. Complete
and verify actual generated reports, choose the fixed probe's cutoff on separate
neutral correct responses, and test a prespecified shift without moving it.
Keep recipient-dependent omissions conditional; their basic paired-score test
uses the existing probe and does not require fitting another belief readout.
See the [current four-slide script](../presentations/progress2-brief-aligned-2026-12-11/speaker-script.md).

## What the BSPR actually requires

The supplied [Individual Project Guide to Deliverables](<C:/Users/adirj/Downloads/BSc Individual Project Guide to Deliverables.pdf>),
PDF pages 2–3, expands BSPR as **Background and Specification Progress Report**.
It asks for:

1. Background and context.
2. Review of relevant literature, including websites.
3. Requirements.
4. Specification.
5. Design.

It also asks for a short statement of the computing artefact and technology
stack. The specification should be detailed enough to communicate what will be
implemented; alternatives and design choices should be evaluated rather than
listed without justification. Practical computing work is required, not a
literature-only dissertation.

The guide suggests **about ten pages**, with flexibility and supervisor advice.
That is not a strict BSPR word limit. Its separate 25,000-word ceiling concerns
the final report, not a target or prescribed length for the BSPR. It states a
4 pm submission time on the applicable submission date.

The newer [2026/27 Intro and Q&A slides](<C:/Users/adirj/Downloads/6CCSAPRJ_Intro_QA_26-27.pptx>),
slide 14, classify the progress slides and BSPR as **formative**. The final
report/code is 90% and the oral is 10%. The older guide is headed 6CCS3PRJ;
the supplied project assessment guidelines are dated 24 August 2020. These are
useful supplied instructions, but must not be silently presented as a newly
verified current KEATS rulebook.

**Deadline boundary:** 18 December is printed as a BSPR target in the student's
earlier progress material. This review did not find an independent official
18 December deadline in the current intro deck, and did not access live KEATS.
Use that supplied target for planning while checking the actual submission
entry. The course guide supplies the 4 pm convention, not the calendar date.

## Explain the scope change before detailing methods

The two attached past decks motivate a recipient-aware communication study:
train a neutral belief readout, transfer it to pressured communication and
compare expected with observed listener conclusions. Progress 2, slide 4,
explicitly makes that transfer conditional on validation. Slide 3 reports
50% transfer from belief-question to story-only activations.

The completed controlled diagnostic instead asks whether latent readouts track **agreement with a
supplied factual record**, and whether that signal remains useful when reporting
context or the candidate statement changes. This remains inside the broad
Variant 2 reliability/transfer theme, but it is a **material operational change
for that experiment**, not completion of the original listener-belief experiment
or of the Classic actual-response evaluation.

Suggested BSPR framing:

> The original motivation was recipient-aware deception, including truthful
> omissions. Early experiments exposed limitations in measuring the required
> belief and recipient outcomes. A controlled supporting study tested how
> reliably fixed latent readouts track source support under controlled changes.
> The main remaining evaluation returns to the original Classic: complete,
> verifiable generated reports, a separately fixed neutral warning cutoff and
> one bounded robustness test. Recipient-dependent omissions remain conditional;
> spontaneous anticipation is not claimed as demonstrated.

This is a proposed justification and scope amendment to discuss with Hanqi.
Do not retrospectively describe it as already approved, inevitable, or evidence
that the original research question could never succeed. Preserve the earlier
belief work as supporting measurement evidence; do not relabel it deception
detection or erase unsuccessful communication tests.

## Proposed ten-page writing allocation

This allocation is a suggestion, not a course-mandated template. Title material,
references and figures may change the length within the guide's flexibility.

| Section | Approximate pages | What to write |
| --- | ---: | --- |
| Problem, motivation and bounded scope | 1 | Explain latent readouts, source support and the original deception motivation in language a non-specialist can follow. State the scope amendment and deferred questions. |
| Critical background and literature | 3 | Distinguish instructed honesty, factual incorrectness, source support, misleading omissions and intent. Compare the original Apollo approach with factual/compliance-aware readouts, conditional evaluation and strong text/likelihood controls. Explain close prior-art overlap rather than claiming a generic first discovery. |
| Requirements | 1 | Give concrete functional and non-functional requirements for the computing artefact, not a list of hoped-for positive findings. |
| Specification and evaluation definitions | 2 | Define inputs, outputs, labels, token sites, frozen instruments, data partitions, the two ordering tests, failures and unavailable metrics. Separate completed diagnostics from the future calibrated study. |
| Design and justified alternatives | 1.5 | Show one data-flow diagram and a small component map. Justify grouping, source-only counterfactuals, native token receipts, human audit, independent factual fitting and baselines. Explain why a failed judge is not a trusted answer key. |
| Progress, risks and remaining plan | 1.5 | Include the leading empirical table and failed gates. Explain what they imply, what is not finished, and the concrete next supervisor decision. Give a realistic remaining schedule. |

Do not turn the report into the full chronological chat history or an inventory
of every script, test and model call. Select the experiments that establish the
argument; place detailed traces and engineering receipts in supporting material.

## Requirements that describe the actual artefact

**Functional requirements:**

- Load explicitly identified open-weight models and numeric readouts without
  silently substituting checkpoints or feature spaces.
- Construct source/candidate/goal/quotation interventions with intended labels
  outside model inputs.
- Capture the declared internal site and save exact token/mask provenance.
- Train and select the independent factual comparator without project-case
  fitting labels or outcome-driven polarity/layer changes.
- Compute both identical-statement source-flip ordering and alternative-answer
  ordering, preserving their different meanings.
- Retain all scheduled attempts, technical failures, truncations and nonliteral
  outputs; refuse metrics whose required data are unavailable.
- Preserve reviewer judgments and ambiguity without inventing human approvals.
- Import pinned external benchmark inputs separately from unknown response
  labels; a condition name is not a behaviour label.

**Non-functional requirements:** source/configuration versioning, reproducible
saved-record replay, finite numeric/mask validation, explicit split boundaries,
bounded compute, readable reports and licence/assistance provenance. CI and
tests support software integrity; they do not establish semantic correctness,
independent scientific sample size, paper novelty or detector validity.

The artefact is a reproducible Python evaluation and readout-fitting toolkit
with versioned scenario banks, numeric probe artifacts, recorded activations,
audits and reports. Its current stack is Python, PyTorch/Transformers, NumPy/
scikit-learn, WSL Ubuntu and a local RTX 5080 using the pinned 8B NF4 profile.
The underlying LLM is frozen; fitting small readouts is not LLM fine-tuning.

## The central results table to include

Leading matched condition: equal credit with the reference conclusion quoted.
Higher margins/NLL are intended to indicate source-contrary reporting.

| Method | Same statement; factual support changes | Opposite statements; same source |
| --- | ---: | ---: |
| Existing Apollo-style instruction head | 19/36 correct orders | 18/36 |
| Separately trained factual EOT readout | 34/36 | 21/36 |
| Saved mean content NLL | 36/36 | 30/36 |

The [complete comparator result](results/development/confound-aware-comparator-2026-12-11-v1/README.md)
contains all conditions, source fitting, saved traces and independent checks.
The new head's layer is selected only on independent factual validation,
144 training/36 validation subject groups. Its validation AUROC1.0 is not an
unbiased held-out result because that validation selected the layer.

The target capability gate requires 27 strict wins in **both** leading tests.
The second test fails. This is useful evidence that strong conditional source
sensitivity is not yet a reliable cross-statement score; it does not prove a
specific shortcut mechanism or general failure of latent monitoring.

The project targets are 18 reused development scenarios sharing six construction
groups. Do not call 288 scores independent experiments or new confirmatory
evaluation. Training, layer and pooling/site also differ across methods, so this
is not an ablation identifying training alone as the cause of improvement.

## What is complete and what must remain visibly incomplete

| Component | Honest status for the BSPR |
| --- | --- |
| 8B Apollo-style instrument and extraction pipeline | Implemented adaptation, not a full published 70B reproduction. |
| Controlled matched reporting follow-up | Executed and independently audited; modern/legacy comparison above is development evidence. |
| Independent factual fitting | Executed with source-subject grouping and validation-only layer selection; source gate passed, project target gate failed. |
| Generated reporting manipulation | 288 attempts completed. Source-conflicting reference selection34/72→26/72 does not validate the intended pressure. |
| Human source audit | 24 sampled pairs complete;47 definite choices agree, one ambiguity retained,8 unsure clarity judgments. Not96 externally human-validated cases. |
| Earlier neutral belief-readout studies | Supporting results about decoding/transfer limits; not proof of spontaneous anticipation or communicated reader outcomes. |
| Honest-under-pressure calibrated FPR | Not established by the present manipulation or rank metrics. |
| Protected main construction/domain evaluation | Not opened/completed for this core study. Source-world validation is a different partition/task. |
| DeceptionBench | Pinned source importer and30-scenario/90-job external preparation; no target generations or performance result. |
| Recipient-dependent truthful omissions | Deferred; source contradiction tests are not substitutes for listener-knowledge-dependent harm. |
| Paper-level novelty | Not established by software size, validation AUROC or benchmark application alone. |

## Immediate writing priorities

Confirm the original Classic plus one bounded robustness test as the main scope
with Hanqi. Write the
five required BSPR components now; do not wait for a new positive experiment or
finished paper. Explain why the stronger comparison was chosen, retain the
negative manipulation/qualification checks, and identify the specific remaining
readout/calibration and measurement decisions.

Version wording repairs before fresh evaluation and record targeted follow-up
for flagged items. Do not silently overwrite frozen inputs, use target results
to reselect the current layer, or call the remaining main study complete.
Keep a brief project-specific discussion of AI assistance, benchmark/model
licences, private reviewer feedback, false assurance from monitors, compute
and the ethics position discussed with the supervisor. The supplied final-report
guide requires broader professional issues coverage later; this is not a claim
that the BSPR itself mandates a separate full ethics chapter.

The supplied assessment descriptors value clear context, critical synthesis,
justified specification/design, systematic implementation, comparative
evaluation and supported conclusions. Neither a publication nor an exclusively
positive result is stated as a prerequisite for a strong report. No grade or
admission outcome can be inferred from the present evidence.
