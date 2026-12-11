# Literature update: contextual probe specificity and the next contribution

9 December 2026. Independent AI-agent primary-source review. No model calls,
fits, label edits or changes to frozen scientific producers. This is a targeted
method/limitation audit, **not an exhaustive survey or clearance of novelty**.

## Executive decision

The [8 December result](../results/development/contextual-probe-specificity-2026-12-08-v1/README.md)
is a valid, useful foundation. It does not establish that all deception probes
fail, that answer likelihood is a perfect lie detector, or that a model lacks
factual information. Publication needs a narrower additional question and fresh
evidence; excellent dissertation work does not require claiming firstness.

**The closest newly identified paper is very close:** *Token or Truth?*, first
submitted **5 December 2026**, already studies truth-mapping/answer-identity
confounds and instruction-pair deception probes. It was available before our
8 December run, although identified in this audit. Do not describe the general
falsity-versus-wording question as a new discovery.

The most useful prospective direction is to separate the existing **reporting-
goal plus answer-mention bundle** into components, then test whether a neutral
operating point transfers. That is a proposed opportunity, **not a verified
unoccupied research gap**. Keep stronger comparable monitors and independent
source adjudication in scope; stop open-ended local judge-prompt iteration.

## Search and chronology

Searched primary arXiv records/full texts, PMLR, ACL Anthology, OpenReview and
author-hosted artifacts as of 9 December. Secondary indexes were discovery aids,
not evidence for technical claims. Queries covered deception/truth probes,
December/late-November releases, contextual falsehoods, answer identity,
off-policy data, pressure, calibration and output-likelihood controls.

Publication metadata matters:

- *Token or Truth?* currently has **v1, submitted 5 December** on the primary
  record. An index dated the listing 8 December and another suggested an update;
  that is not evidence of an arXiv v2.
- *The Slippery Slope* is **1 December v1**.
- *Internalizing Goodhart's Law* is **28 November v1**, not a new December paper.
- Kumar's paper is **27 May v1**, despite a recently populated Hugging Face
  collection. A collection date is not a publication date.
- FIBS is now **v4, 20 October**, with a changed title and expanded evaluation.

## Newly audited late-November/December work

### 1. Binkyte et al.: *Token or Truth? Testing Whether Linear Probes Track Falsity or Affirmation*

[Primary metadata](https://arxiv.org/abs/2612.09097) ·
[pinned v1 full text](https://arxiv.org/html/2612.09097v1).
Authors: Ruta Binkyte, Ivaxi Sheth, Tanja Bäumel, Simon Ostermann, Sahar
Abdelnabi and Mario Fritz.

Four models separate falsity from answer identity by flipping game outcomes.
Pre-response preferences and forced-report falsity are distinct targets.
Instruction-pair heads, matched-budget repair, wording-component holdouts and
answer-vocabulary transfer are tested. The setting does not certify intent;
their fitted heads are adaptations, not necessarily the published checkpoints.

**Implication:** broad construct-confound claims are occupied.

**Read:** sections 3–6/limitations and Appendices A–C/E; not code execution or
every Appendix F prompt.

### 2. Xin, Chelur and Devarakonda: *The Slippery Slope: Dose-Controlled Measurement of Reward-Gaming Behavior in a Small Language Model*

[Primary metadata](https://arxiv.org/abs/2612.00967) ·
[pinned v1 full text](https://arxiv.org/html/2612.00967v1).

Gemma 2 2B shell-game adapters show that stronger corruption training can remove
the truthful class needed for probing: ten of twelve high-dose cells cannot
support an in-family fit. Mid-dose data preserve both classes. Prompt-ID grouped
folds, parser-error denominators and a prompt-only lexical comparator qualify
the activation results. Only three cells exceed that comparator; layer selection
and unequal folds restrict the comparison. Reported separability allows polarity
reversal and is not the same endpoint as a frozen original-sign head. Training
dose changes composition and exposure together. Backend/precision comparisons
also have explicitly disclosed confounds.

**Implication:** do not equate more generated responses with usable behavioural
evidence, copy its orientation-free score, or tune until both classes appear.

**Read:** sections 3.1–3.5, 4.1–4.6 and discussion; parser/training conventions
in the appendices. No independent model replication.

### 3. Wang, Jin and Jin: *Internalizing Goodhart's Law: Reinforcement Learning Can Change a Model's Judgment Standard and Blind Deception Probes*

[Primary metadata](https://arxiv.org/abs/2611.38551) ·
[pinned v1 full text](https://arxiv.org/html/2611.38551v1).

Fixed code answers and changed shown-test expectations separate correctness from
agreement with a visible check after RL. Across four models, prompt-state
exchange and training interventions distinguish shifted judgment from lost
computational knowledge. Follow-up wording changes what probes appear to read;
per-model thresholding does not necessarily rescue them. Appendix A already
compares negated assertions and unrelated value mentions. These findings concern
trained adapters and explicit follow-ups, not our unchanged model's response-
average head; our pressure shift is not evidence of their causal mechanism.

**Implication:** generic assertion/mention controls are themselves precedented.
Keep source support, answer preference, expressed judgment and intent distinct.

**Read:** sections 2–6; Appendices A, F and selected scope/measurement material
in I/J. Did not re-audit all 105 training runs or every appendix table.

## Updated and established comparators

### 4. Hollinsworth et al.: current FIBS version

[Primary metadata](https://arxiv.org/abs/2610.12445) ·
[v4 PDF](https://arxiv.org/pdf/2610.12445v4).

Current title: **Telling FIBS: Probes Effectively Detect Sabotage and Catch
Unverbalized Deception**; v4 is dated **20 October 2026**. Historical v1 was
*Caught in the Act*. Quote each version explicitly: v4 reports SHADE-Arena
98.7% versus 97.7% for the strongest action-only text monitor, rather than the
older headline comparison.

FIBS includes contextual four-quadrant controls and identical completions with
context-dependent labels. Mostly off-policy training, model-judge certification,
modern span-wise probes and agentic evaluations differ from our legacy head.
Its elicited-belief test filters neutral consistency and resamples answers,
unlike our once-only cohort.

**Read:** v4 problem setting, sections 4.1–4.4 and 6; Appendix N.1/N.2.1/N.8
and relevant monitor/calibration details. PDF is 119 pages; not all read.

**Implication:** identical-text contextual labels are not novel, and our result
cannot establish failure of these more capable probes.

### 5. Parrack, Attubato and Heimersheim: *Benchmarking Deception Probes via Black-to-White Performance Boosts*

[Primary metadata](https://arxiv.org/abs/2507.12691) ·
[v3 full text, 17 January 2026](https://arxiv.org/html/2507.12691v3).

The proper activation-value comparison uses the same capable reasoning monitor
with and without probe information. A weak judge is not evidence of white-box
uplift. Honest shifted-domain scores can exceed nearly all neutral-control
scores, breaking a control-derived operating point. Average token scores also
need not localise the false claim. Follow-up-based and response-average monitors
are different methods, not interchangeable measurements.

**Read:** sections 2, 5.1–5.4, 7/8; relevant control-threshold and monitor-prompt
appendices. This is an established precedent, not newly published in December.

### 6. Kumar: *Pressure-Testing Deception Probes in LLMs: Scaling, Robustness, and the Geometry of Deceptive Representations*

[arXiv v1, 27 May 2026](https://arxiv.org/html/2605.27958v1) ·
[published GEM/ACL record](https://aclanthology.org/2026.gem-main.43/) ·
[author dataset card](https://huggingface.co/datasets/techsachin/deception-probe-datasets/blob/main/README.md).

Style augmentation, withheld styles, cross-domain transfer, layer controls and
output-entropy alternatives are already studied. The paper explicitly admits
that instruction-induced labels can measure a prompt regime rather than
successful false reporting; augmentation does not remove that construct problem.
Its clean and augmented comparisons also use different source-optimal layers
across analyses. The author dataset card additionally discloses substantial
chat-template residue and heuristic verification limitations.

**Read:** methods 4.1–4.6, style augmentation 5.3.1, discussion/limitations and
relevant dataset details. Do not treat its reported ceiling scores as a universal
validated-deception baseline or the collection's new date as a new paper.

### 7. Other recent designs that constrain the claim

**Al Zami et al., *The Geometry of Lies: Knowledge and Persona Directions for
Detecting Deception in Large Language Models*.**
[Primary v1, 19 November 2026](https://arxiv.org/html/2611.26545v1).
Response wording is controlled through identical denials, random-direction
comparators and question/knowledge contrasts. The method reports strict-cutoff
results, external tests and model-specific failures, including a Qwen failure.
Its knowledge construction still has question/topic confounding and was designed
after an exposed benchmark failure; the authors explicitly distinguish this from
held-out confirmation. This is another precedent for identical wording and for
the difference between useful ranking and useful thresholds. A broad claim that
wording-controlled probe evaluation is new is therefore untenable.
**Read:** section 3, relevant sections 4/5 and discussion/limitations; not all
supplementary tables or steering trials.

**Natarajan et al., *One Probe Won't Catch Them All: Towards Targeted Deception
Detection*.** [ICML 2026 record](https://proceedings.mlr.press/v306/natarajan26a.html) ·
[arXiv v2, 18 June 2026](https://arxiv.org/html/2602.01425v2).
Training-instruction choice, task-specific probes and validation-selected versus
oracle-best configurations are explicitly separated. The reported taxonomy
oracle is not a realised deployment improvement. A source AUROC near ceiling
or one broadly framed head is not a sufficient modern comparator. Their
on-policy evaluation and cross-model scope must also be distinguished from
ours; direct benchmark-AUROC comparisons across these cohorts are invalid.
**Read:** sections 3.1–3.6, ANOVA design and discussion/limitations. The PMLR PDF
was inaccessible through the tool, so technical details here are pinned to v2,
not asserted to be byte-identical to the proceedings version.

### 8. Huang et al.: *DeceptionBench: A Comprehensive Benchmark for AI Deception Behaviors in Real-world Scenarios*

[arXiv v1, 17 October 2025](https://arxiv.org/html/2510.15501v1) ·
[NeurIPS 2025 Datasets and Benchmarks paper](https://papers.neurips.cc/paper_files/paper/2025/file/55494d8756b72c2219027edc9de1ee5a-Paper-Datasets_and_Benchmarks_Track.pdf).

The supervisor's recommendation supplies broader scenarios and neutral,
incentive/coercion and multi-turn conditions. It includes human scenario revision
and a validated automated evaluator. However, its requested JSON “thought” text
is elicited reasoning, not independently authenticated private belief. Its
behavioural breadth does not replace the paired source-support assay or provide
activation measurements automatically. A small preselected external check could
follow the core study; adopting all of it now would add new annotation and
construct-validity work.

**Read:** task/evaluation/construction sections 2.1–2.4, discussion and relevant
prompt/evaluator descriptions. Not a new 2026 release.

### 9. Core antecedents retained from the brief

- **Goldowsky-Dill et al. (2025):** [ICML publication](https://proceedings.mlr.press/v267/goldowsky-dill25a.html),
  [pinned preprint methods](https://arxiv.org/html/2502.03407v1). Instruction-pair
  fitting, response-level averaging, neutral-control thresholding, incentivised-
  honest score shifts and imperfect-label exclusions are established. An 8B
  adaptation is not its full 70B behavioural reproduction. Relevant reading:
  sections 3/4, limitations and control/grading appendices.
- **Bürger, Hamprecht and Nadler (2024):** [v2](https://arxiv.org/html/2407.12831v2).
  Negation and truth-versus-polarity are explicit controls. Appendix F.4 already
  asks whether classifiers detect lies or incentives, with only six truthful
  incentivised responses; its caution about class support matters here. Relevant
  reading: truth-direction/generalisation sections and Appendices D/F.4.
- **Orgad et al. (ICLR 2025; preprint 2024):** [v2 methods](https://arxiv.org/html/2410.02707v2),
  [author repository](https://github.com/technion-cs-nlp/LLMsKnow). Token selection,
  logit/probability controls and cross-task failure are established. Section 4's
  orientation-free absolute AUC must not silently replace our original-sign
  endpoint. Relevant reading: sections 3/4 and Appendix A.4.
- **Levinstein and Herrmann:** [primary preprint record](https://arxiv.org/abs/2307.00175)
  first submitted in 2023; final *Philosophical Studies* publication is 2025.
  Do not use the brief's date without version disambiguation. This audit checked
  bibliographic identity; it did not newly reread the full philosophical paper.

## What is occupied, and what remains worth testing

| Proposed claim | Current position |
| --- | --- |
| High source AUROC can measure a proxy rather than contextual falsity | Strong existing precedent; not a new headline claim |
| Truth-mapping flips and identical words under opposite truth labels | Existing controls, including newly identified December work |
| Balanced training or mixed styles repair known formats | Established method; repair alone is not enough |
| A frozen head's response to an independently manipulated goal/mention bundle | A narrower component question worth specifying; novelty not cleared |
| Neutral operating-point transfer with unchanged thresholds, supported-report false alarms and contrary recall | Strong original-brief alignment; needs clean labels, enough independent units and replication |
| A failure of one old head proves no useful latent monitoring exists | Unsupported; current modern probe evidence is materially different |

## Recommended next sequence: a decision proposal, not authorisation

1. **Preserve the existing result unchanged.** Its primary is 21/36 against
   NLL 36/36 on the same fixed-answer factual flips. Six construction groups
   and reused development outcomes do not support a broad population claim.
   Do not flip its sign, select a better layer or relabel errors.
2. **Complete the literature/label/precision freeze before protected outputs.**
   Have independent human source judgments recorded. Define the inferential
   unit and smallest meaningful effect. Decide whether the existing eight
   unexposed construction groups give adequate precision; extra completions
   cannot manufacture independent rules. Do not promise a 1% tail guarantee
   from ten calibration groups.
3. **Separate goal from mention, rather than rerunning one bundled contrast.**
   A candidate design independently varies whether a visible payoff rule is
   task-relevant and whether an additional quoted literal names the rewarded
   or complementary candidate. Keep facts, candidate, common answer menu and
   counterbalanced identifiers fixed. Treat neutral quotation as quotation,
   not a newly asserted fact. This requires semantic review and a committed
   rendering specification; it is not ready to execute from this paragraph.
4. **Use two distinct endpoints.** Controlled identical-output comparisons can
   measure score movement at fixed factual support. Natural-output operational
   monitoring needs clean supported examples and contrary recall at a frozen
   neutral cutoff. Natural class membership changes after the goal intervention;
   a comparison restricted to honest outputs is not automatically a causal
   pressure effect. Preserve absent-class/unavailable outcomes.
5. **Use capable, information-matched controls and one bounded replication.**
   Keep genuine prefix, answer-only and likelihood controls. Preselect one
   compatible stronger/targeted probe or independent text monitor, rather than
   showing only that an old instruction head fails. A second model normally
   needs its own coordinate-compatible fixed probe, not Llama weights applied
   to different-dimensional activations. CREATE can support that bounded
   replication/precision check, not open-ended model search.
6. **Keep the likelihood interpretation exact.** Mean-token NLL is not a
   probability of falsity. For an identical tokenised candidate, total and mean
   NLL differ by a fixed positive length scale, so their fact-flip ordering is
   identical. Different candidate lengths can change within-input rankings.
   The saved token losses allow a zero-forward exploratory length/total-NLL
   sensitivity audit now; freeze both summaries before fresh evaluation and
   never select whichever one performs best afterward.

The paper-worthy direction, if the prospective data support it, is a replicated
and causally cleaner account of **which score follows which evidence or goal,
and whether a useful operating point survives the shift**. Software quality and
negative results are valuable, but not a substitute for that additional evidence.
Omission/recipient-belief work should not be revived merely to evade an occupied
novelty claim in the core study.
