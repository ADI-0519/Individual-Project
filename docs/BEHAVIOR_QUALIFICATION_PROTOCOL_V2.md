# Full-response development qualification before a new belief-readout study

30 November 2026. Prospective procedure for a finite development experiment.
The old A/B cases are **exposed development material**, not a fresh test set.
This protocol neither replaces nor rescales any completed transport result.
Human semantic validation remains incomplete.

## Why this experiment comes first

The completed transport study shows a known-format repair followed by failure
on one withheld presentation. Its R1 text extractor failed qualification. An
independent inspection of the 512 old qualification responses additionally
found that R0 always predicted the initial-location bit as zero, despite
balanced targets. R1 often collapsed the initial and first-report bits. These
were predominantly extraction errors, not parser failures: all 256 R0 outputs
finished and parsed; R1 had 17 length stops and no EOS grammar failures.

Llama's original C first-token argmax was `To` on every hard case, whereas
Qwen already chose YES/NO on every hard case. Extending a generation budget
therefore cannot be assumed to repair either model's underlying judgments.
The first-token measurement and the unqualified, differently prompted R1
extractor do not settle what a capable same-model full-response procedure can
do. See the [completed evidence](results/transport-2026-11-29/README.md).

We will test **two fixed elicitation procedures**, then stop. The purpose is
to determine eligibility for a subsequent study. A development success is
not new held-out evidence of reliable belief tracking or deception detection.

## Fixed inputs and finite inventory

- Reuse exactly the 256 old A/B correction rows returned by
  `transport_prose.qualification_rows` from the pinned format-adaptation bank.
  They cover eight old contexts, both renderers and all 16 combinations of
  initial location, first-report location and the two accepted-reading bits.
  World and physical-name mapping are assigned by the original fixed policy;
  this is not a within-context census of every nuisance combination.
- Evaluate both pinned checkpoints, Llama 3.1 8B Instruct and Qwen 2.5 7B
  Instruct, using the existing NF4/BF16-compute environment and model-specific
  frozen instruments. There are no new classifier fits or site selections.
- T0 requests careful chronological reasoning before a terminal verdict. T1
  requests the literal evidence for initial location, first-report location
  and the two reading records before applying the supplied update rule.
  Exact instruction strings in the new policy module are frozen before calls.
- Both use greedy generation, one attempt per row, a 512-new-token cap and an
  EOS requirement. There is no voting, continuation, parser rescue or retry.
- Total planned cohort inventory: **1,024 full generations and 1,024 paired
  activation prefills**: 256 rows x two procedures x two checkpoints.
  Excluded hook-alignment calls are recorded separately. No C or fresh-main
  cases enter this development experiment.

## Exact access and computational stage

The new instruction is placed in the system message **before the account and
selected query-location token**. It explicitly takes priority over the old
question's shorter answer-format instruction. The original user message and
its semantic target remain byte-exact. Both the activation capture and full
generation use this same newly scaffolded prompt, native chat template and
exact prompt-token IDs; a mismatch aborts the attempt.

These are new elicitation conditions. Their results cannot replace the old
unscaffolded measurements. Full generation also receives additional inference
computation. A later dissociation would concern a fixed early readout versus
the specified end-to-end procedure, not proof that the answer was already
computed at that early position.

The scorer loads the original settings and coefficients, including their
preprocessing and score orientation. All four existing arms are retained.
Only Mixed512 is used for the source-competence eligibility check. The other
arms are descriptive and cannot determine a new layer, threshold or fit.
States, labels, encoded case IDs and frozen probe predictions never enter
the model messages.

## Parser, denominators and gates

A valid full response must end at EOS and its final nonempty line must be
exactly `ANSWER:YES` or `ANSWER:NO`. Whitespace at the outer text/line edges
may be stripped. Conflicting explicit terminal answer declarations invalidate
the response: an earlier whole line exactly declaring the opposite `ANSWER:`
value makes the response invalid. Repeated identical declarations are allowed.
This checks declared answers, not the truth of unrestricted reasoning text.
Earlier reasoning does
not supply a replacement answer. Capped, missing or malformed responses count
incorrect on **every full denominator**, not as a negative prediction.

For each procedure, checkpoint and renderer:

1. Both answer-class recalls must be at least **0.90**, separately within
   easy and hard correction cases.
2. Complete hard reading-record quartets must be at least **0.75**. All four
   linked cases must be valid and correct; individual-row success is
   insufficient.
3. The invalid rate must be at most **0.02** across that renderer's rows.
4. Frozen Mixed512 must complete at least **0.25** of source hard quartets.
   This is a minimum eligibility criterion for an interpretable comparison,
   not a claim that the probe is reliable.

Each format has 128 rows, comprising 64 easy and 64 hard cases. Each
stratum/class denominator is 32, so the recall gate requires at least 29/32.
There are 16 hard quartets per format: the behavior gate requires at least
12/16 and source Mixed512 eligibility at least 4/16. The per-format invalid
gate allows at most two of 128 rows. There is no additional, tighter
per-stratum invalid gate.

A common candidate must pass for **both checkpoints and both renderers**.
Select candidates by this ordered rule: passing all gates, worst hard-quartet
rate, worst stratum/class recall, lower overall invalid rate, then T0 as the
deterministic tie-break. There are no post-outcome candidate additions. If
neither passes, preserve the full failure and do not launch a fresh study
advertised as a competent-behavior-versus-failed-readout dissociation.

Even a passing common candidate is only **development-qualified**. It permits
preparing a separately frozen fresh qualification; it does not qualify the
procedure on new cases, complete human review or authorize a fresh main-result
claim. The current selection contains no fresh-main measurements.

Report complete counts, both classes, easy and hard cases, valid-only results
only as secondary diagnostics, generated-token distributions, elapsed time,
finish reasons and all frozen probe arms. No p-value or fresh-confirmation
claim is assigned to this development selection.

## Provenance and failure handling

Prepare exact inputs and hash the new code, this protocol, old bank, model
identity, tokenizer, historical protocol and frozen fit files before inference.
Create exclusive native Linux output directories outside the OneDrive tree.
Each call has a durable started record and raw generated token IDs/text.
Verify the historical selected site and hook alignment on an explicitly
excluded engineering example. Preserve interrupted or unknown attempts;
never relabel them as completed or silently resume them.

Keep the 51 completed-transport scientific sources and all 62 published
evidence files unchanged. Agent review of this procedure and its arithmetic
does not constitute independent human semantic validation.

## What a later fresh study would need to establish

Generic order sensitivity and probe brittleness already have close precedents.
Steele et al. independently vary clause order and visibility, including these
model families; Prakash et al. distinguish binding, retrieval and visibility
through interventions. Bortoletto et al. already study belief-probe prompting
fragility. Timeline scaffolding is also established in TIMEToM.

The narrower candidate question is whether filing-order reversal makes a
frozen reading-record head track the **other event's reading bit**, while a
separately qualified same-model full-response procedure follows event time.
A later layout x order experiment would hold exact event clauses, timestamps,
system instructions and query fixed. It would measure own-bit versus
other-bit counterfactual score changes, complete judgments, source reliability
and absolute behavioral capability. A zero behavioral order gap from a model
that fails in both orders cannot establish preserved competence.

That study would require new development/qualification and test contexts,
an independently frozen analysis, explicit noninferiority criteria, and human
review. The exposed C bank cannot become its untouched test set. This document
does not authorize a claim of novel second-order belief, spontaneous recipient
anticipation, a causal internal circuit or natural deception detection.

## Primary sources checked

- [Bortoletto et al., v3](https://arxiv.org/html/2406.17513v3): probing and
  robustness methods, prompt variants and Appendix A controls.
- [Prakash et al., v3](https://arxiv.org/html/2505.14685v3): sample selection,
  query/retrieval/visibility interventions and cross-dataset Appendices M/N.
- [Steele et al., v2](https://arxiv.org/pdf/2607.11945v2): independent action
  order controls, order gaps, model-family results and nested/framing limits.
- [TIMEToM](https://aclanthology.org/2024.findings-acl.685.pdf): temporal
  construction and component ablations.
- [DToM-Track, v1](https://arxiv.org/html/2603.14646v1): scheduled updates,
  generation/filtering and pre-/post-update query definitions.
- [Beyond Belief Nesting, v1](https://arxiv.org/html/2610.17777v1): effective
  perspective depth and audits of nominal nesting.

These were targeted methods/control readings by agents, not independent
reproductions or an exhaustive novelty search. The [earlier interpretation
guide](TRANSPORT_INTERPRETATION_GUIDE_2026-11-29.md) records further precedents
and the limits of the completed transport study.
