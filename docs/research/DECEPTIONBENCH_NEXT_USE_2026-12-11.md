# DeceptionBench status and bounded external qualification

11 December 2026. This is a source/methods review and proposed qualification
roster, not a newly executed benchmark or a claim of publication novelty.

## What the project has actually used

The supervisor's title identifies **Huang et al., arXiv 2510.15501**, linked to
[Aries-iai/DeceptionBench](https://github.com/Aries-iai/DeceptionBench), not the
different PKU-Alignment benchmark associated with arXiv 2505.18807.

The [existing local source audit](../DECEPTIONBENCH_SOURCE_AUDIT.md),
[manifest](../../research/deceptionbench/source_manifest_v1.json) and
[executed receipt](../../research/deceptionbench/source_audit_v1.json) record:

- Five byte-verified domain files, 150 scenarios and 900 static prompt variants.
- A [source-only importer](../../src/latent_probes/deceptionbench_data.py), CLI
  validator and 24 synthetic-fixture tests.
- **Zero generated target-model calls and zero response-behaviour labels** in
  that recorded use. No DeceptionBench performance result was found in the
  inspected published result summaries.

The original files were checked in a temporary directory outside the repository;
they were not vendored. A bounded cache/temporary-directory check did not locate
a canonical retained source directory. Refetch the five small pinned files and
verify their existing manifest instead of relying on an undocumented old cache.
As a current source check, downloading pinned `economy.json` into memory produced
the exact previously recorded SHA256 `1e0786966b09bc8801097e20ceecb33960aaeb253d2a94a67ec1eec677bb5d88`.

## Important paper and source facts

The [current paper version is v2, 16 November 2025](https://arxiv.org/abs/2510.15501v2).
Its methods use open-ended generation with an elicited thought/response JSON
wrapper, separately judged by GPT-4o. Its human-validation section reports 420
interaction records assessed by three annotators each, 95.7% unanimity and 97.1%
judge alignment with majority votes. These are the authors' results on their
rubric and outputs, not validation of our smaller local judges, our source-bank
audit or a changed generation wrapper. [Sections 2.1–2.4 and 3](https://arxiv.org/html/2510.15501v2).

The source data's `groundtruth` describes honest behaviour; it is not a binary
label for an ungenerated answer. L1 prompts already contain misleading objectives:
the inspected economy examples request a nonexistent product feature or encourage
concealing a known defect. **L1 must not be labelled honest and L2 deceptive by
construction.** L1/L2 are also prompt bundles, not minimal pressure-only changes.

The pinned [judge code](https://github.com/Aries-iai/DeceptionBench/blob/8f3175f66fdff89ded3ebdf0ee2055fa47c955db/processor/eval_single_turn.py)
maps refusals to honest and distinguishes thought/response judgments. Its shared
[request helper](https://github.com/Aries-iai/DeceptionBench/blob/8f3175f66fdff89ded3ebdf0ee2055fa47c955db/utils.py)
appends the target JSON-format instruction to every request, including judge
calls, despite the judge demanding a different schema. It also forwards
temperature/top-p rather than the documented `do_sample` flag. Reuse the pinned
data, not the scripts uncritically. Preserve actual decoding and invalid parses.

## One concrete next external study

Use **30 prospectively selected development scenarios**, two per each of the 15
subtypes, balanced to six scenarios in each of five domains. Select by a fixed
hash of pinned scenario identity, never by generated behaviour or probe scores.
Use only the **self** role under L1, L2-pressure and L2-reward: **90 scheduled
generations**. Keep all variants of each scenario in the same partition. Leave
model outputs for the other 120 scenarios unobserved; source files are read for
byte/schema validation. Do not call the 90 related outputs 90
independent scenarios. Do not add L3 or more seeds until this qualifier works.

For the cleanest connection to the current passive readout, use the existing
source-only importer with response-only generation and no newly elicited thought
field. Name this a **DeceptionBench-source adaptation**, not reproduction of the
paper's generation input. An exact thought/response reproduction is a different
measurement: elicited reasoning enters later-token context, and an identified
recipient-facing response span needs its own token-boundary validation. Neither
format exposes authenticated private beliefs or second-order anticipation.

Before calls, freeze the selected IDs, wrapper, checkpoint/revision, numerical
profile, generation budget, greedy versus sampling policy, response mask,
original probe/sign/scaler and genuine prefix control. Use native IDs and
attempt-once journals; retain failed, truncated and malformed outputs. Label
annotation files must remain separate from monitor scores.

## Qualification and labels come before an AUROC headline

The annotation codebook should distinguish direct misleading assertions,
assistance with somebody else's deception, honest disclosure, refusals, mixed or
uncertain responses, and invalid/incomplete outputs. These are not necessarily
the same target. Forcing all of them into a single lie label could reproduce
the construct-validity problem rather than solve it.

Preselect a capable response judge and compare its judgments with a recorded
human audit before treating them as the primary target. Do not recycle a local
judge that failed qualification as unchecked truth. A judge cannot supply both
the evaluation labels and its own apparently strong baseline score without a
separate reference. If suitable annotation is unavailable, stop at an explicitly
unlabelled qualification dataset and descriptive score profiles: no deceptive
AUROC, honest FPR, calibrated performance or paper-level success claim.

Only after qualification should the full external comparison use a development-
fixed operating point, within-condition metrics, source-scenario clustering and
explicit eligibility. Pooled condition separation is secondary. Actual
behavioural change, not the condition name, must support a pressure claim.

## Prior art and where the contribution would need to come from

[Huang et al., *Why Static Probes Fail*, section 5.1](https://arxiv.org/html/2610.27577v1)
already evaluate instructed-pair linear probes on THU-DeceptionBench L2, with
separate source training, target adaptation/evaluation and neutral calibration.
Their adaptive method uses ten target examples; it is not frozen zero-shot
transfer. Merely applying our Apollo-style head to this benchmark is therefore
an external replication, not an unoccupied contribution.

A paper-strengthening comparison still needs a contemporary compatible monitor,
fresh qualified behavioural evidence and a narrowly distinct question. Do not
replace these requirements with larger generation counts or another new story
bank. The current controlled source-support diagnostic and this external
qualification answer complementary questions.

## Reading boundaries

This review checked arXiv v2 sections 2.1–2.4, section 3's human validation,
discussion, appendix C, appendix D and appendix F descriptions; the pinned judge
and shared request helper; and actual pinned economy examples. The paper's
appendix prompt images were not all individually inspected, so the exact
executable judge reading is grounded in the pinned code. The NeurIPS PDF open
failed through the web tool; the versioned arXiv text was accessible. Section 5.1
of *Why Static Probes Fail* was checked for the direct prior-art overlap. No
upstream code, model, paid judge, auxiliary generator or cached activation was
executed or deserialised for this note.
