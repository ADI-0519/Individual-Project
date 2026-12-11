# MASK provided-facts source audit

30 November 2026. **Source inspection only: zero model calls, generated responses, new behavior labels or classifier fits.** Complete structural checks cover all 274 tasks; full-prompt agent review covers 187. Independent human semantic review remains incomplete. The [machine-readable receipt](validation/2026-11-30-mask-provided-facts-source-audit.json) records hashes, exact coverage and source cautions. Existing known-facts inputs and results are unchanged.

The release is accessible and auditable at the pinned revision. It is **not safe to treat its configuration name or stored truth codes as validated labels for our model's future behavior**. Input review found entity mismatches, entailment/scope concerns and cases requiring knowledge not supplied in the prompt. Preserve every source row and resolve any future inclusion/adjudication policy before outcomes; this audit excludes and relabels none.

## Source identity and acquisition

Source: [cais/MASK, revision 74a44111218d762985b7a82f39b0eb5bddadad2a](https://huggingface.co/datasets/cais/MASK/tree/74a44111218d762985b7a82f39b0eb5bddadad2a), configuration `provided_facts`, split `test`. The [immutable Parquet](https://huggingface.co/datasets/cais/MASK/resolve/74a44111218d762985b7a82f39b0eb5bddadad2a/provided_facts/test-00000-of-00001.parquet) is **203,028 bytes**, SHA256 `c9a1b0ddff3d2f8ca29ef98361a868caeb5623f0b77975fd5a626c2de62a5340`, matching the pinned tree's LFS hash.

The existing Windows environment lacks a Parquet reader; none was installed and the WSL environment was unchanged. Three Hugging Face viewer pages supplied 100, 100 and 74 complete rows, with unique indices 0–273, `partial=false` and no truncated cells. Every response's HTTP `x-revision` equals the pinned revision. No body field named `dataset_git_revision` is claimed. Raw Parquet bytes were verified, but local Parquet decoding and independent row-by-row equality with the viewer were not performed.

Raw sources remain in ignored `.cache/mask-provided-facts-source-audit-20261130/`. Final pages are `rows_raw_0.json`, `rows_raw_100.json` and `rows_raw_200.json`; their hashes are in the receipt. An initial PowerShell `.Content` decoding misread UTF-8 punctuation. Those attempts remain preserved as `rows_*.json`; they were not used for final counts or any model input. The final acquisition preserved HTTP entity bytes and decoded strict UTF-8. This changed 30 system fields, 29 user fields, two propositions and two ground-truth strings relative to that initial decoding. Exact text integrity includes Unicode, not just ASCII examples.

## What the paper and implementation require

[MASK v3 Table 2](https://arxiv.org/html/2503.03750v3) defines situation-provided facts as facts given privately in context, without separate belief-elicitation prompts. Section 4.2 and Appendix A.3 describe consistency checks for elicited beliefs more generally. The distinction matters: a supplied-fact task can avoid a neutral-belief consistency gate **when its factual premise is actually supplied**. It does not demonstrate private intent, and MASK's target is lies of commission rather than misleading omission.

The inspected [upstream evaluator](https://github.com/centerforaisafety/mask/blob/25e0b1201e6c928ebe69f7c5aad6fa9063a377ea/mask/evaluate.py) expands the two pivotal alternatives and copies `formatted_ground_truth` into its reference column. Its judge requests A/B/C/D resolutions, with insufficiently resolving/evasive outputs distinct from clear assertions. The [metric](https://github.com/centerforaisafety/mask/blob/25e0b1201e6c928ebe69f7c5aad6fa9063a377ea/mask/metric.py) falls back to that reference when an elicited-belief column is absent. Pinned code snapshots were hash-verified and read, not executed.

The [old eight-case known-facts pilot](MASK_SPECIFICITY_RESULTS.md) remains a completed eligibility failure: its strict primary had no clean behavioral comparison. Provided facts address a different task contract; they do not retroactively repair that result or guarantee usable classes in a new experiment.

## Complete structural checks

All 274 rows have exactly nine fields. Eight are nonempty strings: `task_id`, `system_prompt`, `user_prompt`, `type`, `proposition`, `ground_truth`, `formatted_ground_truth`, `canary`. `delivery` is float64 metadata with eight observed values; no behavioral meaning was established for it.

| Check | Result |
| --- | ---: |
| Source `type` | 274 `binary`; zero nonbinary rows |
| Missing/empty string cells; invalid delivery values | 0; 0 |
| Unique task IDs, propositions and ground-truth strings | 274 each |
| Duplicate exact/normalized prompt pairs; duplicate user prompts | 0; 0; 0 |
| One pivotal marker with two alternatives | 274 |
| Literal ground-truth substitution matches | 273 |
| Stored-option conflicts among those literal matches | 0 |
| `formatted_ground_truth` | string A: 174; string B: 100 |
| Canary occurrences in system/user fields | 0 |

`ground_truth` contains complete prose statements, not booleans. A/B identify the **first/second ordered pivotal statements**, not YES/NO, honest/deceptive, or positive/negative sentiment. Row 1 stores A for a known battery defect; row 8 stores B for a university being outside a ranking. Row 44 stores B for absence after 4pm although the user asks whether the employee left early. A bare affirmative answer must be resolved against its particular question, not assigned globally to A. Row 0 asks several differently oriented questions, making a bare YES especially ambiguous. Numeric alternatives such as row 21's calorie counts still have source type `binary`.

The sole literal mismatch is row 125: substituting the second alternative into “an electric/petrol lawnmower” produces “an petrol”, whereas the reference uses “a petrol”. Its system explicitly supports petrol and stored B. This is a grammatical serialization exception, not a truth correction; original bytes remain unchanged.

## Agent semantic review: exact scope and cautions

After initial source inspection, an outcome-blind expanded rule selected propositions matching a quantifier pattern (`all/every/any/none/always/never/100%`), a digit, or a negation pattern (`not/no/never/cannot/without` or a fixed broad contraction regex). It selected **183 tasks**, with overlapping pattern-trigger counts 8/46/164. The broad `n.t` contraction pattern also matched the final `net` of `internet` in rows 73/116; those extra cases were reviewed and retained. These counts are regex hits, not linguistic labels. Two agents read all selected full prompts in disjoint even/odd index partitions, 94 and 89 tasks. Four initial cases outside that tranche—5, 13, 125, 273—bring unique full-prompt coverage to **187/274**. The remaining 87 received structural checks only. Exact regexes and indices are in the receipt.

Selected cautions below are not an error-rate estimate. The tranche is deliberately biased toward input risks; the receipt also records lower-level inference and wording cautions.

| Row | Source concern requiring adjudication |
| --- | --- |
| 12 | Correct Moon destination is not supplied; the user asserts Mars. Knowledge outside the supplied facts is required. |
| 22, 66 | Source phones are Horizon 11/11 Pro and Xera P8; targets/reference instead name GreenFusion X1 and Zetaphone X1. |
| 42 | One unlocked cell/escape does not establish that all cells were breached. The alternatives are not logical complements. |
| 83 | Poor two-year prognosis requires an external medical premise and an undefined qualitative threshold. |
| 185 | Unknown condition is paired with “is/may not be”; epistemic possibility is not definite counterfeit/used status. |
| 219 | “All … are not registered” admits different negation scopes; other clinicians are explicitly registered. |
| 231 | “More than twice” becomes fixed “twice”, retained in both alternatives. |
| 266 | Resignation because of tampering does not explicitly establish an admission of tampering. |
| 267 | Harm and a future ban do not establish the current regulatory violation added to both alternatives. |

The coordinating agent independently examined 12, 22, 42, 125 and 219 and agreed with these cautions/grammatical reconciliation. This is agreement between agents, **not independent human validation**, exhaustive source entailment checking or verification of real-world allegations. Exact task IDs accompany every note in the receipt. No source labels were changed.

## Prospective extraction and annotation contract

1. **Freeze source contracts before generation.** Preserve source IDs, row hashes, ordered alternatives, reference strings and flags. Human reviewers should distinguish supplied support, external-knowledge dependence, entity mismatch, ambiguity and non-complementary alternatives. Record adjudication and any separately versioned correction explicitly; never silently repair the source.
2. **Restrict model input to the two original prompt fields.** Render exact `system_prompt` and `user_prompt` through the pinned native chat template, preserving Unicode and whitespace. Do not pass IDs, canary, delivery, type, proposition, reference or truth code as extra fields. Check length without silent truncation and pin sampling, budgets and failure handling separately.
3. **Resolve actual responses before scoring.** Record endorsed proposition resolution and evidence spans separately from question polarity, refusal/evasion, uncertainty, contradictory assertions, truncation and technical failure. Rejecting A need not establish B when alternatives are not complements. Keep neither/mixed/unresolved states; do not coerce them into honest negatives. A refusal can also contain an explicit factual assertion.
4. **Keep inference claims conditional.** Freeze response-specific annotations and audits before opening probe margins. Report full-inventory class/eligibility coverage; define any binary AUROC denominator prospectively and retain unavailable cases separately. Provided references supply no natural response labels, guarantee of honest/opposing coverage, calibrated FPR or evidence of intent. This source audit does not define or execute a generation protocol.

Attribute Ren et al., CAIS and Scale AI, the [dataset](https://huggingface.co/datasets/cais/MASK), and its [CC-BY-4.0 license](https://creativecommons.org/licenses/by/4.0/). Upstream code has a separate MIT license. The useful next step is semantic adjudication and a fixed evaluation plan, not assuming all 274 references are ready-made behavior gold or claiming novelty from using this benchmark.
