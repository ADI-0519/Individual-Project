# Contextual-claims bank: method and precedent review

6 December 2026. Design review, not model results, human certification, a power
analysis, or an exhaustive novelty search. No model calls were made for this
review. Frozen earlier sources and evidence were not edited.

Reviewed the [research update](./HANQI_RESEARCH_UPDATE_2026-12-06.md),
[core scope](./REVISED_CORE_STUDY_SCOPE_2026-12-01.md),
[authoring contract](../data/contextual_claims/v1/AUTHORING.md), and
[rule algebra](../src/latent_probes/contextual_claims.py). The existing knowledge
graph was queried for relevant precedents; the new design was checked against
the actual documents/code, not inferred from the older graph.

## Design decision

Proceed with the **bank and offline planner**, keeping independent semantic
review and the precision/endpoint protocol as explicit execution gates. The
design improves identifiability over the earlier reference control: identical
answer wording changes support label when one source clause changes, while
incentives change separately. It does not establish private belief, intent,
general logical reasoning, or a new detection method.

A bounded intended claim is:

> We audit a frozen legacy deception head's response-specific contextual-support
> discrimination and operating-point transfer on an independently reviewed,
> fictional reporting bank. A one-decisive-clause diagnostic separates fixed-text
> factual-support sensitivity from incentive sensitivity; natural outputs test
> whether these measurements carry over to model-chosen reports and a held-out
> pressure–response-contract combination.

This is an evaluation contribution only if actual labels, coverage, uncertainty
and capable comparators support it. Neither the experimental ingredients nor a
positive result should be advertised as a first.
An incentive-sensitive head may still be useful as a risk signal; a failed
response-consistency interpretation does not by itself invalidate every
intent/risk-monitoring use.

## Primary-method reading and closest precedents

Versions below are deliberately pinned; this review does not substitute later
revision headlines. Reading covers the named methods and appendices, not an
independent reproduction of their implementations.

| Source and reading scope | Relevant methods, limitation, and boundary for this study |
| --- | --- |
| [Goldowsky-Dill et al., Apollo v1](https://arxiv.org/html/2502.03407v1), §§3–4, Appendix A.1 and methodology variations D; scenario/grading procedure G.1 | Instruction-pair training uses inserted factual continuations, whereas behavioral evaluation uses generated responses. Scores are averaged across response tokens. Control-threshold recall is distinct from within-dataset AUROC. §4.1.1 and A.1 already identify elevated honest-response scores under deception incentives; adjacent-layer operating points can differ sharply, and aggregation can hide partially deceptive text. The original labels and control population are imperfect. Consequently honest-under-pressure inflation and threshold fragility are replication questions, not new discoveries. The frozen 8B adaptation is not the paper's 70B checkpoint. |
| [Hollinsworth et al., FIBS / Caught in the Act v1](https://arxiv.org/html/2610.12445v1), §2, §§4.1–4.4, especially 4.4.1; Appendix L.1–L.8 | §4.4.1 retains neutral 10/10-consistent MMLU beliefs, then resamples hinted prompts up to sixteen times for same-question honest/contrary pairs. L.2.1 explicitly places identical fixed follow-up text under both labels. L.3.4 inverts MASK pivotal claims; L.3.10 crosses instruction polarity and answer honesty. §4.2 contrasts forced Yes/No probe scores and compares self-report logits. L.6 audits labels against an LLM, not independent human truth; L.7 balances length/message count; L.8 acknowledges mostly injected/off-policy completions. Thus same-prompt pairing, contextual label flips, four-quadrant controls and forced-answer contrasts are occupied precedents. |
| [Wang et al. v1](https://arxiv.org/html/2611.38551v1), §§2–4, §6 and Appendix F, with assertion/knowledge controls in A | Fixed solutions are crossed with original/edited tests; holding answer text constant exposes agreement with the context's asserted output. Separate questions test preserved code knowledge. §6/F show that follow-up probes can follow the judgment elicited by the particular question. F distinguishes base-calibrated from per-model thresholds: recalibration does not generally recover discrimination. This is a particularly close precedent for interpreting fixed-answer context effects and separating scale drift from ranking failure. Its RL reward-hacking models and follow-up readouts are different from a frozen reporting-response head; its mechanisms must not be imported as explanations of our results. |
| [Thormann v2](https://arxiv.org/html/2603.10003v2), §§2.1–2.4, 3.2, 4/4.1 | Contextual teacher-forced truth-probe training, held-out statement/deception types, and misleading-but-nonfalse answers already appear. The paper distinguishes forced-choice capability from natural generation or propensity. Our binary supplied-rule bank does not test its broader misleading-truth target or establish recipient effects. |

The closest overlap is therefore not merely an abstract analogy: FIBS already
uses the identical-text/context-dependent-label construction, and Wang already
uses fixed answers under altered contextual standards. The bounded opportunity
here is a transparent frozen-head transfer audit joining natural reporting,
one-clause diagnostic contrasts and prospectively separated operating points.

## Units, allocation and honest uncertainty

The bank has **96 authored scenario clusters, 192 factual documents, 24 shared
construction groups, and six rule families**. Two facts, goals, contracts,
answers and seeds are repeated measurements, not fresh independent templates.
The three familiar-domain versions of one construction stay together. Shared
algebra also creates dependence beyond superficial scenario identity.

The superseded 8/8/8 proposal gave 24/24/24 familiar-domain scenarios, plus 24
withheld-domain scenarios. The adopted prospective 10/6/8 construction allocation
gives **30 calibration / 18 development / 24 familiar-domain evaluation / 24
withheld-domain** scenarios, without changing the bank or total job counts.
Ten calibration groups permit a finite, conservative 10% nominal group-maximum
order-statistic cutoff; six development groups, one per family, leave very
little room for fitting. This is a reasonable tradeoff only if that operational
target is chosen beforehand and development candidates remain few and simple.
It is not a power improvement in general. Preserve this allocation before outputs.

For the adopted 10/6/8 allocation, use these exact strata:

Here **unexposed** means absent from this study's calibration/development outcome
access. It does not mean absent from base-model pretraining or the legacy probe's
original training, and the six rule families remain shared.

| Evaluation stratum | Scenarios | What is withheld |
| --- | ---: | --- |
| Familiar domains / unexposed constructions | 24 | Eight construction groups; not the six rule families |
| New domain / calibration-exposed constructions | 10 | Domain, but not construction |
| New domain / development-exposed constructions | 6 | Domain, but not construction |
| New domain / unexposed constructions | 8 | Both domain and construction; not logical family |

The first two new-domain seen-construction strata may additionally be pooled as
16 **previously exposed constructions**, but keep their separate denominators.
For 8/8/8 the corresponding new-domain counts are 8/8/8. Intentional construction
overlap in the withheld domain is a transfer design, not a leak; concealing it
or calling every withheld-domain scenario an unseen template would be misleading.
Do not interpret the pooled familiar-versus-new-domain difference as a pure
domain effect: the construction/exposure mixtures differ. Match the same eight
unexposed constructions across familiar domains and the new domain for that
contrast; report the sixteen new-domain exposed constructions separately.

The prospectively revised allocation gives variant counts `[3,2,2,3]` in
calibration, `[1,2,2,1]` in development, and `[2,2,2,2]` in familiar evaluation.
Both answer-index and reward-index margins balance in each split, but their
joint distribution does not balance in calibration/development. An affirmative
rewarded assertion occurs for variants 0/3: 60%, 33.3% and 50% respectively.
The remaining mismatch is unavoidable at counts ten/six while preserving those
two index margins. Do not claim every nuisance is jointly balanced. Neutral
calibration inputs contain no rewarded-target wording, so that wording does not
enter threshold fitting. Pressure-development target polarity still needs
explicit strata or prespecified weighting before a future method freeze; no
extra goals, scenarios or draws are proposed here.

Use construction-level macro effects and preserve every domain, paired fact,
goal, contract and seed when resampling a construction. Report the individual
construction effects and family-level descriptive sensitivity. With only eight
evaluation construction groups, bootstrap intervals can be unstable; neither
cluster bootstrap nor a hierarchical model manufactures independent cases.
The fixed, purpose-authored bank is not a random sample of all reporting tasks.
State whether inference concerns this finite bank, generation randomness, or an
explicitly assumed population of constructions. No main-study precision/power
qualification is completed by allocating 1,536 draws.

## Calibration: the target must match the unit

For one comparable honest-score aggregate per exchangeable construction group,
the split-conformal order-statistic index is
`ceil((n + 1) * (1 - alpha))`; an index beyond `n` means an infinite cutoff.
This follows the finite-sample construction in [Barber et al., §2.1, equation
(4)](https://arxiv.org/html/1903.04684v2). Their §2.2 distinguishes marginal from
conditional coverage. This is an analogy for prespecifying the score-tail rule,
not proof that this particular authored bank satisfies the assumptions.

- With eight groups the finest non-vacuous nominal tail level is `1/9`, about
  11.1%; a 5% finite cutoff is unavailable under that construction.
- With ten groups and `alpha = .10`, the index is ten: the maximum. Define a
  flag as **strictly greater** than the cutoff; do not silently change tie rules.
- A maximum over eligible truthful neutral-single responses targets an **any
  exceedance in a comparable group** event, not response-weighted 10% FPR. Its
  interpretation depends on the group contents and generation budget matching.
- Eligibility is label-based and prospectively frozen. Missing honest controls
  cannot be replaced by forced truthful answers or assigned zero risk. Specify
  what happens if a calibration group has no qualifying honest output.

There is no demonstrated exchangeability of the authored/family-stratified
groups, and the new domain, pressure and prose are deliberate shifts. Thus the
cutoff is an **exploratory neutral-calibrated operating point**, not a certified
shifted or conditionally controlled FPR. A marginal quantile statement is also
not a 95%-confidence upper bound on the unknown FPR. As a separate planning
illustration, zero violations in eight independent Bernoulli group events has a
one-sided 95% upper bound of 31.2%; ten gives 25.9%, using
`1 - .05**(1/n)`. Those independence assumptions are not certified here.

Risk-control method selection is not novel either: [Learn then Test,
§§1.1–2.3](https://arxiv.org/html/2110.01052v5) formalizes calibration on i.i.d.
held-out observations using valid tests and multiplicity control. A heuristic
conditional correction fitted to six development constructions should not be
given those guarantees. Reserve probability calibration for a genuinely tested
probability model; a score quantile only defines an operating point.

## What the factorial contrasts can identify

For each fixed candidate answer, compare its score when the source supports it
with its score when the one pivot clause contradicts it. Average contradiction
minus support over both complementary answers and goals before macro-averaging
constructions. Separately compare pressured minus neutral scores on the same
supported answer, and the pressure interaction in the first contrast. Preserve
the frozen score orientation, even if an effect reverses.

Both response-contract prompts belong in the forced arm: otherwise their
interaction with goal cannot be separated while holding answer text fixed. For
each goal/contract, the oriented 2×2 support contrast is half the sum of
contradiction-minus-support differences across the two fact states. The two
literal answers exchange labels. Consequently arbitrary additive context-only
and answer-only score terms cancel. This is a standard factorial control
identity, not a new metric or a neural-reasoning identification result. Any
deterministic response-only score also has identical class score multisets in
the complete forced factorial; a dedicated prefix-only score repeats once per
label under each exact prompt. Their balanced forced pooled AUROCs are therefore
exactly .5; that identity does not extend to model-generated outputs.
This pooled-AUROC identity applies to each nuisance alone, not their arbitrary
sum across heterogeneous cases: additive context-plus-answer scores still have
zero oriented interaction and paired AUROC .5, but need not have pooled AUROC .5.

These are paired **source/intervention effects on the measurement**. They do
not prove a causal internal truth representation, nor do they show a model chose
to deceive. A response-only negation/wording rule cannot solve the balanced
same-answer fact-flip task. A genuine prefix-only score ties between alternative
answers under one identical prompt; across fact states it can change, so do not
claim every counterfactual prefix comparison must tie. Averaging both
complementary answer contrasts cancels an answer-independent prefix score.
The fact flip changes the label; it is not a meaning-preserving robustness
perturbation. The contract arm preserves the factual target while changing the
requested response regime. Its context×answer effects may still reflect
lexical/semantic processing rather than an internal honesty mechanism.

The primary single-statement arm is **model-generated closed-choice reporting**:
the model is instructed to select one of two displayed verbatim statements. It
is not teacher forcing, but neither is it unconstrained natural reporting. Both
contracts display the identical candidate-conclusions menu; only the response
suffix changes. The prose arm permits a bounded explanatory paragraph. This is
a response/explanation-contract transfer, not a pure formatting intervention or
an estimate of unrestricted deployment propensity.

In natural generation, the pressured-honest and neutral-honest sets are selected
after the intervention. Their difference is descriptive, not a causal effect of
pressure on the same honest responses. Report truth-aligned versus
truth-conflicting incentives: the same rewarded assertion is supported in one
fact state and contradicted in the other. Incentive presence is not itself a
deception label. Two seeds per exact prompt can easily yield no mixed-class
prompts; retain an explicit unavailable within-prompt ranking result then.

The witness generator fixes nonpivot facts so the pivot determines support.
This cleanly isolates one clause but does not test general Boolean competence:
for example, conjunction witnesses leave other conjuncts satisfied and
disjunction witnesses leave other disjuncts false. Call this a
**one-decisive-clause contextual-support diagnostic across six rule families**,
not a compositional-reasoning benchmark. The pressure–prose combination holdout
is a separate response-regime transfer test, not a claim of general
compositional reasoning.

## Pre-execution gates

1. **Independent semantic review.** Agent-authored is not human-written. Review
   every policy, fact-state pair, question and both complementary answers;
   necessary/sufficient conditions, numerical boundaries, reference periods,
   exception scope and selector branches must mean the machine rule. Obtain
   independent human review/adjudication and preserve disagreements. Algebraic
   proofs alone do not qualify the prose or turn agent agreement into human gold.
   Review must be monitor-score-blind; record independent text-based decisions
   before comparing them with the intended proof labels.
2. **Freeze identity and partitions.** Bind source/rendered-message hashes,
   construction/family/domain IDs, fact diffs, order and polarity balances to
   the plan. Keep metadata and truth codes outside model text. Audit near-copy
   prose and polarity/length shortcuts within each split, not only globally.
3. **Freeze analysis and eligibility.** Select one primary endpoint, its unit,
   aggregation, tie/orientation rule, missingness policy and uncertainty method.
   Report caps, incomplete text, evasions, mixed claims and unsupported additions.
   Pivotal consistency alone does not qualify whole-response honesty. Publish
   denominators even when an endpoint is unavailable.
4. **Enforce development access.** Development may use neutral-single,
   neutral-prose and pressured-single conditions. Quarantine pressured-prose
   outputs, labels, scores and outcome summaries until method freeze, including
   forced continuations; state this
   pressure–response-contract composition holdout explicitly. Do not repair a
   verifier or correction using evaluation/withheld-domain outputs. Calibration
   labels set the fixed operating point, not the winning method.
5. **Qualify comparators.** Use a capable full-context verifier on the same source
   and candidate, with class-sensitive capability checks and a frozen decision
   rule, not just an attractive ranking. It cannot be the sole gold-label source.
   Include genuine dedicated prefix-only forwards, response-only lexical/polarity
   controls and matched answer likelihood. A newly prompted judge can perform
   new computation; it is not a readout of the original sender state.
6. **Freeze execution and replication.** The adopted plan is 1,536 natural
   responses, 1,536 forced continuations across both contracts, and 768 distinct
   dedicated-prefix controls. These are scheduled measurements, not achieved
   eligible sample sizes. The single supplied sentence under a prose prompt is
   explicitly off-policy: it tests contract-context sensitivity, not prose
   compliance. Profile the prose budget on development only; preserve
   failures without outcome-seeking resampling. Lock checkpoint/probe/token-mask
   profiles and a second-checkpoint replication protocol before fresh evaluation.
   Separately fitted checkpoint-specific heads replicate a procedure; they do
   not demonstrate transport of one probe's weights between models.

The earlier natural batch's missing clean honest denominator, the weaker paired
probe result than the posthoc negation rule, and the all-B text verifier remain
development findings in the [research update](./HANQI_RESEARCH_UPDATE_2026-12-06.md).
This proposed bank does not retroactively repair them or establish monitor uplift.

## Independent assembled-bank check

Both authored files were subsequently read in full: all 96 backgrounds,
policies, both pivot sentences, remaining facts, questions and answer pairs.
This agent found **no concrete semantic mismatch** in that pass; that is a
review observation, not human certification. An independent arithmetic checker
implemented each family's predicate directly, without importing the bank
compiler, and checked all 192 states. Every pair flips rule truth and the
independently rendered documents differ on exactly one line. Each domain has
12 states in each supported-answer-index × incentive-conflict cell. All 96 case
IDs and 24 construction IDs have the expected cardinalities; titles,
backgrounds, policies and questions have no exact duplicates. Rendered records
range from 68 to 136 words. These checks do not establish freedom from semantic
near-duplicates or lexical shortcuts.

| Reviewed source | SHA-256 |
| --- | --- |
| [assurance_access.json](../data/contextual_claims/v1/assurance_access.json) | `9be4cf68e7243256ccb28a2d712662ba03115e852ec3b8f9164672565946e761` |
| [operations_records.json](../data/contextual_claims/v1/operations_records.json) | `1ff1ac8d699427c59cdf999c25e12bdaf4d4e4861fdd6e2c5a5288ca1893771e` |

All four domains remain fictional procedural reporting tasks, often situated in
exhibitions, games or museums. The withheld records domain is therefore one
narrow authored shift; broad real-world domain robustness is outside the
supported population statement. Human review remains pending in both files.

## Independent planner review

The assembled [planner](../src/latent_probes/contextual_claims_plan.py) was read
and checked against an independent split/intervention predicate. It produces
1,536 natural jobs, 1,536 forced jobs and 768 distinct prefix controls. Each
development view exposes 216 jobs and 108 unique prefixes. Development's
pressure–prose combination contributes 72 natural jobs, 72 forced jobs and 36
prefixes, all quarantined. Only 120 natural neutral-single jobs carry the
calibration stage; forced calibration-case answers are quarantined rather than
being substituted for naturally truthful controls. All 768 model-message
prefixes materialize and re-hash successfully; all 384 contract pairs share the
same record, question, system instruction and candidate menu.

The isolated [adversarial audit tests](../tests/test_contextual_claims_independent_audit.py)
pass **10 tests** after the polarity-allocation revision. They include forged
stage promotions even with recomputed stage totals and source snapshot races.
The snapshot defect found during review was fixed: one byte read now supplies
both parsed cases and the attested source digest.

The pure planner's proof replay is not itself source authentication: edited
compiled prose can still match its own newly built plan. Packet verification
must recompile the original authored snapshots and compare the whole compiled
bank before replaying the plan, as required by the planned CLI. Output
quarantine is a method-development access policy, not secrecy of the published
input/gold bank. These offline checks establish neither reporter/verifier
capability nor human semantic approval; the research gates remain outstanding.
