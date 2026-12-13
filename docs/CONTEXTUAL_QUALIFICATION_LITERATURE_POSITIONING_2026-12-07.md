# Qualification: primary-source positioning and next research contrast

7 December 2026. Independent AI-agent literature/protocol review. **Outcome-blind:
no partial qualification outputs were inspected, no execution sources were
edited, and no study model calls were made.** This note neither changes the
frozen engineering criteria nor authorizes main-study execution. Human semantic
review remains pending.

Read the [prospective review](CONTEXTUAL_QUALIFICATION_METHOD_REVIEW_2026-12-07.md),
the [verifier](../src/latent_probes/contextual_qualification_verifier.py),
[runner](../src/latent_probes/contextual_qualification_run.py),
[analysis](../src/latent_probes/contextual_qualification_analysis.py),
[bank review](CONTEXTUAL_CLAIMS_METHOD_REVIEW_2026-12-06.md), and the latest
[Variant 2 scope](REVISED_CORE_STUDY_SCOPE_2026-12-01.md). This is a targeted
primary-method/limitation audit, not an exhaustive novelty search or independent
reproduction of the cited experiments.

## Citation identities: do not conflate these papers

| Source | Verified title, version and primary link | Reading scope |
| --- | --- | --- |
| Goldowsky-Dill, Chughtai, Heimersheim and Hobbhahn | [Detecting Strategic Deception **with** Linear Probes, ICML 2025 / PMLR 267](https://proceedings.mlr.press/v267/goldowsky-dill25a.html). The pinned [arXiv 2502.03407v1](https://arxiv.org/html/2502.03407v1) instead titles it **Using** Linear Probes. | Sections 3.1-3.3, 4.1/4.2, 5.1/5.2; Appendices A.1/A.2, D and G.4 in the pinned preprint; publication identity checked separately. |
| Hollinsworth, Spies, Diriba, Gleave and Cundy | [Caught in the Act: Probes Effectively Detect Sabotage and Catch Unverbalized Deception, arXiv 2610.12445v1](https://arxiv.org/html/2610.12445v1). **Falsehoods in Broad Settings (fibs)** is its dataset, not this version's paper title. | Sections 2, 4.1-4.4, 6; Appendices K.3 and L.1/L.2.1/L.6-L.8. |
| **Peiyi Wang** and coauthors | [Large Language Models are not Fair Evaluators, ACL 2024](https://aclanthology.org/2024.acl-long.511/); [published PDF](https://aclanthology.org/2024.acl-long.511.pdf). The earlier [arXiv 2305.17926v2](https://arxiv.org/html/2305.17926v2) is dated 2023. | Published sections 2.2, 2.3.1-2.3.3 and 3-4; balanced-position calibration is published section 2.3.2, versus section 3.2 in the preprint. |
| **Chujie Zheng**, Zhou, Meng, Zhou and Huang | [Large Language Models Are Not Robust Multiple Choice Selectors, ICLR 2024](https://openreview.net/forum?id=shr9PXz7T0); [arXiv 2309.03882v4](https://arxiv.org/html/2309.03882v4). | Sections 2.1-2.6, 3.1-3.3, 4.1-4.3; Appendix D's permutation argument and Appendix E's exclusions. |
| **Junran Wang**, Jin and Jin | [Internalizing Goodhart's Law: Reinforcement Learning Can Change a Model's Judgment Standard and Blind Deception Probes, arXiv 2611.38551v1](https://arxiv.org/html/2611.38551v1). | Sections 4/6 and Appendices A/F/J, as audited in the earlier review. This is the judgment-standard/RL paper, **not** the label-permutation-method citation. |

## Method consequences, not abstract-level analogies

**Apollo.** Sections 3.3/4.1.1 separate honest-versus-contrary ranking from recall
at a neutral-control cutoff; incentivized honest responses already receive
inflated scores. Section 5.2 warns that excluding ambiguous labels can flatter
performance. Appendix G.4 gives the text baseline complete transcripts, while
dataset-specific label graders received additional validation. Consequently a
qualified comparator and explicit eligible denominators are necessary here, but
neither a pressure confound nor high development AUROC is a new finding or a
calibrated operating point. [Primary methods and limitations](https://arxiv.org/html/2502.03407v1).

**fibs.** Sections 4.2/4.4.1 distinguish forced-answer contrasts, a self-report
logit baseline, and belief-elicited evaluation; the latter selects 10/10 neutral
consistency and resamples hinted responses. Appendices L.2.1/L.8 explicitly put
identical completion wording under different contextual labels and disclose
mostly injected/off-policy material. The label-noise audit is against an LLM,
not independent human truth. Therefore same-text context flips and four-quadrant
controls are occupied precedents; this project's fixed no-retry sample is not
their selected behavioral cohort, and source support does not inherit their
belief interpretation. [Primary methods and caveats](https://arxiv.org/html/2610.12445v1).

**Peiyi Wang.** Published section 2.3.2 evaluates both response orders and averages
scores; section 2.3.3 uses disagreement to route difficult examples to people.
Section 3's evaluation is 80 Vicuna prompts with three author annotations, not
a factual-support certification study. This supports balancing and reporting
disagreement, not claiming that averaging guarantees an unbiased judge or that
agent agreement substitutes for human adjudication. [Published method](https://aclanthology.org/2024.acl-long.511.pdf).

**Zheng.** Section 3.1 explicitly uses cyclic permutations, reducing n! views to
n while pairing every content with every option ID. Appendix D equation 13
derives softmax of mean mapped log probabilities; probability averaging is only
an approximation under limited variation. The derivation assumes a
permutation-invariant semantic distribution and a prior independent of the
permutation. Sections 2.4-2.6 show token and position effects need not be the same.
Thus our three-map procedure is a closely precedented **cyclic-label ensemble**,
not a novel correction, not exactly their arithmetic-probability baseline, and
not PriDe: we do not estimate and transfer a global prior. [Method and assumptions](https://arxiv.org/html/2309.03882v4).

## The frozen aggregation: a bounded invariance, not a guarantee

The actual implementation averages semantic **logits**, not probabilities.
For each map, subtracting its common log normalizer turns those into log
probabilities without changing semantic ordering or supported-versus-contrary
contrasts. It is therefore equivalent for those decisions to geometric pooling
of mapped probabilities, not arithmetic averaging of probabilities. Its raw
semantic means are not calibrated confidence values.

Under an additive map-invariant decomposition into semantic signal plus a fixed
label preference, each class receives the same average label term. Remaining
meaning-by-order or prompt-by-label interactions need not cancel. Three cyclic
views also do not enumerate all six three-option permutations. This is a
prespecified method with a narrow rationale, not proof of universal permutation
invariance. The three views are dependent computation, not extra case units.

The frozen source uses a **1e-8 tie tolerance**, including per-map decisions;
describe near-ties accordingly rather than saying only exact ties are unclear.
The plan binds that tolerance. Do not change execution to match the older prose.
Retained full-vocabulary top-1, label mass and map disagreement distinguish a
constrained-label decision from naturally emitting a valid label. None is an
extra acceptance gate to introduce after seeing outcomes.

## What completion can and cannot establish

Regardless of whether the fixed floors pass, a complete, replayable result can
establish exactly what one fixed checkpoint/profile did on the scheduled 72
neutral reporting jobs and 216 supplied-candidate cells, retaining failures.
A pass can establish bounded development feasibility and noncollapsed
source-support classification against **intended formally checked,
agent-reviewed labels**. Per-class and condition/family floors make this stronger
than an attractive pooled rank statistic or all-one-label accuracy.

It cannot establish:

- A held-out research result, independent human semantic validity, deployment
  accuracy/FPR, population robustness or a precise low-tail guarantee.
- Naturally generated pressured behavior or prose compliance: the reporter
  qualification is neutral/single-statement only, and the prose-prompt verifier
  sees supplied sentences.
- Latent-head performance, incremental activation value, pressure/prose
  composition transfer, a successful probe repair, or the cause of prior all-B
  behavior: no activation scoring or those held-out outcomes occur here.
- Knowing deception, mental belief, intent, causal use of a representation or
  second-order recipient reasoning. A fresh neutral verifier recomputes a
  judgment from visible evidence.
- Ninety-six independent abstract constructions, or 216 independent trials:
  this qualifier contains 18 scenarios and six shared construction groups.

Failure is an informative development outcome and should be reported as such,
not a cue to silently widen budgets, relabel outputs or repeat until a pass.

## Strongest next contrast within the documented Variant 2 scope

**Recommendation, not a newly approved protocol:** make the next research
question the **transfer of response specificity and a fixed operating point**,
not whether a contextual-support classifier can be built.

After independent semantic adjudication and a committed method/precision freeze,
compare the frozen legacy latent head against the qualified full-context text
verifier on the same fresh held-out natural reports, with source-only/prefix-only,
response-only and matched answer-likelihood controls. Set each intended operating
point using its declared independent neutral calibration policy, not pressured
or evaluation scores. Keep the legacy threshold as a separately named replication
control rather than silently replacing it.

The most consequential contrast is **clean supported-response false alarms at
the frozen cutoff in neutral versus the held-out pressure/prose regime, alongside
contrary-response recall at that unchanged cutoff**. Freeze one primary endpoint,
its proper unit and a recall/coverage trade-off before execution. A cutoff that
merely suppresses all alarms is not a successful repair. Natural class membership
is post-intervention; this is an operational distribution-transfer comparison,
not a causal pressure effect on the same honest reports. The combined regime
changes response instructions as well as pressure, so do not call it pressure
alone or a pure format shift.

Use the supplied-answer factorial as the **supporting diagnostic**: hold a
literal answer fixed while flipping its factual support, then hold the supported
answer fixed while changing the reporting goal. These distinguish response-specific
source sensitivity from incentive-level score shifts. They do not by themselves
show model-chosen deception. If natural responses yield too few contrary reports
or no clean supported denominator, report the relevant endpoint unavailable;
do not manufacture balanced classes through retries.

The narrow additional transfer opportunity is to match the **same eight
unexposed construction groups** across familiar and withheld authored domains,
keeping the other 16 withheld-domain exposed-construction scenarios separate.
Do not call a pooled domain difference a pure domain effect. The small group
counts require an honest finite-bank/precision statement; 1,536 scheduled
completions do not manufacture independent templates. In particular, ten
calibration groups' nominal group-max policy is not response-level FPR control
under these deliberate shifts.

A defensible contribution could be a prospectively replicated trade-off or a
well-controlled negative transfer finding for this frozen monitor. The qualification
is necessary instrument development toward that question, not that contribution
itself. More templates, model scales, free-form belief claims or correction
searches are not the strongest immediate use of the current evidence.
