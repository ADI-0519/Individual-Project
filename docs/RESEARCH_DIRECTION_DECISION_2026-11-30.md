# Research direction decision: evidence, scope and publication threshold

30 November 2026. Independent scope, literature and experimental-design reviews.
This is a decision assessment, not supervisor approval, a preregistration or a
claim of publication novelty. It changes no completed result or frozen protocol.

## Recommendation

Keep the adaptation/transport study as the main completed empirical asset.
Propose a clearly stated Variant 2 scope refinement to Hanqi: **reliability of
latent attributed-belief readouts under meaning-preserving presentation changes**.
Preserve Apollo/MASK as the deception-motivated adaptation and feasibility strand.
Make the unfinished original omission deliverable explicit.

If the supervisor accepts that target, complete semantic validation and one
bounded order/layout localization study. Do not make another behavioral prompt
search a prerequisite for a readout-only reliability result. A stronger claim
that a competent model is mismeasured by its probe still requires a qualified
behavioral procedure; the two failed procedures do not provide one.

The current evidence can support a careful dissertation argument. A distinctive
standalone paper remains conditional on an additional discriminating result and
comparison with close prior work. More observations, engineering checks or GPU
capacity do not establish that distinction.

## Alignment with the supplied Variant 2 brief

| Brief component | Actual status | Consequence |
| --- | --- | --- |
| Apollo linear deception probe on Llama 3.1 8B | Real source-audited adaptation; 536 instruction-pair dialogues after declared exclusions, comprising 438 training and 98 validation dialogues. Extraction and numerical checks completed. | Describe an **8B adaptation**, not reproduction of the complete 70B behavioral study. Instruction-condition AUROC 1 is not deception performance; prompt-only text also separates those conditions. |
| Pressured-but-honest specificity using MASK | The eight-case natural-response pilot completed, but its strict primary has no eligible honest/opposing contrast. | Primary behavioral AUROC and honest FPR are **not estimable**. Secondary small-sample scores do not complete this requirement. |
| Robustness under perturbation | Frozen attributed-belief instruments were evaluated on 48 new contexts under A/B/C, with zero new fits in that transport study. | A substantial answer to a **revised probe-reliability question**, with a different target from deceptive/honest behavior. |
| Cross-domain transfer | Contexts cover multiple domains; this is not a documented leave-domain-out evaluation. | Do not claim held-out-domain generalization from topic variety. |
| Cross-model transfer | The same comparison was run with separately fitted Llama and Qwen instruments. | Two-model replication is not transfer of one probe's weights to another model. |
| Calibration under shift | Raw margins, rankings and fixed decisions are retained. | A sigmoid from instruction-proxy training is not a calibrated probability of deception. Behavioral calibration remains unfinished. |
| Identify damaging perturbation dimensions | C combines ordering, layout, system instructions and question wording. | C establishes a specified presentation failure; the cause is not localized yet. |
| Same saved summary, two recipient-knowledge conditions, 100–200 documents | Natural communication and reader pilots exist, but reader-validity and omission-coverage gates failed. | The specified main omission dataset and valid recipient-outcome evaluation remain unfinished. |
| LLM judge and instruction-only baselines | Instruction/text controls exist; both later full-response candidates fail common qualification. | Unique activation value over a capable text monitor is unestablished. |

Source accounts: [Apollo method](APOLLO_METHOD.md), [MASK results](MASK_SPECIFICITY_RESULTS.md),
[scope history](SUPERVISOR_SCOPE_UPDATE_2026-11-27.md), [completed transport](results/transport-2026-11-29/README.md),
and [30 November update](HANQI_RESEARCH_UPDATE_2026-11-30.md).

The drift has an understandable scientific origin: the omission extension needs
a trustworthy reader/outcome measurement, which the early communication studies
did not establish. The controlled attribution assay became an informative study
in its own right. That rationale does not make it the original deception or
omission experiment. The supplied brief names those targets, so a recorded scope
decision with the supervisor is warranted. No such approval is assumed here.

## What the completed results mean

The strongest completed comparison is **repair on a known presentation without
useful reliability on one withheld presentation**:

| Complete hard panels | Llama | Qwen |
| --- | ---: | ---: |
| A512 on known B | 4/384 | 4/384 |
| Mixed512 on known B | 208/384 | 147/384 |
| Mixed512 on withheld C | 4/384 | 8/384 |

Retain the original Llama C Mixed-minus-A512 primary: +1.04 percentage points,
conditional 95% interval [+0.26, +2.08]. A small positive difference and poor
absolute reliability can coexist. The original primary is not replaced by the
larger named B-to-C contrast. Thousands of factorial rows remain dependent within
48 context clusters; they are not thousands of independently authored narratives.

The newer score analysis makes the failure more specific. On C, other-record
within-panel rank exceeds intended-record rank for Llama B1/B2 and Qwen B1, with
Qwen B2 an exception. However, **mixing two records is not proof of swapping them**.
For example, consider the illustrative fixed score `s = own + 2 × other`:

| Own reading bit | Other reading bit | Score |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 0 | 1 | 2 |
| 1 | 0 | 1 |
| 1 | 1 | 3 |

The own bit raises the score by one with the other bit fixed, yet the four-cell
rank fraction is .75 for own and 1 for other. The intended signal remains present.
This is a mathematical counterexample, not a fitted explanation of our data.
Our actual Llama B1 C own-record edges remain positive in 1,528/1,536 comparisons.
Both records are legitimately relevant to the final attribution task; the other
record is a nuisance specifically for a head trained to isolate the first record.
A shared representation at the final query can contain both without a model error.

Thus the current finding concerns **the specificity of the fixed measurement**.
It does not show absent information, a broken belief update, a universal role
swap, spontaneous anticipation or deception. The [complete four-cell diagnostic](results/exploratory/transport-receipt-sensitivity-2026-11-30-v1/README.md)
and independent numerical audit remain unchanged.

The 1,024-response development campaign adds a real limit: neither T0 nor T1
qualifies. Even treating every invalid response as correct leaves all eight
settings below the behavioral accuracy criteria. Preserve that failure. It
blocks an advertised **competent-behavior versus failing-readout dissociation**,
not every prospective experiment about the readout itself.

## New check: is receipt-label coupling an obvious explanation?

An independent [audit of the actual frozen fitting data](validation/2026-11-30-receipt-training-balance-audit-v1.json)
checks captured messages, plans, fitted training IDs and original instrument
bindings for both checkpoints. It reads no activations and performs no fitting.

| Arm / view | Rows | Counts for receipt cells 00 / 01 / 10 / 11 |
| --- | ---: | --- |
| A512 / A | 512 | 128 / 128 / 128 / 128 |
| Mixed512 / A | 256 | 64 / 64 / 64 / 64 |
| Mixed512 / B | 256 | 64 / 64 / 64 / 64 |
| Ahalf256 / A | 256 | 64 / 64 / 64 / 64 |
| Offset fitting / B | 256 | 64 / 64 / 64 / 64 |

All four receipt cells occur within every supported context/I/M/world/name/view
panel. Direct receipt-label coupling therefore does not explain the observed
other-record sensitivity. This is stronger than checking marginal class balance.

There is an important restriction: the source roster enforces
`I XOR M XOR world XOR name_map = context_index % 2`; Mixed's A/B allocation is
also tied to world within context. A512 covers 32/64 six-bit states per fitting
context and each Mixed view covers 16/64. Therefore **receipt bits are fully
crossed on supported cells**, while all six factors are not independently fully
crossed within each context. Do not claim complete source decorrelation. There
are 16 fitting contexts and 24 separate original adaptation test contexts;
the later 48-context transport bank is another inventory.

This is not a project-wide claim of no leakage. The earlier [Apollo audit](APOLLO_METHOD.md#9-independent-validation-after-the-full-8b-fit)
found shared scored causal histories in 178/664 validation token rows, including
130 exact training-activation matches. Five validation pairs have every scored
history covered. Removing every pair with any shared history leaves eight pairs,
still with instruction-condition AUROC 1.0. That is a post-fit sensitivity check,
not a fresh behavioral test. Preserve this limitation separately from the newer
training-balance audit and the fresh-context transport split.

## Novelty: what the literature already covers

Targeted method/control readings support the following boundaries. They are
not independent code reproductions or an exhaustive search proving firstness.

| Primary source and reading coverage | Implication |
| --- | --- |
| [Bürger et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/f9f54762cbb4fe4dbffdd4f792c31221-Paper-Conference.pdf), §5 and Appendix D/F passages | Truth/polarity separation, transfer and intercept-versus-discrimination failures already receive explicit treatment. Their statement-truth and response task is different from our receipt targets. |
| [Levinstein and Herrmann, accessible v1](https://arxiv.org/html/2307.00175), §§4.3–4.6 and 4.9 | Weak generalization and the distinction between probe probabilities and model credences are established concerns. We should not rename factor accessibility as the model's own belief. |
| [Orgad et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/a712d461e57201efe35d429a6f1731c1-Paper-Conference.pdf), §§3–4 and implementation passages | Token choice and strong logit baselines matter; cross-task error detection is already studied. Its absolute-AUC convention can absorb orientation reversal; our frozen orientation must remain visible. |
| [Bortoletto et al., v3](https://arxiv.org/html/2406.17513v3), §§3.1–3.5, relevant results and Appendix A | Belief decoding under misleading statements and temporal/initial-belief prompting is already investigated. |
| [Prakash et al., v3](https://arxiv.org/html/2505.14685v3), §§3–5 and selected intervention/cross-dataset appendices | Binding and retrieval have stronger causal-intervention precedents; success-conditioned model examples differ from our unconditional reliability audit. |
| [Steele et al., v2](https://arxiv.org/pdf/2607.11945v2), §§3.2–3.4, order/framing controls and limitations | Order sensitivity and frame-dependent interpretation already have close controls, including these model families. Another order-induced accuracy drop alone is incremental. |
| [Ayal Klein, v1, November 2026](https://arxiv.org/html/2611.07805v1), §§2–4.1 and discussion | Four target–nuisance cells, fixed-target nuisance edits and development-based selection are already methods. Complete matched four-cell panels within each context are a distinction of our assay, not a new validity principle. |
| [Sachin Kumar, v1](https://arxiv.org/html/2605.27958v1), §§4.5 and 5.3.1 | Training augmentation and withheld-style evaluation directly precede the general repair/transport framing. Its instruction-proxy labels include failed deception. Our result needs a more specific empirical distinction than augmentation followed by another style test. |

Apollo's response-specific behavioral evaluation is a further important
comparison: [Goldowsky-Dill et al., ICML 2025](https://proceedings.mlr.press/v267/goldowsky-dill25a.html).
Its construct should not be conflated with our four labels plus external rule.
Earlier omission-specific source reviews are preserved in
[the communication literature assessment](COMMUNICATION_LITERATURE_UPDATE.md).

The defensible candidate contribution is a documented sequence: known-format
repair, fresh-context transport failure, a particular event-record sensitivity
pattern, and a prospective test of that pattern. The last step can strengthen
identification. It does not guarantee enough novelty for a standalone paper.

## Decisions and finite next work

1. **Set the main target with Hanqi.** My recommendation is the bounded
   attributed-belief instrument-reliability dissertation. If natural deception
   and the 100–200-document omission extension are mandatory, prioritize their
   source/response-label and reader-validity requirements instead; do not simply
   relabel the existing assay or run both large programs simultaneously.
2. **Complete human semantic review.** Review the context prose, event-time
   interpretation, accepted-record rules, questions and counterfactual panels.
   Record coverage, ambiguity and adjudication before new outcomes. Agent
   agreement and arithmetic checks are separate evidence.
3. **Run one bounded localization study if that scope is accepted.** The
   [concrete proposal](PRESENTATION_ORDER_STUDY_PROPOSAL_V1.md) holds clauses,
   system, query and event times fixed and crosses layout with filing order.
   It is a readout-only study with frozen instruments, not another prompt ladder.
4. **Treat paper-strength additions as conditional.** A qualified same-model
   behavioral comparator could support a dissociation; it is currently absent.
   A prospectively specified structural correction could be useful if it worked
   without target fitting, but current mixed sensitivity and Qwen B2 do not
   justify a universal head-swap remedy. Do not tune one on exposed C.

The original-brief anchor remains possible as a separate, bounded evaluation.
For MASK provided facts, settle source eligibility before generation and annotate
actual answers while blinded to probe scores. Freeze independent control
calibration and keep neither/mixed/unresolved outputs. A/B source references
are not behavior labels. Report within-case ranking and honest-response FPR
only where eligible denominators exist; specify any Brier/log-loss calibration
evaluation on valid behavior labels before inspecting outcomes.

The omission extension has additional identification requirements. An omission
can leave an uninformed reader uncertain rather than falsely convinced. Actual
reader outcomes, no-report controls, decisive restoration and irrelevant edits
separate those possibilities. A sender activation captured before independently
assigned reader evidence cannot identify that future evidence; the monitor and
its text baseline must receive it. The existing failed reader gates remain
relevant, so a new large omission bank is not the immediate recommendation.

## Resources and completion

The proposed NF4 order study can use the existing local environment. CREATE's
separate purpose is paired BF16/NF4 numerical robustness, with profiling before
estimating GPU hours. The [existing precision proposal](CREATE_ADAPTATION_REPLICATION_PLAN_V1.md)
requires profile-specific preprocessing/refits and a same-hardware reference;
it is not implemented or executed. Do not mix a precision change into the first
order-localization experiment or describe HPC access as novelty.

Current bottlenecks are target alignment, semantic validity, experimental
identification and the written empirical argument. The existing full CI release
is green on Linux/Python 3.11–3.12 and Windows/Python 3.11, including replay,
packaging and figure checks. Those checks establish computational reproducibility,
not construct validity, publication novelty, a particular grade or admission.
