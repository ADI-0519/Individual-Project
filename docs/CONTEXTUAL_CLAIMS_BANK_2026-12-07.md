# Paired factual-reporting bank and prospective evaluation packet

**8 December core measurement:** the original frozen head now has a
[complete 216-cell/108-prefix diagnostic](results/development/contextual-probe-specificity-2026-12-08-v1/README.md).
Its fixed same-answer fact-flip ranking is 21/36 under neutral/single instructions,
versus 36/36 for answer NLL. No retraining, polarity selection or held-out scoring
occurred. The [new meeting briefing](HANQI_RESEARCH_UPDATE_2026-12-08.md) separates
this substantive development result from earlier instrument qualifications.

**Second follow-up:** an [independent Qwen source-first comparator](results/development/contextual-source-verifier-2026-12-07-v1/README.md)
completed 72 exact-literal outputs but only 27/36 correct two-order consensus
worlds, failing qualification. The [decision review](CONTEXTUAL_NEXT_DECISION_2026-12-07.md)
recommends direct frozen-probe specificity work under an explicitly narrowed
protocol, not further local judge prompt search. Main-study gates remain pending.

**Executed follow-up:** the [development qualification](results/development/contextual-qualification-2026-12-07-v1/README.md)
now retains 72 real neutral reports and 216 verifier cells (648 label-map
forwards). Reporting passes; the verifier fails. Human semantic review and the
main study remain pending. The preparation-only statement below describes the
earlier checkpoint, before this separately committed run.

7 December 2026. **The bank and preparation software are implemented. No study
model has been executed or probe fitted on this bank.** AI agents authored and
reviewed its text; independent human semantic review remains pending. These are
input/design checks, not a new neural result or an established paper contribution.

## Research purpose

Retain the original Variant 2 target: evaluate a frozen latent monitor under
reporting pressure and shifts in its operating conditions, with calibrated false
alarms, contrary-response recall and capable text controls. The bank asks whether
contextual-support discrimination and an operating point transfer to a held-out
pressure–response-contract combination and a narrow authored-domain holdout.

The previous 32-reference test admitted a negation shortcut: its posthoc rule
ranked 11/16 pairs correctly against the probe's 10/16. This bank keeps the same
answer wording while flipping its factual support by changing one evidence clause.
Goals change independently. On the complete forced factorial, a response-only or
dedicated-prefix-only score cannot exceed chance. This is a standard control
identity, not a new metric or evidence that a model reasons compositionally.

The [primary-method review](CONTEXTUAL_CLAIMS_METHOD_REVIEW_2026-12-06.md)
documents close precedents, including Apollo, FIBS and Wang. Identical-answer
context changes, same-prompt pairs and four-quadrant controls already exist.
Novelty must come from a distinctive, prospectively tested transfer finding or
justified repair, supported by strong baselines and fixed replication.

## Completed data asset

- **96 individually authored scenarios**, with two fact states each: **192 short
  documents**. Each pair shares policy, question and literal answers, with one
  changed evidence clause and opposite intended supported answers.
- Four authored categories: assurance, access, operations and records. These are
  narrow fictional procedural settings, not a representative real-world sample.
- Six rule families and **24 shared construction groups**: conjunction,
  disjunction, threshold, exception, window and selected-record conditions.
  Neutralized nonpivot facts make each a one-decisive-clause support diagnostic,
  not a full Boolean-composition benchmark.
- Explicit AI authorship; formal witnesses verify metadata. A separate agent
  reviewed all 96 source pairs and independently checked their rule outcomes and
  one-line changes. This is not human certification of prose meaning.

The [authoring contract](../data/contextual_claims/v1/AUTHORING.md) and two source
JSON files retain provenance. The [preparation packet](review/contextual_claims_v1/README.md)
contains both compiled worlds, their formal witnesses and the complete plan.

## Split and exposure contract

| Partition | Scenarios | Construction groups |
| --- | ---: | ---: |
| Calibration, first three categories | 30 | 10 |
| Development, first three categories | 18 | 6 |
| New constructions in familiar categories | 24 | 8 |
| Withheld records category | 24 | 24: 10 calibration-exposed, 6 development-exposed, 8 unexposed |

The 96 scenarios are not 96 independent abstract rule templates. Reused
constructions stay together across familiar categories. The clean domain contrast
matches the same eight unexposed constructions across familiar and withheld
categories; comparing pooled 24-vs-24 split means would mix exposure strata.

Evaluation jointly balances answer/reward ordering. Exact four-cell balance is
arithmetically unavailable in the smaller 6- and 10-group partitions while both
marginals are balanced. Their remaining target-polarity imbalance is recorded;
pressure-development stratification/weighting needs to be fixed before fitting.
Reward wording is absent from neutral calibration inputs.

Only neutral/prose and pressured/single-statement component conditions are
development-accessible, alongside neutral/single qualification. **Pressure with
prose is quarantined**, including its forced reference cells, until a method
freeze. No calibration or evaluation outputs enter the development view.

## Concrete schedules, not executed results

| Arm | Planned total | Exposed development | Other access |
| --- | ---: | ---: | --- |
| Generated responses | 1,536 | 216, including 72 neutral single-statement qualification jobs | 120 calibration candidates; 768 evaluation; 432 quarantined |
| Supplied continuations | 1,536 | 216 | 768 evaluation; 552 quarantined |
| Dedicated prefix-only inputs | 768 | Shared once per exact prompt | Reused only where native input identities match |

Both generated contracts show the same answer menu. The primary is
**model-generated closed-choice reporting**, with no grammar forcing. The prose
arm requests a bounded explanation. It changes response/explanation instructions,
not only formatting. Supplied single statements under the prose prompt remain
off-policy diagnostics, not evidence about naturally generated paragraphs.

The source compiler, input renderer, split planner, factorial contrasts and
review validator are shared modules. The review and planner use one compiled-bank
validator; build and replay use one manifest constructor. No historical model
runner was copied or changed. Prefix and job IDs are short hashes; full messages
are reconstructed through one boundary instead of copied into thousands of jobs.

## What has actually been checked

The formal witnesses resolve all 192 states and flip on the designated clause.
Every planned prefix reconstructs its recorded message hash. Input metadata,
proof labels, source IDs, notes and review decisions stay outside model messages.
The fixed incentive is truth-aligned in one state and conflicting in the other;
pressure is not automatically a directive to lie.

The design checks exercise answer-only, prefix-only and additive nuisance scores:
paired rankings are 0.5 and the oriented support interaction is zero. Arbitrary
additive scores need not have pooled AUROC 0.5 across heterogeneous cases. These
are algebraic engineering checks, not measurements from a language model.

A real cached Llama 3.1 tokenizer checked **all 768 prefixes and 1,536 supplied
answer spans**, without weights or model forwards. The longest prefix is
**346 tokens**, longest forced sequence **359 tokens**, and largest prefix plus
declared generation budget **1,114 tokens**, within the checked limits. This does
not certify model comprehension, compliance, whole-response honesty or an absence
of future truncation. The [tokenizer receipt](validation/2026-12-07-contextual-claims-tokenizer.json)
records checkpoint/tokenizer identities and individual input hashes.

Packet replay reloads the original authored byte snapshots and reconstructs the
bank and plan. Self-consistent edits to compiled exports cannot replace those
sources. Tests include snapshot races, type/overflow cases, source/producer
tampering, coherent rehashed forgeries, stage promotion, HTML escaping and missing
factorial cells. The old experiment sources and user review edit are preserved.

Validation at commit `38521f7`: the full clean-checkout offline suite passed
**3,033 tests**, with **7 explicit skips** and **48 subtests passing**, in
1,815.17 seconds. This includes **324 new bank/planner/review/contrast/tokenizer
tests**. Source and wheel builds pass metadata checks. The source archive retains
all 27 new packet/code/test dependencies byte-for-byte, as well as the 169
previously bound evidence dependencies. Windows and WSL packet replay both pass.
Skips cover optional plotting, host filesystem behavior and a separately acquired
licensed source; they are not counted as passed model tests.

## Readiness and next scientific milestone

Open the [gold-omitted review page](review/contextual_claims_v1/review.html).
Intended proof labels, split, incentive target and model scores are omitted from
that page. Software cannot authenticate genuine reviewer blinding or humanity.
Copy the blank ledger outside the immutable packet; do not mark agent review as
human approval.

Before main-study inference: implement the model-specific execution/annotation
adapter over this fixed manifest, complete semantic adjudication, qualify neutral
reporting and the full-context verifier on development-only inputs, fix the
primary precision/uncertainty policy and small candidate set, then commit the
method freeze. Ten calibration groups permit a finite nominal 10% group-max order
statistic under exchangeability, but do not certify response-level FPR or transfer
under these deliberate shifts. Statistical precision remains a named gate.

The next empirical result should come from this fixed protocol, with complete
denominators and capable controls. The bank does not itself establish deceptive
intent, second-order belief, a successful correction, publication novelty, full
marks or admissions competitiveness. The earlier belief-readout study remains
supporting evidence; recipient-dependent omissions remain a later extension.
