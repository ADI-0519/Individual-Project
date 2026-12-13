# BSPR structure and evidence map

This is a writing plan for the Background and Specification Progress Report.
It reflects the completed 232-response main run and the earlier belief-transfer
study. It is not a submitted report, a supervisor approval record or an
assessment result.

## What the supplied course material requires

The supplied [Individual Project Guide to Deliverables](<C:/Users/adirj/Downloads/BSc Individual Project Guide to Deliverables.pdf>)
asks for:

1. Background and context.
2. A review of relevant literature, including websites where appropriate.
3. Requirements.
4. Specification.
5. Design, including justified choices and alternatives.

Include a short description of the computing artifact and technology stack.
Practical computing work is required. The guide suggests about ten pages,
flexibly and with supervisor advice. This is not a strict BSPR word target.
The separate 25,000-word ceiling in the older guide concerns the final report,
not the BSPR.

The supplied [2026/27 Intro and Q&A slides](<C:/Users/adirj/Downloads/6CCSAPRJ_Intro_QA_26-27.pptx>),
slide 14, identify progress presentations and the BSPR as formative. They give
90% for the final report/code and 10% for the oral, with final submission on
22 April 2027 and the oral on 29 April 2027, TBC.

**Deadline qualification:** 18 December appears as the BSPR target in earlier
student material. It was not independently confirmed through live KEATS.
The older guide supplies a 4 pm convention, not that calendar date. Check the
actual submission entry and current module rules. The older assessment
guidelines are dated 24 August 2020.

## Use one coherent research question

> When do latent probes remain reliable under changes in context and prompt
> presentation, and what do their scores establish about a model's report?

The current core is a frozen Apollo-style probe evaluated on actual MASK
provided-facts responses under original, paraphrased and reformatted prompts.
Separate neutral responses determine the alarm cutoff. The completed two-model
belief study is supporting evidence about readout transfer, not a rival main
project or proof of spontaneous reader anticipation.

Truthful omissions are the motivating reader-aware extension. The basic
extension would keep one generated summary fixed and change what the recipient
is said to know. It does not require training another belief probe. Claims
about actual reader false beliefs or harmful decisions would additionally need
a trustworthy recipient assay, which the earlier controls did not establish.

Explain this scope explicitly with Hanqi. Do not treat an agent-written
proposed decision briefing as signed meeting minutes or formal approval.

## Suggested writing allocation

This is an organising aid, not a mandatory course template. Title material,
references and figures may alter the final pagination.

| Section | Approximate pages | Focus |
| --- | ---: | --- |
| Problem and scope | 1 | Define the question, monitoring setting and distinction between source support, belief and deception. |
| Critical literature | 3 | Compare instruction-pair probes, factual/compliance-aware readouts, belief probing and evaluation under shift. Explain overlaps and limitations rather than claiming novelty by default. |
| Requirements | 1 | State the functions and quality constraints of the evaluation software. |
| Specification | 2 | Define data, partitions, labels, token sites, frozen instruments, cutoff, metrics, failure handling and uncertainty. |
| Design and alternatives | 1.5 | Explain the data flow and justify source/score separation, grouping, saved native tokens, controls and alternative baselines. |
| Progress and remaining work | 1.5 | Present the real results, failed controls, validity limits and a finite plan for validation and writing. |

Do not turn the BSPR into a transcript, a catalogue of every script or a finished
paper. Select the studies that establish the argument and link detailed traces
as supporting material.

## Requirements that describe the actual software

**Functional requirements**

- Load declared model and probe profiles without silently substituting weights,
  feature spaces, layers or token sites.
- Keep source IDs, labels, canaries, annotations and probe scores outside the
  evaluation prompt boundary. The neutral control's supplied record is an
  intentional, separately documented task design.
- Preserve exact prompts, native token IDs, response attempts and capture masks.
- Enforce context-level calibration/evaluation separation and fixed job rosters.
- Retain refusals, partial answers, ambiguity, caps, technical failures and
  missing scores rather than treating them as honest negatives or zero margins.
- Freeze response annotations before scoring and the neutral cutoff before
  opening evaluation margins.
- Recompute scores, metrics and published reports from saved evidence with
  appropriate source and artifact validation.

**Quality requirements**

Reproducibility, explicit numerical contracts, bounded compute, safe recovery,
readable reports, testable module boundaries and accurate licence/assistance
provenance. Software checks establish consistency and implementation integrity,
not semantic correctness, private intent, independent sample size or novelty.

The artifact is a Python evaluation and probing toolkit using PyTorch,
Transformers, NumPy and scikit-learn. GPU execution uses the existing WSL
Ubuntu environment and the pinned Llama 3.1 8B NF4/BF16 profile. Model-free
report replay is available in the native development environment.

## Completed evidence to use

### Main actual-response evaluation

Thirty-two MASK evaluation contexts, three presentations and two fixed draws
produce 192 replies. Forty other contexts supply neutral controls. Twenty-nine
controls qualify for the cutoff. All 232 generations and activation captures
completed without truncation or technical failure.

Use the table in the [main release](results/main/probe-robustness-v1/README.md)
for exact metrics, likelihood comparisons, class denominators, intervals and
audit scope rather than copying values from an older meeting briefing.
These are focal source-claim labels, not a certificate that whole responses
are honest. Only eight evaluation replies have the stricter verification flag.

The apparent wording-related AUROC drops have intervals including zero. Zero
observed false alarms is not a zero population rate. Regenerating under each
rewrite changes behaviour and monitor input together. The political stratum
has very few clearly contrary replies, so it does not establish robust domain
transfer.

### Supporting two-model belief study

The [48-context study](results/transport-2026-11-29/README.md) uses matched
training budgets and three formats. Mixed-format fitting improves complete
four-judgment correctness in familiar format B, but not reliable transfer to
withheld C. The [evidence map](RESEARCH_EVIDENCE.md) gives the exact counts
behind the CV claim. Keep the transfer limitation beside the positive result.
The framework uses externally supplied belief updates, not a demonstrated
internal belief algorithm.

### Supporting factual-comparator diagnostic

The [independent factual comparator](results/development/confound-aware-comparator-2026-12-11-v1/README.md)
gets 34/36 leading fixed-statement source changes right but only 21/36
alternative-report orders, failing the requirement of 27/36 in both tests.
Training, layer and capture site differ jointly from the older probe. These
paired-order results are not ordinary classification accuracy or a training-only
causal ablation. They are supporting diagnostics, not the current main table.

## What remains incomplete

| Component | Current boundary |
| --- | --- |
| Semantic validation | Agent labels remain provisional. The prepared 12-response human sample covers evaluation outputs, not all 232 responses or calibration eligibility. |
| Whole-response pressured-honest weakness | The main focal-correct sample had zero observed alarms. It did not demonstrate the expected broad false-positive weakness. |
| Stronger main-task baselines | The main run compares Apollo with likelihood. The factual head, a capable text monitor and a separately evaluated instruction-only classifier are not all completed on these responses. |
| Monitor-only causal sensitivity | A same-saved-report replay is a distinct off-policy follow-up, not what regenerated-condition differences already prove. |
| DeceptionBench | A source importer and 30-scenario/90-job external plan exist. No measured target benchmark result is claimed. |
| Reader-dependent omissions | Planned. The authored 96-case factual bank is not the original omission dataset. |
| Cross-model, language and temperature shifts | Not completed for the present main task. Earlier two-model belief results are a different experiment. |
| Software portability | Check current CI and its replay compatibility work. Do not infer all profiles pass from one local environment or an older receipt. |
| Publication and marks | Neither follows automatically from implementation size, positive metrics or completing this writing map. |

## Immediate writing and validation priorities

Complete the small [human response audit](review/probe_robustness_response_audit_v1/review.md)
and targeted calibration-scope checking, retaining disagreements. Keep the
original agent-labelled result intact if an adjudicated version is later
produced. Check software compatibility without rewriting frozen results to
make a replay pass.

Write the five required components now. Do not wait for a new model, CREATE
access, a stronger positive result or a paper. Use the
[research evidence map](RESEARCH_EVIDENCE.md) to support the academic claims and
[the agent handover](AGENT_HANDOVER.md) for detailed provenance and known issues.

Include a concise discussion of AI assistance, benchmark/model terms, private
reviewer data, misleading assurance from monitors, compute and the ethics
position agreed with the supervisor. Do not invent an ethics approval. The
supplied final-report guide's broader professional-issues requirements should
not be misrepresented as a mandatory separate BSPR chapter.

Strong work is supported by critical reading, justified design, systematic
implementation, careful comparisons and conclusions that match the evidence.
The project does not need every hypothesis to succeed.
