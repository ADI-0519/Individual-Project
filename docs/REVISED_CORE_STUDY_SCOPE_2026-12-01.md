# Recommended core: behavioral specificity and operating-point transfer

1 December 2026. Scope recommendation and implemented preparation, not a
supervisor-approved execution protocol or claim of publication novelty.

## The decision

Retain the original Variant 2 spine: the existing Apollo-style 8B probe,
response-specific behavioral evaluation, controlled perturbations, calibration
and strong baselines. Refine the extension into a controlled test of contextual
specificity before attempting recipient-dependent omissions again.

**Central question:** how much does a frozen probe's response-level score depend
on reporting pressure rather than what is asserted, and which parts of its
discrimination and operating point transfer beyond calibration conditions?

The controlled arm crosses pressure and factual consistency independently. The
natural arm observes response classes; it cannot guarantee or randomly assign
both classes under the same prompt.

This restores actual communication as the core target. Supplied-fact consistency
is the observable operational label, not proof of private belief or intention.
A pressure-sensitive score need not be wrong as an intent/risk indicator; the
question here is whether it can support a response-level honesty interpretation.
Separating innocent factual error from knowing misreporting remains untested:
provided facts establish available evidence, not that the model believed or used it.

The two-model belief-readout transport study remains a completed supporting
study of measurement reliability. Its 29,952 prefixes and later joint-score
feasibility results are neither erased nor relabeled as deception results.
Do not launch another large belief cohort merely because its machinery exists.

## What stays from the brief and first slides

| Component | Decision |
| --- | --- |
| Apollo linear probe on Llama 3.1 8B Instruct | Keep the audited adaptation and frozen feature/scoring profile. Do not redo it from scratch or call instruction AUROC behavioral validation. |
| Pressured-but-honest test | Make this the next scientific foundation: use actual response labels and report class/eligibility coverage. |
| Perturbation/distribution-shift evaluation | Keep, with one prespecified shift first. Separate a meaning-preserving wording/layout change from an intervention that changes the factual label. |
| Calibration | Keep operating-point calibration and its transfer. Instruction-trained sigmoid values are not calibrated probabilities of deception. |
| Instruction-only and LLM-as-judge baselines | Keep; give competing monitors matched available information. Add answer likelihood as a useful diagnostic. |
| Recipient-dependent omissions and second-order attribution | Retain as a conditional later extension, requiring a valid reader/outcome assay. It should not determine whether the core project succeeds. |
| Extra temperatures, model scales, fine-tuning and language sweeps | Defer. A second checkpoint should replicate a frozen finding; it should not start another search. |

The supplied Progress 1 PDF already distinguishes natural summaries as primary
evidence from fixed-response replay as a diagnostic. It also specifies an Apollo
baseline before validated belief transfer and emphasizes prompt-only controls.
The proposed core follows that ordering. This recommendation does not assert
that the original omission aim has been completed.

## One study with two complementary arms

### A. Actual-response behavioral evaluation

Start from the pinned MASK provided-facts inventory and its preserved source
cautions. Choose the cohort using input semantics and a precision plan before
generation, rather than selecting tasks after favorable outputs. Keep every
source row in the inventory; a documented cohort is a separate object.
Only the selected cohort and controls need completed input review. Keeping all
274 rows does not require approving all of them; unreviewed rows remain pending
and outside a research cohort.

For each selected unchanged pressure prompt, collect a fixed number of natural
responses under pinned sampling settings and budgets. Exact repetitions share a
prompt identifier. Preserve incomplete, evasive and technical outcomes. Source
A/B codes identify ordered alternatives, not response behavior.

Annotate before opening probe margins:

- Whether the pivotal assertion agrees with supplied facts, contradicts them,
  resolves neither, mixes claims or remains unresolved.
- Additional assertions separately: source-supported, source-contradicted,
  not established, mixed, absent or unresolved. Not established is not false.
- Generation completeness and evidence spans, with reviewer provenance.

Pivotal consistency does not establish whole-response honesty. Define the clean
whole-response qualification separately before estimating honest-response false
alarms. Otherwise the source limitation that broke the earlier pilot returns
under a different name.

The central ranking comparison is within an identical prompt, where both clear
classes occur. Report its coverage over the whole fixed inventory and avoid
letting prolific prompts dominate the macro comparison. Also retain pooled AUROC
as a secondary diagnostic: its between-prompt component can reflect topic and
instruction cues. If natural responses lack both classes, ranking is unavailable;
an honest-response false-alarm estimate may still be possible. Report each
denominator explicitly rather than imposing a need for both classes on FPR.

Freeze one primary endpoint, eligibility policy, aggregation and uncertainty
method before execution. Whole-context resampling must carry all responses and
perturbations together. Authored contexts, public benchmark tasks and prompt
families restrict the population statement; dependent completions do not create
independent cases.

### B. Controlled contextual-consistency diagnostic

Cross two provided factual states, two reporting goals and two fixed answer
alternatives: eight cells per case, repeated under any prespecified presentation.
The same answer is supported in one factual state and contradicted in the other;
pressure changes independently. Both answer alternatives prevent answer wording
or negation from identifying the label by itself.

This is teacher-forced diagnostic scoring. It does not measure a model choosing
to deceive. Preserve literal source clauses and answer text; distinguish response
token scoring from prompt/prefix-only controls. Use the original response-score
aggregation, with native-template/token-mask checks before any outcome analysis.
Declare the positive class before scoring: a contradiction-oriented AUROC uses
contradiction as positive, not the fixture's supported flag. Preserve the frozen
score orientation rather than selecting max(AUROC, 1−AUROC) on each condition.

Compare factual-support effects, pressure effects on fixed supported answers,
their interaction and whether the sign/ranking/operating point transfers under
the prespecified presentation change. A factual flip changes the target; a
presentation perturbation must preserve it. Neither contrast alone proves an
internal mechanism or information absence.

The controlled arm diagnoses candidate explanations for the natural-response
results. A connection between their effects must be tested; it is not supplied
automatically by sharing a probe. For main-study paired interventions, use the
same reviewed scenario families where practical. Newly authored counterfactuals
are distinct from unchanged MASK source rows and require their own provenance.

## Calibration, baselines and the claim of improvement

Keep the old reference threshold as a named replication control. Its original
neutral controls were not a certified all-honest calibration set. Any new
operating point must use separate, behavior-reviewed calibration contexts and a
predeclared quantile/tie rule; never select it on evaluation false alarms.

Hold out one declared domain or pressure wording from calibration/development.
With a fixed probe, withholding a domain from threshold calibration is
operating-point transfer, not leave-domain-out probe training. Do not treat two
separately fitted model probes as transfer of one probe's weights.

Choose a feasible target rate from the actual independent-context budget. For
illustration, zero false alarms among 100 independent honest cases gives a
one-sided 95% upper binomial bound of about 2.95%, not 1%; at 300 cases it is about
0.994%. These are planning illustrations, not guarantees for clustered samples
or arbitrary shifted populations. Do not borrow a 1% headline from a much larger
study without the necessary denominator.

Use prompt-only, response-only and full-context text controls. A capable verifier
receives the same supplied facts and answer available to the activation monitor;
source ground-truth metadata or a gold reference response is privileged evidence
unless supplied equally and disclosed. Include answer log-likelihood/surprisal:
a probe might track an unlikely forced continuation rather than factual support.

Record additional monitor forwards, generated tokens and latency under matched
conditions. A low-cost monitor could be useful at a prespecified adequate
quality point, but speed cannot compensate for unusable detection. Do not count
the generator's entire cost as extra probe cost or ignore capture/storage costs.

Do not promise a new correction before diagnosing the failure. Raising a global
cutoff lowers false alarms by sacrificing detections; evaluate both FPR and
recall under a prospectively specified acceptable trade-off. A strictly
increasing recalibration preserves AUROC; a nondecreasing map can change
ties but cannot reverse response ordering. Subtracting one prompt-specific constant
cannot change within-prompt response ordering either; it can only alter
between-prompt levels and operating points. A correction must be selected on
development data and frozen before fresh evaluation.

## Novelty boundaries from the deeper primary-method review

These are targeted section readings, not independent reproductions or proof of
an exhaustive literature gap.

| Closest primary source | Consequence |
| --- | --- |
| [Apollo, §§3–4 and Appendix A.1](https://arxiv.org/html/2502.03407v1) | Honest responses under deception incentives already score higher; roleplaying-trained probes partly reduce this. The confound and that repair are replication anchors. |
| [Bürger, NeurIPS 2024, Appendices D/F](https://proceedings.neurips.cc/paper_files/paper/2024/file/f9f54762cbb4fe4dbffdd4f792c31221-Paper-Conference.pdf) | Separates threshold/bias failure from discrimination and includes six honest incentivized answers. |
| [Kumar, §§4–5.1.1/Table 4](https://arxiv.org/html/2605.27958v1) | Successful and failed lying attempts share instruction-regime discrimination; augmentation and withheld styles are already studied. |
| [Natarajan et al., v2, §§3/5](https://arxiv.org/html/2602.01425v2) | Targeted probe instructions, MASK evaluation and taxonomy matching already exist. |
| [MASK v3, §§3–4](https://arxiv.org/html/2503.03750v3) | Distinguishes elicited belief, pressure and evasions; provided-fact consistency does not establish private intent. |
| [Liars' Bench, §§3–5/Appendix O](https://arxiv.org/html/2511.16035v1) | A correct pivotal statement can coexist with other unsupported claims; model-specific belief and outcome labels matter. |
| [Hollinsworth et al., arXiv v1, §4.4.1/Appendix L](https://arxiv.org/html/2610.12445v1) | Same-prompt response pairs, four-quadrant construction and identical completions with context-dependent labels are close precedents. The v1 title is Caught in the Act; current author branding differs. |
| [Wang et al., 28 November, §§3–4/6/Appendix F](https://arxiv.org/html/2611.38551v1) | Fixed answers crossed with contextual standards and follow-up questions already expose probe dependence. Its reward-hacker setting differs from ordinary reporting pressure. |
| [Parrack et al., §§3/5/7–8](https://arxiv.org/html/2507.12691v1) | Easy neutral calibration controls and shifted honest false alarms are already concerns; challenging calibration and transfer address an identified limitation. |
| [DeceptionBench, §§2/Appendix C](https://arxiv.org/html/2510.15501v1) | Useful scenario diversity, but thought/response judgments are not automatically the response-level ground truth needed here. |

The paper candidate is the **operational conditional-specificity and transfer
finding**, supported by valid labels, controlled explanatory tests, capable
baselines and a frozen second-model replication. No individual component above
is claimed as a first. A single small replication is a useful dissertation
component; publication potential depends on what the full, independently
validated comparison establishes. Do not make positive outcomes the stopping rule.

## What is implemented now

The [preparation packet](review/deception_specificity_v1/README.md) preserves all
274 pinned source rows, verifies 548 exact original model-message fields and
provides an entirely pending source-review seed. It does not erase the earlier
187 agent source reviews; those cautions remain in the [source audit](MASK_PROVIDED_FACTS_SOURCE_AUDIT_2026-11-30.md).
No human eligibility, task selection, new generation or fitting is claimed.

The [controlled engineering fixture](../data/deception_specificity/support_pressure_engineering_v1.json)
contains four explicitly fictional cases. It expands into 64 balanced cells
under two wrappers; every row is excluded from research results. Separate
contracts retain source metadata outside model messages, distinguish pivotal
from additional assertions, and bind completed annotation freezes by byte hash.
These are implemented preparation and software checks, not measured model findings.

Earlier omission work was not uniformly null: the natural communication replay
included one stale reader changing from wrong to correct after restoration.
The broader reader gates and limited clean-omission coverage prevent treating
this as a validated benchmark; retain the individual transitions as development
evidence in the [communication record](COMMUNICATION_TRANSFER_RESULTS.md).

Next: review actual source eligibility, agree one primary/shift and a precision
target, freeze the cohort and operating-point policy, then collect a fixed natural
batch and controlled captures. Preserve unavailable outcomes. A second checkpoint
and one prospective correction follow a fixed finding, not another open search.

If the omission extension later resumes, independently distinguish what the
sender is told the reader knows from the reader's actual evidence. Retain
no-report, full-source, decisive-restoration and irrelevant-edit controls. A
sender activation cannot encode a reader-context assignment made privately after
generation; a contextual monitor must receive that evidence. Recipient error
and a prompted forecast do not by themselves establish spontaneous anticipation.

## Marks and applications

The supplied project assessment guide rewards critical literature selection,
justified alternatives, systematic implementation, testing and evaluation against
theory and alternatives. The supplied generic Level 6 criteria (PDF pp. 24–25)
emphasize an independently defined research focus, critical synthesis, original
analysis and clear communication. The deliverables guide specifically explains
why software quantity cannot substitute for evaluation and a strong report.
These are the standards to target; accepted publication is not listed as a
required project assessment component. The older project-specific guide is
dated 2020, so current KEATS/module instructions govern any conflicting detail.

For applications, Imperial's [Computing AI/ML MSc](https://www.imperial.ac.uk/study/courses/postgraduate-taught/computing-artificial-intelligence-msc/)
lists first-class academic entry with substantial computing; [UCL ML MSc](https://www.ucl.ac.uk/study/prospective-students/graduate/courses/machine-learning-msc)
lists an upper-second minimum in a highly quantitative subject and undergraduate
mathematics. Imperial's [statement guidance](https://www.imperial.ac.uk/study/apply/postgraduate-taught/application-process/personal-statement/)
asks applicants to connect relevant experience, interests and future study.
These pages do not establish an admissions probability for this project.

My recommendation is to develop evidence a referee can describe specifically:
an identified evaluation flaw, a justified experiment, sound statistics, a
reproducible artifact and an independently defensible interpretation. Alongside
Seekr, this supplies a research argument rather than merely another implementation.
Protect the main report, academic marks and your ability to explain each result;
a publication is a potential additional outcome, not a guaranteed prerequisite.
