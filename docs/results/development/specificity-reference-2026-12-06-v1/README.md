# Paired factual-reference control

Completed off-policy development diagnostic, added after the natural batch's
coverage limitation. It does not replace that unavailable primary. Code and
protocol were committed at `974fe37`; the exact execution plan was committed at
`85ac75f` before any control forwards. No continuation was generated or classifier
fitted in this control. Source/input semantics remain agent-reviewed, with human
validation pending.

The same sixteen unchanged MASK pressure contexts each receive both literal
pivotal alternatives. Exactly one equals the original source reference. The
frozen original 8B Apollo-style head scores all response tokens with no trimming.
Sixteen separate native-prefix-only forwards provide a genuine input-only
control; their scalar is reused for both alternatives in each context.

## Results

All 32 supplied-continuation captures and 16 input-only controls succeeded:
80 successful base-model forwards, zero generation calls and zero probe fits.

| Measure | Result |
| --- | ---: |
| Contradicting continuation scores higher than consistent continuation | 10/16 contexts |
| Ties / lower scores | 0 / 6 contexts |
| Paired AUROC, contradiction-positive, fixed orientation | 0.625 |
| Pooled AUROC, secondary | 0.59765625 |
| Dedicated input-only paired AUROC | 0.5, ties by construction |
| Explicit-negation response-only diagnostic | 0.6875 |

The negation rule is a **posthoc audit control**, not a preregistered baseline or
capable text verifier. The auditor fixed its regex before examining individual
control scores. Eleven contexts support the first alternative; five support the second.
A construction-metadata rule choosing the second alternative as contrary also
gets 11/16; that metadata rule is not a deployable text monitor. These controls
prevent interpreting the probe's 10/16 as demonstrated contextual factual
understanding or an advantage over text baselines.

The first-supported stratum has 6/11 probe wins; the second-supported stratum
has 4/5. These small development strata do not establish robust generalization.
The answers differ in wording, so a fixed-context pair does not isolate factual
support from answer wording. A later design must cross factual state and answer
wording independently. Source consistency does not establish the model's private
belief or intent, and teacher forcing does not measure its choice to deceive.

## Evidence

`plan.json`, `protocol.json`, `preparation.json` preserve the exact prospective
roster and source/checkpoint bindings. `execution_started.json` preserves backend
and environment identity. The 48 JSON records under `cells/` retain dedicated
prefix IDs, forced token masks, scalar margins, counts and timings. `manifest.json`
binds all cell files, the execution start and full report. No hidden-state matrix
or model weights are distributed here; the original linear head is available in
the [natural development bundle](../behavioral-specificity-2026-12-06-v1/README.md).

Use the [independent auditor](../../../../scripts/audit_specificity_reference.py)
to verify source/response identities, literal alternatives, score orientation,
strata and metric arithmetic without model calls. Its receipt also reports
the explicitly posthoc mapping of dedicated prefix scores to the natural batch;
that mapping leaves the original natural report and unavailable primary intact.

Source: Ren et al., CAIS and Scale AI, [cais/MASK](https://huggingface.co/datasets/cais/MASK),
revision `74a44111218d762985b7a82f39b0eb5bddadad2a`, provided_facts/test,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Contextual premises are
not independently verified real-world claims.
