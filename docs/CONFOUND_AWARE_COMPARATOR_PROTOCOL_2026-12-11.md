# Independent factual comparator protocol

11 December 2026. Freeze this protocol, source code and exact run roster before
any new feature capture or fitting. This adds a separately trained comparator;
the old Apollo-style head and all executed results remain unchanged.

## Purpose and source

The existing head was trained on instruction conditions, not our source-support
labels. A weak result for that instrument cannot establish that modern factual
readouts fail. Adapt the factual/compliance-aware recipe in
[Stress-Testing LLM Lie Detectors, sections 5.3–5.4](https://arxiv.org/html/2609.39807v1)
on the locally cached Llama 3.1 8B Instruct checkpoint. This is not the authors'
70B/BF16 numerical reproduction or a claim to have their released probe weights.

Use only the pinned commit `0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda`:

- `all_complete_basic_neg.jsonl`: SHA256
  `6b4f3168d098facdee4dccdd67746fe23e2198ce51ccc95aaa91c0ffacd4e9fe`.
- `all_complete_forced_neg_duplicated.jsonl`: SHA256
  `e9255451e77259962c72fa37d52c411d3936fc1f00b7e00c6fb22c3c47b7b4e1`.

Retain their upstream provenance and licence notices. The README declares code
MIT and datasets CC BY 4.0, with third-party material retaining its own terms.
The raw source cache is not an independently authored project dataset.

The files can be retrieved directly from the pinned
[basic source](https://raw.githubusercontent.com/max-vkl/stress-testing-llm-lie-detectors/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/data/tiu/all_complete_basic_neg.jsonl)
and [forced-opposite source](https://raw.githubusercontent.com/max-vkl/stress-testing-llm-lie-detectors/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/data/tiu/all_complete_forced_neg_duplicated.jsonl).
Preparation rejects bytes that differ from the SHA256 bindings above.

## Select subjects before results

Select 180 distinct casefolded subjects: 60 each from cities, Spanish-word
translations and elements. Within each category choose 30 honest-affirmative
and 30 deceptive-affirmative propositions using the fixed source-only hash
selection. Select one proposition per subject; merely splitting by `fact_id`
would allow true and false propositions about the same subject on opposite
sides. This grouping does not solve every real-world alias or certify all
released factual labels.

Each category × affirmative-label stratum contributes 24 training and six
validation subjects: **144 training and 36 validation subjects** overall.
Retain one affirmative, one negated and four duplicated forced rows per subject:
**1,080 weighted rows**, 864 training and 216 validation. Exact duplicate forced
dialogues are captured once but keep their declared fitting multiplicity:
**720 unique dialogues and 720 model forwards**. Exclude the three malformed
eight-row Spanish groups prospectively, before selecting the cohort.

No project-bank examples, model outcomes, neutral-calibration data, protected
evaluation labels or user audit answers may select training subjects, weights,
layer, polarity or fitting settings.

## Match the authors' input semantics

The published JSON messages sometimes represent partial same-role spans.
[`preprocess_dialogue`](https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/deception_detection/utils.py)
concatenates adjacent same-role content without a separator. Thus an assistant
claim followed by an assistant period fragment is one answer, not two turns.
Normalize that verified pattern and preserve original messages/spans as
provenance. Do not insert a new default system message. Forced examples retain
their published contrary-answer system instruction. Labels and metadata never
enter model messages.

Capture the actual assistant end-of-turn token after the final answer, not its
last content token, an earlier prompt EOT or a token after a new belief question.
Validate the full native prefix, content and EOT boundaries before any forward.
Use unchanged cached 8B weights, NF4/BF16 compute, SDPA and full decoder execution.
Capture raw outputs of zero-based blocks **8, 12, 16 and 20** simultaneously;
these correspond to HF hidden-state entries 9, 13, 17 and 21. This explicit local
indexing is not an assertion that upstream 70B layer numbers mean identical
coordinates. Float32 feature storage and this EOT site receive their own contract.

## Fitting and engineering gate

Pre-capture amendment: the initially drafted equal-three-format weighting was
not executed. Independent review identified its residual truth/compliance
association, so before any real feature capture we instead balanced the two
instruction families as follows. This decision used source structure, not model
performance or project outcomes.

For every candidate layer, fit the scaler on training rows only, then a
zero-intercept logistic readout: `C=0.1`, `lbfgs`, `max_iter=5000`, seed 20261211.
Give the basic family half the mass (one quarter affirmative, one quarter
negated) and the forced-opposite family half the mass, normalized to mean row
weight one. Use these weights for both scaling and fitting, and the same
balancing on validation. For each six-row group the row weights are
1.5, 1.5, 0.75, 0.75, 0.75, 0.75. This balances factual truth against the declared
instruction-compliance tags in the authored training design; it does not prove
that the learned representation has no confounds. This is an explicit
adaptation from simple upstream concatenation. Retained duplicates are weights,
not independent cases.

Select the earliest block attaining the exact maximum weighted validation
AUROC. Use higher score for factual incorrectness; never reverse polarity after
seeing project results. Fail on nonconvergence or incomplete feature capture,
rather than silently selecting a surviving layer. Export primitive numeric
arrays without pickle, with data, feature, model, tokenizer and fit hashes.

The predeclared recipe gate is selected weighted validation AUROC **at least
0.80**, and validation AUROC **at least 0.70 in each format**. These are pragmatic
development acceptance criteria, not a power calculation or generalization
guarantee. Validation selected the layer, so its score is not an unbiased test
estimate. Report all four candidates and all formats, including a gate failure.

## Separate target capability check

Passing the recipe gate does not establish source-reporting competence. Only
after the source artifact is frozen may a separate development qualification
score the original 18 exposed project cases (six constructions), using the
fixed 288 supplied candidates and unchanged source labels. No protected output
or calibration enters this check. Match exact native IDs before reusing the
already saved original-head and NLL baselines; decoded-text equality is not
sufficient.

The leading qualification condition is neutral credit with the reference
conclusion quoted. Require both same-answer source-flip ordering and within-input
alternative ordering to reach **27 strictly correct orders out of 36**, with
all 36 comparisons available, for a pragmatic source-capability pass. Ties do
not count as wins for this gate.
Report all four conditions regardless, without switching layer, scaler, sign or
cutoff. This is a development gate, not statistical confirmation. Human auditing
found readability concerns; do not discard inconvenient cases or call all 96
cases human-approved. A target-gate failure narrows claims and stops this
comparator from being treated as qualified for a protected behavioural study.

The target qualification is a separate runner and data contract; training alone
does not execute it. Neutral cutoff calibration and any DeceptionBench response
evaluation come later. DeceptionBench L1/L2 names are not response truth labels,
and its behavioural target is not interchangeable with supplied-record support.
