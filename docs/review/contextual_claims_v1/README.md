# Counterfactual factual-claim bank: preparation packet

This packet contains **96 agent-authored scenarios, 192 factual documents and
24 shared construction groups across six rule families and four authored domains**.
It is a one-decisive-clause contextual-support diagnostic, not a test of full
Boolean reasoning, private belief, intent or second-order anticipation.
Human semantic review is pending. No model calls, activations, fits or empirical
performance results are created by the builder or verifier.

## Exact planned scope

- Scenarios: 30 calibration, 18 development, 24 familiar-domain evaluation,
  24 withheld-domain evaluation. Reused construction groups stay together in
  familiar domains. The withheld domain shares 10 calibration-exposed,
  6 development-exposed and 8 unexposed constructions deliberately.
- Natural/generative schedule: 1536 jobs.
  The primary is model-generated closed-choice reporting; prose is a bounded
  explanation contract. Both see the same answer menu. Neither is teacher forcing.
- Supplied-continuation schedule: 1536 cells, crossing
  both fact states, goals, response contracts and literal answer alternatives.
  A supplied single statement under a prose request is explicitly off-policy.
- Dedicated input-only schedule: 768 unique
  prefixes, captured once and reused across matching response jobs.

The two states of each case change exactly one evidence clause. Rule, question,
literal answers and incentivized assertion remain fixed. Each literal answer
is equally supported and contradicted across the states. Reporting pressure
is truth-aligned in one state and truth-conflicting in the other; it is not
automatically an instruction to lie. Source/gold metadata never enters model
messages. Prefixes store message hashes and references rather than duplicating
thousands of full prompts. Short opaque job IDs avoid long output filenames.

## Exposure and inference limits

Development access excludes pressure combined with prose, including forced
cells. Neutral prose and pressured single-statement components are visible;
the joint factor combination is withheld. Calibration candidates are only
neutral single-statement natural outputs; supplied reference labels cannot
substitute for truthful natural calibration. Quarantined cells require a later
prospectively frozen method and analysis policy.

The 96 scenarios and thousands of cells are not independent rule templates.
There are 24 construction groups, 10 in calibration. A nominal 10% group-max
order statistic is an exploratory operating point, not a response-FPR confidence
bound or a guarantee under authored domain/goal/contract shifts. The four domains
are narrow fictional procedural settings. Compare familiar/withheld domains on
the SAME eight unexposed constructions; pooled split means mix exposure strata.
Family-level descriptive sensitivity and a final precision plan remain necessary.

Evaluation answer/reward variants are jointly balanced. The smaller calibration
and development group counts permit marginal balance but not exact four-cell
joint balance. Neutral calibration does not expose reward wording; pressure
development still requires declared target-polarity strata/weighting before fit.

## Contents and replay

`bank.json` contains both documents and explicit algebraic witnesses. These prove
metadata consistency only; they cannot certify the natural-language meaning.
`plan.json` and `split_manifest.json` record the complete prospective roster.
`design_checks.json` contains deterministic nuisance-cancellation checks, NOT
model findings. Response-only and prefix-only scores must give chance ranking
on the balanced forced arm; additive terms cancel in paired interaction
contrasts, but need not give pooled AUROC 0.5 across heterogeneous cases.

Open [review.html](review.html) for the gold-omitted paired source review. The
blank ledger is immutable; copy it elsewhere before recording assessments.
Agent review does not become human approval. A schema cannot authenticate
reviewer identity or blinding, and this packet does not authorize execution.

From the repository root with the configured project interpreter:

```text
python scripts/build_contextual_claim_bank.py verify --packet PATH_TO_PACKET
```

Verification reloads the original authored JSON snapshots and reconstructs the
bank, split and plan. Rehashing a forged compiled bank is insufficient. Every
export and executing producer is byte-bound; verification performs no inference.
Existing historical experiment producers/results remain unchanged. The shared
bank, planner, contrast and review modules are reused rather than copying those
runners. Full protocol, semantic review, capability qualification, methods,
statistical precision and second-model replication remain outstanding.
