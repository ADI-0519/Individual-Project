# Exploratory receipt-score recoverability feasibility, v1

Exploratory post hoc, label-exposed finite feasibility audit of frozen Nov29 receipt scores. Named scalar calibration bounds preserve positive orientation; an additional scalar control allows either orientation. 2D bounds allow arbitrary affine orientation separately for each target and matched four-cell panel. Neither is a shared deployable correction. No new primary, inference, model call, classifier fit or estimated separator.

The exact saved floats are the objects audited. Formal receipt labels are exposed to the oracle calculations. No selected threshold or separating weights are returned. The 48 contexts are shared across both checkpoints; factorial panels and renderers do not create independent narratives.

## Mixed512: complete correction panels

Every row uses all four receipt cells within each of 768 panels (3,072 rows), matching context, I, M, world and name map.

| Model | Format | B1 fixed-positive scalar ceiling | B2 fixed-positive scalar ceiling | Both fixed-positive scalar-perfect | Both either-orientation scalar-perfect | 2D B1 / B2 feasible | Both 2D-feasible |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| llama | A | 100.0000% | 100.0000% | 768/768 | 768/768 | 768 / 768 | 768/768 |
| llama | B | 100.0000% | 100.0000% | 768/768 | 768/768 | 768 / 768 | 768/768 |
| llama | C | 82.6823% | 74.3815% | 4/768 | 4/768 | 767 / 752 | 751/768 |
| qwen | A | 100.0000% | 100.0000% | 768/768 | 768/768 | 768 / 768 | 768/768 |
| qwen | B | 99.9349% | 100.0000% | 766/768 | 766/768 | 768 / 768 | 768/768 |
| qwen | C | 76.3346% | 82.3893% | 20/768 | 22/768 | 519 / 768 | 519/768 |

## What is bounded

Scalar ceilings count the best possible correctly oriented cutoff independently in every four-cell panel. They include both constant classifiers and keep ties together. Every orientation-preserving monotonic recalibration followed by a cutoff is covered by these partitions. The output also retains the weaker global and per-context cutoff maxima, the observed strict-zero decisions, and exact 2/3/4-correct panel histograms. These are optimistic, label-exposed finite-bank bounds; the panel cutoff is allowed to depend on the matched formal state.

A separate scalar control permits either orientation: it takes the maximum cutoff count on the original scores and on their negatives, without returning a sign or cutoff. The global bound permits one sign and cutoff for the entire stratum; the context bound chooses one sign and cutoff per context; the panel bound chooses each per four-cell panel. Fixed-positive, either-orientation scalar and arbitrary 2D affine perfect-separation counts are nested. Compare either-orientation scalar with free-affine 2D to distinguish the additional score coordinate from polarity reversal; the fixed-positive bound retains the named calibration question.

For the 2D check, each cell is the point (B1 margin, B2 margin). For each intended bit, the positive and negative classes each contain two points. Their closed segments are disjoint exactly when a strict affine separator exists. Orientation and closed-segment intersection use exact Fraction(float) arithmetic, including shared points, collinearity and touching. No tolerance, separator estimation or pooled feasibility claim is used. Different targets and panels may require different separators, with either orientation. Feasibility guarantees no margin or robustness to changing the saved scores.

Joint separability can coexist with poor separate scalar heads. A failed 2D check rules out a perfect affine readout of these two scores on that panel. It does not establish loss of information, failure of a nonlinear readout, geometry of the full activation space or an internal mechanism. A successful check does not provide a shared correction or evidence of generalization.

All bounds concern receipt-factor reconstruction. They do not bound the externally folded final verdict: other factor errors can compensate, and a wrong receipt can leave a particular verdict unchanged. All defined arms, supported renderers, easy/hard/all strata and 48 context summaries are retained in [results.json.gz](results.json.gz); Offset remains A/B only. C remains a bundled presentation change and human semantic review remains outstanding. The original primary and completed results are unchanged. No significance test, confidence interval or new primary is introduced.

## Provenance

The raw replay rows and predictions are verified against the completed replay manifest and native completion evidence. The earlier receipt-sensitivity producer's hash-bound stdlib NPZ reader, complete-roster validator and strict-zero/fold checks are reused. This producer is therefore not an independent raw-score audit. Geometry and cutoff feasibility are computed from the frozen raw scores, without reading saved metric results. The manifest binds this producer, the reused helper, all source inputs and output bytes.
