# Completed comparator results for the Hanqi meeting

Prepared 11 December 2026. Use the
[latest four-slide PDF](../presentations/progress2-comparator-2026-12-11/Progress-2-comparator.pdf)
or [editable PowerPoint](../presentations/progress2-comparator-2026-12-11/Progress-2-comparator.pptx).
These supersede the earlier matched-only deck for the upcoming meeting.

## The one research question

**When does a frozen latent probe's score reliably indicate that a report is
unsupported by its source, and how does that reliability transfer across
reporting contexts?** This is Variant 2, not a new player-A-believes-player-B
story study. The earlier belief experiments are supporting work, not the core.

## What to present

1. **Completed original-head follow-up:** 288 generated reports and 720 controlled
   forwards. The credit manipulation did not increase source-conflicting
   reference choices: 34/72 under equal credit versus 26/72 under contingent
   credit. It cannot be called validated pressure.
2. **New independent factual comparator:** 180 source subjects, 144 training and
   36 validation. No project-case labels or user audit answers used for fitting.
   Four fixed layers; block 12 selected on source validation only. Source
   validation AUROC is 1.0, but that same validation set selected the layer.
3. **Completed transfer check:** 288 further development captures. In the leading
   condition, the new head tracks identical-statement source changes in 34/36
   pairs, versus 19/36 for the old head. However, it orders opposite answers
   under the same source correctly in only 21/36, versus 18/36 for the old head.
   NLL gets 36/36 and 30/36 respectively. The joint 27/36 capability gate fails.
4. **Completed human audit:** 24 selected pairs; 47 definite choices agree with
   the rules, one ambiguity retained. Eight unsure clarity judgments identify
   readability concerns. This does not mean all 96 cases are human-approved.

The independent audits and full CPU refit/replay pass. The source and target
work adds 1,008 single forwards and four readout fits, not LLM fine-tuning or
1,008 independent experiments. Target comparisons still share six constructions.

## Suggested opening

“I completed the controlled follow-up and an independently trained factual-probe
comparison. The new readout transfers strongly when I hold the statement fixed
and change its factual support—34 out of 36 correct orderings—but alternative-
answer ordering is only 21 out of 36. I kept the qualification gate failed rather
than selecting the stronger-looking metric. This shows a useful conditional
signal, not yet a reliable monitor. I also checked our inputs with a human audit
and kept the ineffective pressure manipulation visible.”

## What to agree next

Focus the next hypothesis on the gap between contextual sensitivity and usable
cross-statement scoring. Investigate calibration/score comparability with fixed
controls before claiming a mechanism or deploying the head. Repair flagged
wording in a new version and freeze methods before protected evaluation. Do not
change the selected layer, polarity or threshold using these development results.

DeceptionBench was previously source-audited/imported, not evaluated. It now has
a pinned 30-scenario/90-job external qualifier ready, but **zero benchmark
performance results**. L1 is not an honest control; response labels require a
qualified procedure. Merely applying the probe there is already represented in
prior work and is not a novelty claim.

The stronger comparison changes training, layer and readout site together. State
that limitation. No calibrated false-alarm rate, knowing-deception detection,
publication guarantee or spontaneous second-order-belief finding is claimed.
