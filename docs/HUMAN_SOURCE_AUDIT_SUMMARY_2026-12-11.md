# Completed sampled source audit

11 December 2026. The project author completed the fixed 24-pair semantic audit.
This checks the meaning and readability of the test inputs, not whether a probe
is accurate or whether an LLM judge can replace human annotators. Raw responses,
the earlier eight-pair submission and exact notes remain private and unchanged.

## What the audit established

| Measure | Observed coverage |
| --- | ---: |
| Completed sampled pairs | 24/24 |
| Definite binary state choices | 47 |
| Definite choices agreeing with formal construction labels | 47/47 |
| Retained ambiguous state judgment | 1 |
| Both-state label agreement | 23 pairs; one partly unresolved |
| Clarity declarations | 16 clear; 8 unsure; no explicit issue selection |
| Cases with additional wording notes | 11 |

The result is not “47/48 accuracy”: the remaining state is a recorded uncertainty,
not an incorrect binary click. Source-only agent reading agreed with the 47
definite choices, but that is not another human annotation. The other 72 bank
pairs are not thereby human-reviewed. The first eight completed entries are
unchanged between the partial and final uploads.

## Why this was useful

Formal code can confirm its own labels even when the English is cumbersome.
The audit found repeated reading burden in long AND/OR lists, implicit references
to multiple checks, veto clauses, abstract branch requirements and unfamiliar
procedural terminology. One timing sentence had potentially confusing scope.
Agreement with the intended answer does not erase those readability findings.

The audit therefore reduces concern about mistaken definite labels in this
sample, while identifying wording that should be improved before scaling.
It is a coverage audit by one project author, not independent external
annotation, a population error guarantee or validation of all domain variants.
General instructions and limited case-specific feedback were provided during
the review; initial answers are preserved, so corrected/assisted judgments must
remain distinguishable from them. The supplied prior-access declaration was
not silently changed.

## What changes next

Retain the frozen bank and executed results. Track the eight unsure cases and
the three additional clear-but-noted cases for a new wording version. Make
logical connectives and branch requirements explicit, repeat the actual checks
instead of using vague shorthand, and preserve thresholds and intended truth
conditions. Do not silently repair old inputs, delete hard cases because a model
performs badly, or turn user uncertainty into an approval.

Any rewritten items need equivalence checks and targeted human follow-up, not
another automatic assignment of 72 cases. The completed audit does not open
protected evaluation or supply DeceptionBench response labels. The next
model-method comparison uses independent factual training data instead of
training on these audit answers or the observed project results.
