# Completed full-response development qualification

30 November 2026. Both checkpoints completed all 512 paired activation captures
and full generations each. **Neither fixed candidate qualifies; no candidate is
selected.** T1 ranks best among failures only. No fresh qualification or main
study is permitted by this version's decision. No classifier was fitted.

This is exposed old A/B development material: eight contexts, 256 cases per
candidate/checkpoint, two fixed prompts, greedy generation, a 512-token cap and
an EOS requirement. It is not fresh confirmation or a test of all possible
elicitation procedures. See the [frozen protocol](../../BEHAVIOR_QUALIFICATION_PROTOCOL_V2.md)
and [Hanqi briefing](../../HANQI_RESEARCH_UPDATE_2026-11-30.md).

| Model | Procedure | A hard panels /16 | B hard panels /16 | A invalid /128 | B invalid /128 |
| --- | --- | ---: | ---: | ---: | ---: |
| Llama | T0 | 13 | 6 | 3 | 0 |
| Llama | T1 | 6 | 5 | 14 | 2 |
| Qwen | T0 | 1 | 0 | 60 | 60 |
| Qwen | T1 | 2 | 4 | 44 | 5 |

The [complete summary](report/summary.json) retains every class/stratum, all four
frozen readout arms, invalid/finish reasons, generated-token distributions and
elapsed costs. Capped and malformed outputs remain incorrect under the frozen
parser. Invalid output is not evidence of a wrong underlying belief. All
behavior gates fail; all but Qwen T1 A also fail the weak Mixed source
eligibility floor. Human semantic review remains incomplete.

An [independent upper-bound check](../../validation/2026-11-30-behavior-qualification-optimistic-upper-bound-v1.json)
optimistically treats every invalid as correct and retains valid wrong answers.
Every one of the eight settings still fails the accuracy gates. There are 145
valid wrong answers and 188 invalids: 156 malformed EOS responses and 32 caps.
The bound changes neither primary scores nor candidate selection; formatting
alone cannot explain the failed qualification.

## Integrity and portable reproduction

The [native core audit](report/audit_receipt.json) independently reconstructs
1,024 raw parses, 16,384 frozen factor margins and 496 core/global metric fields.
Maximum margin discrepancy is 1.25e-14. It uses native journals, captured features
and frozen instruments; these large native inputs remain outside this export.

The separate [offline tokenizer audit](validation/native_tokenizer_audit.json)
re-tokenizes all 1,024 native message prefixes and re-decodes all 1,024 saved
generated sequences exactly. It verifies model-config EOS sets, caps and 4,188
input hashes. It loads no model weights and makes no new model calls. Native
tokenizer-auditor tests pass 28/28, including cached symlink and non-special EOS
regressions. The auditor is [versioned separately](../../../scripts/audit_behavior_qualification_tokenizers.py).

The [self-contained replay bundle](replay/README.md) reconstructs all saved-row
metrics and selection before reading expected summary numbers. From the repo:

```sh
python -I -S docs/results/behavior-qualification-2026-11-30/replay/replay_behavior_qualification.py --bundle docs/results/behavior-qualification-2026-11-30/replay --output new-behavior-replay-receipt.json
```

Use a fresh receipt outside the immutable bundle. Python 3.11+ and its standard
library suffice; `-I -S` disables project imports and third-party site packages.
Both [native replay](validation/native_saved_score_replay.json) and
[relocated Windows replay](../../validation/2026-11-30-behavior-qualification-windows-replay-v1.json)
pass. This saved-score replay does not repeat the native activation-to-margin
audit, tokenizer audit, model computation or semantic validation.

[Collection provenance](../../validation/2026-11-30-behavior-qualification-result-collection-v1.json)
records 25 byte-exact native evidence members. Frozen scientific source:
`abf5ef587a7050affbfebf8fb007e0d2585525ce`. Later documentation/audit tooling does
not alter its 23 bound producer files. The experiment's failure is preserved
alongside the separate, post hoc [receipt-sensitivity lead](../exploratory/transport-receipt-sensitivity-2026-11-30-v1/README.md).
