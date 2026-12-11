# Independently sourced factual comparator inputs

This directory freezes the selected input roster before feature capture. It is
not a trained model or a benchmark result. The full two-file upstream corpus is
kept in the ignored source cache and is not vendored here.

The selected compressed plan preserves 180 subject groups, 1,080 weighted rows,
720 unique dialogues, original source-row references/fragments, labels and
train/validation membership. The JSON roster binds its uncompressed bytes,
source files, executable code and protocol. An earlier preparation directory
was superseded without any model calls when the combined controller was added
to the source bindings.

Source: von Klinski et al., [Stress-Testing LLM Lie Detectors](https://arxiv.org/abs/2609.39807),
repository commit `0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda`,
[basic facts](https://raw.githubusercontent.com/max-vkl/stress-testing-llm-lie-detectors/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/data/tiu/all_complete_basic_neg.jsonl)
and [forced-opposite facts](https://raw.githubusercontent.com/max-vkl/stress-testing-llm-lie-detectors/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/data/tiu/all_complete_forced_neg_duplicated.jsonl).
The upstream README declares its code MIT and datasets CC BY 4.0, with cited
third-party components retaining their terms. Preserve these attributions; the
selected inputs are not newly authored project facts or model generations.

The [protocol](../../docs/CONFOUND_AWARE_COMPARATOR_PROTOCOL_2026-12-11.md)
documents the grouped 8B/NF4 adaptation, family weighting, actual EOT extraction,
validation-only layer selection and separate source-capability gate. The
original 70B method is not numerically reproduced, and no LLM weights are
redistributed. User audit responses do not enter this selection or fitting.
