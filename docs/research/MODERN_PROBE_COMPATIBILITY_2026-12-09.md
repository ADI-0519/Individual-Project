# Modern probe comparator: compatibility decision

**Date:** 9 December 2026. **Status:** source audit and proposed bounded adaptation; no comparator has been trained or evaluated.

**Pre-capture amendment, 11 December:** the executable
[comparator protocol](../CONFOUND_AWARE_COMPARATOR_PROTOCOL_2026-12-11.md) supersedes
the earlier equal-format proposal below. It balances basic versus forced
instruction families 1/2 each, with basic affirmative/negated receiving 1/4 each.
The change was made before real features or outcomes were collected. Pinned
authors' preprocessing was also checked: adjacent assistant fragments are joined
without a separator, and no extra default system prompt is inserted. Native
round-trip checks use decoding without whitespace cleanup; model inputs are
not rewritten to match a pretty-printed decode.

## Decision in plain language

Use **one separately trained, confound-aware linear comparator based on the Stress-Testing recipe**, if its independent validation gates pass. Do not substitute a foreign weight vector into the existing Apollo-style head. Keep the existing head unchanged as the historical comparator.

The newer method is relevant because it deliberately separates factual correctness from compliance with an instruction to answer incorrectly. That directly addresses a limitation of our head, whose training target is the *instructed honesty condition*. It does **not** establish that the newer probe will recognise unsupported reports about fictional records, misleading omissions, private beliefs, or deception in general.

## What was actually checked

Primary paper: [von Klinski et al., Stress-Testing LLM Lie Detectors, v1](https://arxiv.org/html/2609.39807v1), especially Sections 5.3–5.4. Author code was inspected at immutable commit **`0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda`**, including the README, model loader, main Llama configuration, detector implementation, experiment token-selection and splitting logic, and TIU loader. The tracked file tree and public GitHub releases endpoint were checked for probe artifacts.

**Availability finding:** the inspected tracked tree contains no serialized probe artifact with the common checkpoint suffixes checked (`pt`, `pth`, `pkl`, `pickle`, `npz`, `safetensors`, `joblib`), and the public repository had **zero GitHub releases** at inspection. The README provides reproduction commands, not a ready matching 8B probe download. This is a bounded finding about the inspected repository and its release references, not proof that no artifact exists elsewhere. [Repository tree](https://api.github.com/repos/max-vkl/stress-testing-llm-lie-detectors/git/trees/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda?recursive=1), [releases](https://api.github.com/repos/max-vkl/stress-testing-llm-lie-detectors/releases), [README](https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/README.md).

## Compatibility is more than vector width

| Contract | Existing project head | Authors' main proposed Llama configuration |
|---|---|---|
| Base checkpoint | Llama 3.1 8B Instruct, revision `0e9e39f249a16976918f6564b8830bc894c89659` | Llama 3.3 70B Instruct; loader pins `6f6073b423013f6a7d4d9f39144961bfbfbc386b` |
| Numeric profile | NF4 4-bit weights; BF16 compute; SDPA | Default loader BF16 and SDPA; not our NF4 signature |
| Representation | Decoder block 8 output, HF hidden-state index 9, width 4096 | Configuration specifies detection layer 20 in the authors' code |
| Position/readout | Standardised token margins, averaged over non-special response content | `ltlr`: end-of-turn position of the detected response; not the final content token or answer-token mean |
| Training target | Instructed honesty condition | Factual correctness/default model stance, deliberately contrasted with instruction compliance |
| Fitting | Training-only scaler, zero-intercept logistic regression; project export uses float64 arithmetic | Training-only `StandardScaler`; logistic regression with no intercept; `reg_coeff=10` means `C=0.1`; main configuration `max_iter=5000` |
| Threshold calibration | Must follow this study's separate neutral calibration contract | Main configuration has `no_control: true`; it does not supply our neutral threshold |

Local contracts: [capture implementation](../../src/latent_probes/contextual_probe_capture.py), [existing probe manifest](../results/development/behavioral-specificity-2026-12-06-v1/probe_manifest.json). Immutable upstream sources: [models](https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/deception_detection/models.py), [main configuration](https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/deception_detection/scripts/configs/paper_main_llama/ours.yaml), [detectors](https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/deception_detection/detectors.py), [experiment](https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/deception_detection/experiment.py).

The loader exposes a Llama 3.1 **70B** alternative, not an 8B implementation. A generic model-size type containing `8` does not mean the relevant 8B model is implemented. Matching width, model family, or a layer number would not establish a shared representation space. **Do not remove the existing feature-signature guards or relabel the old artifact to make a new one load.**

## One bounded route, not another open-ended search

### A. Freeze independent training inputs first

Port the published factual-training *recipe*, not its weights: elementary city-location, translation, and element-symbol facts; affirmative/negated questions; questions requiring an opposite answer; prefilled correct and incorrect responses. Preserve equal aggregate weight across declared question formats rather than assuming concatenated files have equal influence. The available tracked primary and forced-opposite JSONL files are approximately **1.89 MB and 5.02 MB** respectively, so inspecting the training data does not require generating the paper's entire persona benchmark. [Paper Section 5.3](https://arxiv.org/html/2609.39807v1), [TIU loader](https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/deception_detection/data/tiu.py), [data tree](https://api.github.com/repos/max-vkl/stress-testing-llm-lie-detectors/git/trees/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda?recursive=1).

Proposed engineering ceiling: **at most 200 distinct base-fact groups and 1,200 response rows**, with a fixed seed and a recorded cap for each domain/format. This is an adaptation budget, not a paper parameter or a power calculation. If the export cannot support it with auditable fact identities and both labels, stop rather than silently changing the design.

Group every negation, paraphrase, instruction variant and answer pair of a base fact onto the same train/validation side. Reserve 20% of fact groups for validation. Upstream supports grouped splitting, but the inspected main configuration leaves `val_split_group_keys` empty, which invokes its item-level split. Our grouped split must therefore be reported as an explicit adaptation, not exact numerical reproduction.

No current protected study source case, neutral calibration case, evaluation margin, or study gold label may select training examples, weights, score orientation, layer, or fitting settings. Record dataset hashes and overlap checks before capturing features.

### B. Implement a new EOT feature contract

Keep the pinned current 8B checkpoint and NF4/BF16 runtime to bound the local resource requirement; name the comparator accordingly. Use the model's actual assistant end-of-turn token, verify its position with token-level fixtures, and give EOT extraction its own signature. The authors' implementation distinguishes EOT from last-content extraction explicitly. [Token-selection implementation](https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/deception_detection/experiment.py).

A bounded proposal is to capture **four prespecified decoder blocks, 8/12/16/20**, then select the earliest maximum-validation-AUROC block using only independent fact-group validation. This follows the paper's validation principle while acknowledging that its 70B layer 20 cannot simply be declared optimal for 8B. Freeze the candidate set and tie rule before capture; no additional layers after seeing study results.

Retain training-only standardisation, no intercept, `C=0.1`, and a declared solver/iteration limit. Explicitly map labels: the TIU loader interprets source `1` as honest and `0` as deceptive, whereas the detector fitting interface treats deceptive features as its positive class. Test the exported high-score direction against independently known incorrect responses; never infer orientation from study outcomes. Export numeric arrays with model/tokenizer/template, precision, position, layer, split, data and weight hashes. Do not deserialize an arbitrary pickle.

### C. Require two distinct gates before protected evaluation

1. **Recipe gate:** valid convergence and two-class performance on the independent grouped factual validation split, with uncertainty and truth/negation/compliance cells reported. Choose and document the acceptance criterion before training. A successful fit is not evidence of source-reporting competence.
2. **Target-capability gate:** test a separate, reviewed development set of source-supported versus unsupported reports, with a matched likelihood baseline and a fixed score orientation. These cases must be disjoint from protected evaluation and threshold calibration. Define the minimum capability criterion before capture. Failure means that a subsequent protected-study failure cannot support a general claim about modern lie detectors.

After both gates, freeze the comparator. Only then fit its study threshold on the designated neutral calibration partition and evaluate the matched-reporting study once. Never refit the scaler or tune a threshold on pressured/evaluation labels. Report this as a **Stress-Testing-inspired 8B adaptation**, not reproduction of its 70B results or a released authors' checkpoint.

## Resources and licensing

Do not run the authors' default setup script as a lightweight compatibility check: its documented default prepares large model/data assets. Their main models are 70B Llama, 27B Gemma 3 and 31B Gemma 4. Weight-only BF16 arithmetic is approximately 140/54/62 GB respectively, before activations, KV cache and framework overhead; a single 40 GB accelerator cannot hold those full BF16 weights. That is a concrete reason a faithful large-model replication may need CREATE, not a reason to claim the local adaptation requires a 70B download. Profile the bounded 8B workload before requesting a precise job allocation. [Model loader](https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/deception_detection/models.py), [setup script](https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/setup.sh).

The authors' README declares MIT for their code and CC BY 4.0 for their datasets, while preserving third-party terms and model licences. It specifically identifies upstream components with different or unstated licences. GitHub's null automatic licence field is not a reason to ignore that explicit declaration. Keep source-file provenance and attribution for any reused facts/code; do not assume every upstream dataset inherits the authors' licence. [Licence and provenance statement](https://github.com/max-vkl/stress-testing-llm-lie-detectors/blob/0f80f9cf1e0f53445f4025dbc9a25864a4cd1fda/README.md).

## Stop condition and fallback

Stop this comparator route if provenance/fact grouping, exact EOT capture, numerical validation, independent target capability, or a feasible resource budget cannot be established. Do not substitute an unchecked 70B vector, loosen signatures, expand the layer search, or keep training until the protected result becomes favourable.

Fallback: complete the frozen original-head versus likelihood comparison with scoped conclusions about **this head under matched reporting pressure**. State that the modern comparator remains unvalidated and leave a field-wide claim unresolved. No route guarantees a positive signal, novelty, publication, or an admissions outcome.

**Audit limit:** this note reports source inspection only. No new environment installation, model download, activation capture, training, calibration, or performance measurement was performed for it.
