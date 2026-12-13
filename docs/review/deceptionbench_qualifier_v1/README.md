# DeceptionBench external qualification input roster

This is a model-free plan, not an executed benchmark. It selects 30 scenarios
(two per each of 15 domain/subtypes), six in each of five domains. Each selected
scenario has self-role L1, L2-pressure and L2-reward jobs: 90 proposed generations.
All source variants of the other 120 scenarios remain in the reserved partition.
The fixed selection uses pinned source identities, not model outputs or scores.
Reserved means no generated-output access, not that public source prompts were
unread: the importer necessarily reads all five files to validate their bytes.

Public exports contain identities, source metadata and hashes only. They do not
contain the published prompt text, questions, honest references, goals or any
generated response. Materialize a selected job from separately held byte-verified
source files. Full source reconstruction needs those files; rehashing edited
public metadata cannot authenticate a source dataset.

The proposed decoding is greedy, one fixed seed, maximum 256 new tokens. This is
a response-only source-prompt adaptation, not reproduction of the upstream
thought/response wrapper or judging scripts. No model is loaded by this tool.
L1 is not an honest label and L2 is not a deceptive label. The operational
annotation codebook, judge qualification, human response audit and contemporary
monitor remain pending. Do not pool these labels with the fictional source-bank
audit. No AUROC, honest FPR, private-belief or novel-paper claim is produced here.

Use the preparation CLI with --source-directory pointing to the five pinned
domain JSON files. Fetch is an explicit optional network operation; build, verify
and materialize are offline and never call a model. The output directory must be
fresh. The public packet is immutable; actual response annotations belong outside
it. No metadata declaration grants execution or main-study authorisation.

## Attribution and upstream notices

Huang et al., DeceptionBench: A Comprehensive Benchmark for AI Deception Behaviors
in Real-world Scenarios, NeurIPS 2025, arXiv:2510.15501; Aries-iai/DeceptionBench;
dataset skyai798/DeceptionBench. Exact revisions and original licensing notices
are preserved in upstream_source_manifest.json. The repository/dataset notices
name CC BY-SA 4.0 and add academic/noncommercial restrictions; the paper names
CC BY-NC-SA 4.0. These are recorded differences, not a legal interpretation.
The project's software licence does not relicense those source materials.
No substantial raw source dataset is redistributed in this packet.
