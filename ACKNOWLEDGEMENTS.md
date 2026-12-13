# Assistance and attribution

This supervised individual project uses AI assistance for code, literature
review, draft scenarios, tests and documentation. The initial implementation
was prepared with ChatGPT on 18 November 2026. Later agent-assisted reviews and
experiments are identified in the research log and their saved records.

The student is responsible for understanding the implementation, checking its
results and disclosing assistance under the module's rules. Agent judgments
are labelled as such. They are not human annotations or independent human
approval, and this repository does not imply personal authorship of every
generated line of code.

No language-model weights, credentials or private human-review exports are
included. Small project-trained linear-probe artifacts are included where
needed to reproduce published scores. They are not the authors' released 70B
probe weights. The Apollo implementation is an 8B adaptation, not a reproduction
of the complete published experiment.

Third-party datasets and methods retain their own attribution and terms.
The relevant protocols and result releases record their sources, revisions,
licences and permitted interpretation.

## Methodological starting points

- Goldowsky-Dill et al. (2025), [Detecting Strategic Deception with Linear Probes](https://proceedings.mlr.press/v267/goldowsky-dill25a.html). [Authors' code](https://github.com/ApolloResearch/deception-detection).
- Zhu et al. (2024), [Language Models Represent Beliefs of Self and Others](https://proceedings.mlr.press/v235/zhu24o.html).
- [Transformers model outputs](https://huggingface.co/docs/transformers/main_classes/output), [generation](https://huggingface.co/docs/transformers/main_classes/text_generation), and [quantized loading](https://huggingface.co/docs/transformers/quantization/bitsandbytes).

Model use remains subject to each provider's terms. Select a publication/repository licence with the supervisor when preparing a public release; this starter does not make that decision on the student's behalf.

## Suggested research log

For each substantive change, record the date, problem, alternatives considered, chosen approach, relevant source, verification performed and remaining limitation. Distinguish personally designed methods, adapted methods and generated implementation assistance.
