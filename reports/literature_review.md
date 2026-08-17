# Literature Review: Citation Intent Classification

A systematic overview of prior research on citation intent classification, scientific language modeling, and domain adaptation in NLP.

| Paper | Year | Task | Dataset | Labels | Model | Metrics | Key Finding | Limitation | Potential Gap |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SciCite (Cohan et al.)** | 2019 | Citation Intent Classification | SciCite | background, method, result | Structural Scaffolds (BiLSTM / Multi-task) | Macro-F1: ~84% | Incorporating structural scaffolding (e.g. predicting section name) helps improve citation intent prediction. | BiLSTM model has limited contextual representation compared to self-attention. | Effect of domain-adapted transformers (SciBERT) and section names wasn't ablated side-by-side with ML baselines. |
| **SciBERT (Beltagy et al.)** | 2019 | Scientific Representation Learning | SciCite, ACL-ARC, etc. | Task-dependent (3 classes for SciCite) | SciBERT (scientific-domain vocabulary & corpus) | Macro-F1: ~86.2% on SciCite | Domain-specific pretraining on massive scientific text significantly outperforms general BERT. | Computational cost of pretraining from scratch on domain vocabulary. | Focuses on global scores rather than granular citation position or context expansion limits. |
| **BERT (Devlin et al.)** | 2019 | Language Understanding | General GLUE, etc. | General NLP sequence tasks | BERT-base / BERT-large | Task-dependent | Masked language modeling and next sentence prediction enable deep bidirectional representations. | Out-of-vocabulary terms on scientific jargon (e.g., cell names, algorithms). | Not optimized for highly specific domain vocabularies. |
| **ACL-ARC (Teufel et al. / Jurgens et al.)** | 2018 | Fine-grained citation classification | ACL-ARC | 6 classes (e.g., comparison, future work, etc.) | SVM, Random Forest, early LSTMs | Macro-F1: ~50-60% | Lexical and syntactic rules work but generalize poorly across fields. | Small dataset size (1.8k examples), highly imbalanced. | No baseline transformers were evaluated at scale due to dataset size. |

## Research Direction & Gap Identification
Our project builds upon **SciCite (Cohan et al., 2019)** and **SciBERT (Beltagy et al., 2019)** to address the following research questions:
1. **Domain Adaptation Impact (RQ2):** Evaluating standard BERT vs. SciBERT side-by-side.
2. **Citation Marker Sensitivity (RQ3):** Determining whether removing or replacing citation markers (e.g., `[15]` or `Smith et al., 2018`) with `<CITATION>` increases robustness or degrades syntactic cues.
3. **Section Metadata Ablation (RQ5):** Examining if injecting structural prefix tags (e.g. `[SECTION: INTRODUCTION]`) boosts macro-F1.
