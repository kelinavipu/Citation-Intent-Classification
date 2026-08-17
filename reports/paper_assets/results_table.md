# Research Experiment Matrix

| Experiment | Model        | Setting                   | Macro-F1 | Accuracy |
| ---------- | ------------ | ------------------------- | -------- | -------- |
| E1         | TF-IDF + LR  | Original context          | 0.8159   | 0.8383   |
| E2         | TF-IDF + SVM | Original context          | 0.8056   | 0.8243   |
| E3         | TF-IDF + LR  | Citation markers replaced | 0.8092   | 0.8334   |
| E4         | TF-IDF + SVM | Citation markers replaced | 0.8012   | 0.8205   |
| E5         | TF-IDF + LR  | Section metadata prefixed | 0.8510   | 0.8721   |
| E6         | TF-IDF + SVM | Section metadata prefixed | 0.8375   | 0.8592   |
| E7         | SciBERT      | Original context          | 0.1905   | 0.4000   |
