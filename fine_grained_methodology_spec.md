# Technical Specification and Methodology for Fine-Grained Citation Intent Classification

## Abstract and Scope
This document outlines the technical specification and computational methodology for the Fine-Grained Citation Intent Classification framework. The objective of this project is to address the limitations of coarse-grained citation intent schemas (such as the three-class SciCite benchmark) by defining, mapping, training, and diagnosing a hierarchical 15-class rhetorical taxonomy. The system incorporates lexical rule mappings, traditional machine learning baselines, domain-specific transformer fine-tuning, clausal attribution parsers, and prediction entropy uncertainty analysis.

---

## 1. Rhetorical Taxonomy and Crosswalk mapping

The framework defines a hierarchical taxonomy containing 15 distinct rhetorical citation subcategories grouped under 5 primary structural families.

### 1.1 Structural Families and Subcategories
1. **Contextual (Family: Contextual)**
   * `BACKGROUND`: The cited work establishes general background context or outlines the current state of domain knowledge.
   * `HISTORICAL_ORIGIN`: The citation references the original source or pioneer of a concept, algorithm, or research direction.
   * `THEORETICAL_FOUNDATION`: The citation provides the theoretical framework, mathematical axioms, or conceptual principles on which the current research is built.
2. **Methodological (Family: Methodological)**
   * `METHOD_ADOPTION`: The current study directly implements, uses, or adopts a specific method, architecture, or algorithm from the cited work.
   * `METHOD_DESCRIPTION`: The citation is used solely to describe an existing technique, approach, or standard operation.
   * `METHOD_EXTENSION`: The current study builds upon, modifies, or extends the methodological framework of the cited paper.
   * `DATASET_RESOURCE`: The citation references a specific dataset, corpus, benchmark, software library, API, or pretrained model checkpoint.
3. **Evidential (Family: Evidential)**
   * `SUPPORTING_EVIDENCE`: The cited work reports results or observations that support, validate, or align with the assertions made in the current study.
   * `CONTRADICTORY_EVIDENCE`: The cited work reports findings that differ from or contradict the observations in the current study.
   * `RESULT_COMPARISON`: The study directly compares its numerical results or experimental outcomes with the cited work.
4. **Evaluative (Family: Evaluative)**
   * `AGREEMENT`: The authors explicitly state their agreement or alignment with the findings, claims, or hypotheses of the cited work.
   * `CRITICISM_LIMITATION`: The citation identifies a limitation, assumption, structural weakness, or flaw in the cited study.
5. **Research Positioning (Family: Research Positioning)**
   * `MOTIVATION`: The cited study is referenced as the direct justification or motivating factor for launching the current study.
   * `RESEARCH_GAP`: The citation highlights an unaddressed limitation or missing piece in the literature that the current study aims to resolve.
   * `FUTURE_DIRECTION`: The cited work is referenced during discussions of future research steps, extensions, or open questions.

### 1.2 Taxonomy Crosswalk Mapping
To maintain compatibility with standard coarse-grained evaluation sets, the 15 fine-grained labels map to the 3 coarse SciCite categories (Method, Background, Result) as follows:

| Fine-Grained Label | Primary Family | Coarse SciCite Class |
|:---|:---|:---|
| `BACKGROUND` | Contextual | background |
| `HISTORICAL_ORIGIN` | Contextual | background |
| `THEORETICAL_FOUNDATION` | Contextual | background |
| `METHOD_ADOPTION` | Methodological | method |
| `METHOD_DESCRIPTION` | Methodological | method |
| `METHOD_EXTENSION` | Methodological | method |
| `DATASET_RESOURCE` | Methodological | method |
| `SUPPORTING_EVIDENCE` | Evidential | result |
| `CONTRADICTORY_EVIDENCE` | Evidential | result |
| `RESULT_COMPARISON` | Evidential | result |
| `AGREEMENT` | Evaluative | result |
| `CRITICISM_LIMITATION` | Evaluative | background |
| `MOTIVATION` | Research Positioning | background |
| `RESEARCH_GAP` | Research Positioning | background |
| `FUTURE_DIRECTION` | Research Positioning | background |

---

## 2. Data Engineering & Preprocessing Pipeline

### 2.1 Ingestion and Validation
The source corpus is the SciCite dataset, consisting of citation contexts extracted from scientific articles. The ingestion pipeline downloads the raw splits directly from AWS S3, bypassing deprecated library wrappers. Data validation checks ensure schema integrity (checking for required keys: `string`, `label`, `citationStartOffset`, `citationEndOffset`, `paperId`).

### 2.2 Paper-Level Leakage Check
To verify experimental validity, the pipeline checks for overlap of paper identifiers across the dataset splits. Let $P_{train}$ and $P_{test}$ represent the set of unique citing paper IDs in the training and testing splits respectively. The leakage index is verified by checking the intersection:
$$\mathcal{L} = P_{train} \cap P_{test}$$
The pipeline flags any citing paper ID that exists in multiple splits to prevent metadata leakage.

### 2.3 Text Normalization and Citation Masking
For each citation context string, the preprocessing module executes:
1. **Whitespace Cleaning:** Collapsing multiple spaces, newlines, and tab structures.
2. **Case Folding:** Lowercasing text (for the uncased SciBERT model).
3. **Citation Anchor Masking:** The text slice corresponding to the citation character indices $[s, e]$ (defined by `citationStartOffset` and `citationEndOffset`) is replaced with a standard anchor token:
$$\text{string}_{masked} = \text{string}[0:s] + \text{"<CITATION>"} + \text{string}[e:\text{len}(\text{string})]$$
*Justification:* Masking prevents models from learning superficial biases associated with specific citation styles (e.g., year of publication, specific author names, or bracket styles) and forces the models to capture the surrounding verbs, nouns, and discourse connectors.

---

## 3. Lexical Mapping and Clausal Segmentation

### 3.1 Clausal Segmentation
Complex citation sentences often contain multiple clauses performing different rhetorical roles. The syntactic parser segments input sentences into clauses using punctuation boundaries and coordinating or subordinating conjunctions:
$$\text{delimiters} = \{ \text{","}, \text{";"}, \text{"and"}, \text{"but"}, \text{"while"}, \text{"although"}, \text{"whereas"} \}$$
The string is split on these boundaries to isolate text spans.

### 3.2 Lexical Pattern Mapping
The heuristic mappings map coarse-labeled sentences to the 15 fine-grained subcategories by matching specific regular expression matrices over the split clauses. The lexical matcher compiles 14 regular expression patterns corresponding to syntactic markers. Example markers include:
$$\text{Pattern}_{\text{METHOD\_EXTENSION}} = \text{Matches}(\text{“extend”}, \text{“build upon”}, \text{“extension of”}, \text{“improving on”})$$
$$\text{Pattern}_{\text{RESEARCH\_GAP}} = \text{Matches}(\text{“unaddressed”}, \text{“lacks”}, \text{“few studies”}, \text{“remains open”})$$

If a clause matches a specific pattern, that segment is labeled with the fine-grained category. If no pattern matches, the subcategory falls back to the default mappings of the parent SciCite class (e.g., a Method citation defaults to `METHOD_ADOPTION`).

---

## 4. Model Architectures and Formulations

The pipeline trains two levels of classifiers: a classical machine learning baseline and a deep transformer model.

### 4.1 Classical Baseline: TF-IDF + Logistic Regression / SVM
The text is vectorized using a Term Frequency-Inverse Document Frequency (TF-IDF) representation.
For a term $t$ in a document $d$ within a corpus $D$:
$$\text{tf-idf}(t, d, D) = \text{tf}(t, d) \times \log\left(\frac{|D|}{1 + |\{d \in D : t \in d\}|}\right)$$
* **N-gram Range:** Unigrams, bigrams, and trigrams ($[1, 3]$) are extracted to capture multi-word lexical constructs (e.g., `based on`, `shown in`).
* **Logistic Regression:** Optimizes multinomial cross-entropy loss with L2 regularization:
$$\min_{\mathbf{w}} \sum_{i=1}^{N} \log \left( 1 + \exp(-y_i \mathbf{w}^T \mathbf{x}_i) \right) + \frac{1}{2} \lambda \|\mathbf{w}\|_2^2$$
* **Linear SVM:** Optimizes a linear soft-margin hinge loss objective:
$$\min_{\mathbf{w}, b} \frac{1}{2} \|\mathbf{w}\|_2^2 + C \sum_{i=1}^{N} \max\left(0, 1 - y_i(\mathbf{w}^T \mathbf{x}_i + b)\right)$$

### 4.2 Deep Learning Classifier: SciBERT
* **Model Checkpoint:** `allenai/scibert_scivocab_uncased`.
* **Vocabulary:** Uses `scivocab` consisting of 310,000 sub-word tokens optimized specifically for scientific syntax.
* **Architecture:** 12 transformer layers, 768 hidden units, 12 attention heads, and a classification layer mapping the pooled `[CLS]` token contextual vector to the output taxonomy dimension.
* **Loss Function:** Categorical Cross-Entropy Loss:
$$\mathcal{L}_{CE} = -\sum_{k=1}^{K} y_k \log \hat{y}_k$$
Where $y_k$ is the binary indicator for class $k$, and $\hat{y}_k$ is the Softmax probability output of the classification layer:
$$\hat{y}_k = \frac{\exp(z_k)}{\sum_{j=1}^{K} \exp(z_j)}$$
* **Hyperparameters:**
  * Epochs: 3
  * Learning Rate: $2.0 \times 10^{-5}$
  * Weight Decay: $0.01$
  * Batch Size: 8
  * Warmup Steps: Determined dynamically via a $0.1$ warmup ratio.
  * Optimizer: AdamW (Adam with Weight Decay).

---

## 5. Prediction Ambiguity and Uncertainty Diagnostics

The pipeline calculates the uncertainty of each prediction to identify mixed-intent citation sentences.

### 5.1 Prediction Entropy
The prediction uncertainty is quantified using the Shannon Entropy $H(P)$ of the model's Softmax output distribution:
$$H(P) = -\sum_{i=1}^{K} P(y_i | \mathbf{x}) \log_2 P(y_i | \mathbf{x})$$
Where $K$ is the number of classes (15 for fine-grained, 3 for coarse), and $P(y_i | \mathbf{x})$ is the model's predicted probability for class $y_i$ given input context $\mathbf{x}$.
* **Low Ambiguity:** $H(P) < 1.0$. The probability is concentrated on a single class, indicating a single dominant rhetorical role.
* **High Ambiguity / Multi-Intent:** $H(P) \ge 1.0$. The probability is distributed across multiple classes, indicating that the citation context displays characteristics of multiple rhetorical intents.

---

## 6. Rhetorical Coordinates and Spatial Projections

For visualization, the probability vectors are projected onto a 2D coordinate plane with concentric contour circles.

### 6.1 Barycentric Cluster Coordinate Projections
The coordinates $(x_{coord}, y_{coord})$ are computed by taking the weighted average of pre-defined coordinate centroids for the five core rhetorical families:
* Methodological ($\mathbf{c}_{method} = (-1.8, 1.8)$)
* Contextual ($\mathbf{c}_{context} = (1.8, -1.8)$)
* Evidential ($\mathbf{c}_{evidence} = (1.8, 1.8)$)
* Evaluative ($\mathbf{c}_{eval} = (-1.8, -1.8)$)
* Research Positioning ($\mathbf{c}_{pos} = (0.0, 0.0)$)

The coordinates are calculated as follows:
$$x_{coord} = \sum_{f \in \text{Families}} P(f) \cdot x_{\mathbf{c}_f}$$
$$y_{coord} = \sum_{f \in \text{Families}} P(f) \cdot y_{\mathbf{c}_f}$$
Where $P(f)$ represents the aggregated probability of family $f$ (computed by summing the child probabilities). These coordinates are scaled and rendered on an SVG grid from -3 to 3.

### 6.2 Labeled Concentric Density Contours
To indicate localized presence and density, concentric circular contour lines are drawn around the active coordinates:
$$\text{Contour}_k = \{ (x, y) : (x - x_{coord})^2 + (y - y_{coord})^2 = r_k^2 \}$$
For $k \in \{1, 2, 3, 4, 5\}$, the radii are scaled to $r_k \in \{16, 31, 46, 61, 76\}$ pixels. This provides the concentric circular contour lines labeled 1 to 5 to indicate where the primary features are most highly present in the semantic space.
