# Citation Intent Classification

A research-grade NLP pipeline and interactive diagnostic dashboard for fine-grained citation intent classification in scientific publications.

This project implements a transformer-based framework using fine-tuned **SciBERT** (`allenai/scibert_scivocab_uncased`) to classify academic citation contexts. The pipeline maps citations into a 15-class hierarchical taxonomy, performs clausal-level syntactic span attribution, and calculates prediction entropy to diagnose model uncertainty.

## Key Research & Technical Features

* **Domain-Specific Representation:** Fine-tuned `allenai/scibert_scivocab_uncased` model to capture semantic relationships in scientific text.
* **Hierarchical Rhetorical Taxonomy:** Expands the conventional 3-class SciCite benchmark into a 15-class taxonomy grouped under five core families: Methodological, Contextual, Evidential, Evaluative, and Research Positioning.
* **Granular Model Attribution:** Clausal span segmentation isolates and attributes citation intent to specific syntactic segments using active lexical patterns.
* **Uncertainty Diagnostics:** Quantifies classification ambiguity by calculating prediction entropy to identify multi-intent citations.
* **Rhetorical Space Projection:** Projects the citation context's feature density onto a 2D grid with circular density contours to map its distance from core rhetorical clusters.
* **Zero-Dependency Web Portal:** Standalone, lightweight HTTP server and interactive dashboard built using native Python and inline SVG vectors.

---

## Project Structure

```
├── configs/               # YAML configuration files (Coarse and Fine-grained)
│   ├── baseline.yaml
│   ├── scibert.yaml
│   └── scibert_fine.yaml
├── data/                  # Local data storage splits (raw and processed splits)
├── models/                # Saved model checkpoints and metadata
├── outputs/               # Evaluation metrics, predictions, and logs
├── reports/               # Error analysis, literature review, and summaries
├── src/                   # Python package source code
│   ├── taxonomy/          # Label taxonomy and lexical mapping algorithms
│   ├── data/              # Ingestion, validation, preprocessing, and generators
│   ├── baseline/          # TF-IDF + Logistic Regression/SVM baselines
│   ├── transformer/       # SciBERT training and inference API
│   ├── experiments/       # Ablation and experimental matrix compilation
│   ├── analysis/          # Error profiling and diagnostics
│   └── utils/             # Config loaders and reproducibility seed setters
└── app/                   # Web application
    ├── index.html         # Interactive dashboard
    └── server.py          # Zero-dependency HTTP server
```

---

## Setup & Installation

1. **Create and Activate a Virtual Environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install Dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Running the Pipeline

### 1. Ingestion & Fine-Grained Dataset Generation
```bash
# Ingest and validate raw SciCite splits
python3 -m src.data.load_scicite

# Perform leakage check
python3 -m src.data.split

# Generate the 15-class fine-grained dataset
python3 -m src.data.generate_fine_grained_data
```

### 2. Train & Evaluate Baseline Models
```bash
# Train TF-IDF + Logistic Regression/SVM baselines
python3 -m src.baseline.train

# Analyze baseline errors
python3 -m src.analysis.errors

# Compile ablation results
python3 -m src.experiments.ablation
```

### 3. Fine-Tune SciBERT
You can fine-tune either the coarse 3-class SciBERT or the 15-class fine-grained SciBERT:
```bash
# Train coarse SciBERT model (smoke test check)
python3 -m src.transformer.train --config configs/scibert.yaml --smoke-test

# Train coarse SciBERT model (full training)
python3 -m src.transformer.train --config configs/scibert.yaml

# Train fine-grained 15-class SciBERT model (smoke test check)
python3 -m src.transformer.train --config configs/scibert_fine.yaml --smoke-test

# Train fine-grained 15-class SciBERT model (full training)
python3 -m src.transformer.train --config configs/scibert_fine.yaml
```

### 4. Launch the Web Portal
```bash
# Start the HTTP server on port 8080
python3 -m app.server
```
Open http://localhost:8080 in your browser, enter multiple citation contexts on separate lines, and analyze.

---

## References and Citations

If you use this model or code in your work, please cite the following papers:

```bibtex
@inproceedings{Beltagy2019SciBERT,
  title={SciBERT: A Pretrained Language Model for Scientific Text},
  author={Iz Beltagy and Kyle Lo and Arman Cohan},
  booktitle={EMNLP},
  year={2019}
}

@inproceedings{Cohan2019Structural,
  title={Structural Scaffolds for Citation Intent Classification in Scientific Publications},
  author={Arman Cohan and Waleed Ammar and Madeleine van Zuylen and Sebastian Kohlmeier},
  booktitle={NAACL},
  year={2019}
}
```
