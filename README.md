# Fine-Grained Citation Intent Classification

A research-grade NLP pipeline and interactive diagnostic dashboard for fine-grained citation intent classification in scientific publications.

## Project made by : 
* **Guide:** Dr. Vidya Keshwani
* **Students:** Kelina Vipu Valan, Amir Khan, Enosh Koyande

---

## Problem Statement
Academic literature is growing exponentially (exceeding 3 million publications annually), making manual tracking of scientific developments impossible. Current citation indexing platforms rely purely on quantitative citation counts, treating all citations as equal. This creates three critical research limitations:
1. **Rhetorical Masking:** Conventional coarse intent benchmarks (like SciCite) merge diverse functions under a single `method` label, failing to distinguish between simple method adoption and active method extension.
2. **Syntactic Noise Contamination:** Models parse citation sentences as flat contexts, introducing semantic noise from unrelated adjacent clauses.
3. **Uncertainty Blindness:** Standard sequence classifiers force single-label predictions on boundary text without measuring prediction entropy, making them unable to identify citations with mixed rhetorical intents.

This project addresses these issues by implementing a fine-grained 15-class hierarchical taxonomy powered by fine-tuned SciBERT to perform clausal span attribution, compute prediction entropy, and project citations onto a 2D rhetorical coordinate plane with concentric circular density contours.

---

## Technologies Used

* **Programming Language:** Python 3.14
* **Deep Learning Framework:** PyTorch
* **GPU Acceleration:** Apple Metal Performance Shaders (MPS)
* **Transformer Model:** AllenAI SciBERT (`allenai/scibert_scivocab_uncased`)
* **Model Libraries:** Hugging Face `transformers`
* **Machine Learning Baselines:** Scikit-Learn (TF-IDF Vectorizer, Logistic Regression, Linear SVM)
* **Backend API Server:** Python standard `http.server` library (Port 8080)
* **Frontend Interface:** HTML5, CSS3, Vanilla JavaScript (Inline SVG rendering)
* **Model Serialization:** Joblib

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

## Execution Instructions

Navigate to the project root directory `/Users/kelinavipu/Desktop/Citation Intent Classifier` and follow these steps:

### 1. Setup & Installation
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Ingestion & Fine-Grained Dataset Generation
```bash
# Ingest and validate raw SciCite splits
python3 -m src.data.load_scicite

# Perform leakage check
python3 -m src.data.split

# Generate the 15-class fine-grained dataset
python3 -m src.data.generate_fine_grained_data
```

### 3. Train Baseline Models
```bash
# Train TF-IDF + Logistic Regression/SVM baselines
python3 -m src.baseline.train

# Compile ablation results
python3 -m src.experiments.ablation
```

### 4. Fine-Tune SciBERT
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

### 5. Launch the Web Portal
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
