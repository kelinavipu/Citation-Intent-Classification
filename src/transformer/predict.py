import os
import torch
import joblib
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class CitationClassifier:
    """Singleton wrapper to load the classifier once and reuse it for predictions."""
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(CitationClassifier, cls).__new__(cls)
            cls._instance.initialized = False
        return cls._instance

    def __init__(self, model_dir: str = "models/scibert", baseline_dir: str = "models/baseline"):
        if self.initialized:
            return
            
        import json
        self.baseline_dir = baseline_dir
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        
        # Check if fine-grained SciBERT is trained and saved first
        fine_metadata = "models/scibert_fine/model_metadata.json"
        coarse_metadata = "models/scibert/model_metadata.json"
        
        if os.path.exists(fine_metadata):
            print(f"Loading Fine-Grained SciBERT classifier from models/scibert_fine on device {self.device.upper()}...")
            self.model_type = "scibert"
            self.model_dir = "models/scibert_fine"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self.model.to(self.device)
            self.model.eval()
            with open(fine_metadata, 'r') as f:
                meta = json.load(f)
                self.class_names = meta.get("labels", [])
        elif os.path.exists(coarse_metadata):
            print(f"Loading Coarse SciBERT classifier from models/scibert on device {self.device.upper()}...")
            self.model_type = "scibert"
            self.model_dir = "models/scibert"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self.model.to(self.device)
            self.model.eval()
            with open(coarse_metadata, 'r') as f:
                meta = json.load(f)
                self.class_names = meta.get("labels", ["method", "background", "result"])
        else:
            # Fallback to Baseline Logistic Regression
            lr_path = os.path.join(self.baseline_dir, "logistic_regression.joblib")
            tfidf_path = os.path.join(self.baseline_dir, "tfidf_vectorizer.joblib")
            self.class_names = ["method", "background", "result"]
            
            if os.path.exists(lr_path) and os.path.exists(tfidf_path):
                print(f"SciBERT not found. Falling back to TF-IDF + Logistic Regression baseline...")
                self.model_type = "baseline"
                self.vectorizer = joblib.load(tfidf_path)
                self.model = joblib.load(lr_path)
            else:
                self.model_type = None
                print("Warning: No models found! Run baseline/transformer training first.")
                
        self.initialized = True

    def predict(self, text: str) -> dict:
        if self.model_type is None:
            raise RuntimeError("No model loaded. Train baselines or fine-tune SciBERT first.")
            
        # Dynamic import to avoid circular dependencies
        from src.taxonomy.mapping import FINE_TO_COARSE, FINE_TO_FAMILY, extract_evidence_spans
        import math
            
        if self.model_type == "scibert":
            inputs = self.tokenizer(
                text,
                max_length=256,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                
            pred_idx = np.argmax(probs)
            label = self.class_names[pred_idx]
            confidence = float(probs[pred_idx])
            
            probabilities = {name: float(probs[i]) for i, name in enumerate(self.class_names)}
            
        else:  # TF-IDF + Logistic Regression baseline
            features = self.vectorizer.transform([text])
            probs = self.model.predict_proba(features).squeeze(0)
            
            pred_idx = np.argmax(probs)
            label = self.class_names[pred_idx]
            confidence = float(probs[pred_idx])
            
            probabilities = {name: float(probs[i]) for i, name in enumerate(self.class_names)}
            
        # 1. Calculate Prediction Entropy
        entropy = 0.0
        for p in probs:
            if p > 0.0:
                entropy -= p * math.log2(p)
                
        # 2. Extract Evidence Spans
        spans = extract_evidence_spans(text)
        
        # 3. Group subcategory probabilities into family categories
        family_probabilities = {
            "Methodological": 0.0,
            "Contextual": 0.0,
            "Evidential": 0.0,
            "Evaluative": 0.0,
            "Research Positioning": 0.0
        }
        
        if len(self.class_names) == 15:
            for name, val in probabilities.items():
                fam = FINE_TO_FAMILY.get(name, "Contextual")
                family_probabilities[fam] += val
        else:
            # Map coarse categories directly to parent families
            for name, val in probabilities.items():
                if name == "method":
                    family_probabilities["Methodological"] = val
                elif name == "background":
                    family_probabilities["Contextual"] = val
                elif name == "result":
                    family_probabilities["Evidential"] = val
                    
        # 4. Generate Narrative Interpretation
        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        top_name, top_val = sorted_probs[0]
        sec_name, sec_val = sorted_probs[1] if len(sorted_probs) > 1 else (None, 0.0)
        
        def get_fam_adj(lbl):
            if len(self.class_names) == 15:
                fam = FINE_TO_FAMILY.get(lbl, "Contextual")
            else:
                fam = "Methodological" if lbl == "method" else ("Contextual" if lbl == "background" else "Evidential")
            return fam.lower()
            
        interpretation = f"The citation primarily functions as a {get_fam_adj(top_name)} reference, classified as {top_name.replace('_', ' ').lower()}."
        
        if sec_val > 0.15:
            interpretation += f" Secondary characteristics suggest a {get_fam_adj(sec_name)} role associated with {sec_name.replace('_', ' ').lower()}."
            
        if len(self.class_names) == 15:
            coarse_lbl = FINE_TO_COARSE.get(label, "background")
            interpretation += f" Under a conventional 3-class taxonomy, this citation would be broadly categorized as {coarse_lbl.upper()}, masking these fine-grained distinctions."
            
        return {
            "label": label,
            "confidence": confidence,
            "probabilities": probabilities,
            "entropy": float(entropy),
            "spans": spans,
            "coarse_mapping": FINE_TO_COARSE.get(label, label) if len(self.class_names) == 15 else label,
            "family_probabilities": family_probabilities,
            "interpretation": interpretation,
            "model_used": "Fine-Grained SciBERT" if (self.model_type == "scibert" and len(self.class_names) == 15) else (
                "Coarse SciBERT" if self.model_type == "scibert" else "TF-IDF + Logistic Regression Baseline"
            )
        }

def predict_citation_intent(text: str) -> dict:
    """Reusable API function to classify a citation context."""
    classifier = CitationClassifier()
    return classifier.predict(text)
