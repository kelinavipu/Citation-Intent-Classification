import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.data.preprocess import preprocess_df

def evaluate_predictions(y_true, y_pred, y_prob=None, labels=None):
    """Calculate and format metrics for evaluation."""
    accuracy = accuracy_score(y_true, y_pred)
    
    # Calculate macro metrics
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    
    # Calculate per-class metrics
    precision_per, recall_per, f1_per, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=range(len(labels)) if labels else None, zero_division=0
    )
    
    metrics = {
        "accuracy": float(accuracy),
        "macro_precision": float(precision_macro),
        "macro_recall": float(recall_macro),
        "macro_f1": float(f1_macro),
        "per_class": {}
    }
    
    if labels:
        for idx, name in enumerate(labels):
            metrics["per_class"][name] = {
                "precision": float(precision_per[idx]),
                "recall": float(recall_per[idx]),
                "f1": float(f1_per[idx]),
                "support": int(support[idx])
            }
            
    return metrics

def run_baseline_training(config_path: str = "configs/baseline.yaml"):
    config = load_config(config_path)
    set_seed(config.get("seed", 42))
    
    raw_dir = config["data"]["raw_dir"]
    model_dir = config["output"]["model_dir"]
    metrics_dir = config["output"]["metrics_dir"]
    preds_dir = config["output"]["predictions_dir"]
    
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)
    
    # Load data splits
    train_df = pd.read_json(os.path.join(raw_dir, "train.jsonl"), lines=True)
    val_df = pd.read_json(os.path.join(raw_dir, "validation.jsonl"), lines=True)
    test_df = pd.read_json(os.path.join(raw_dir, "test.jsonl"), lines=True)
    
    # Preprocess
    pre_cfg = config["preprocessing"]
    train_df = preprocess_df(
        train_df, 
        lowercase=pre_cfg["lowercase"], 
        replace_markers=pre_cfg["replace_citation_markers"],
        citation_token=pre_cfg["citation_token"]
    )
    val_df = preprocess_df(
        val_df, 
        lowercase=pre_cfg["lowercase"], 
        replace_markers=pre_cfg["replace_citation_markers"],
        citation_token=pre_cfg["citation_token"]
    )
    test_df = preprocess_df(
        test_df, 
        lowercase=pre_cfg["lowercase"], 
        replace_markers=pre_cfg["replace_citation_markers"],
        citation_token=pre_cfg["citation_token"]
    )
    
    # Map labels to integers
    label_map = {"method": 0, "background": 1, "result": 2}
    inv_label_map = {v: k for k, v in label_map.items()}
    class_names = ["method", "background", "result"]
    
    train_labels = train_df["label"].map(label_map).values
    val_labels = val_df["label"].map(label_map).values
    test_labels = test_df["label"].map(label_map).values
    
    # Text representations
    train_texts = train_df["processed_string"].values
    val_texts = val_df["processed_string"].values
    test_texts = test_df["processed_string"].values
    
    # Feature extraction: TF-IDF
    vec_cfg = config["vectorizer"]
    print("Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(vec_cfg["ngram_range"]),
        min_df=vec_cfg["min_df"],
        sublinear_tf=vec_cfg["sublinear_tf"],
        max_features=vec_cfg["max_features"]
    )
    
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)
    X_test = vectorizer.transform(test_texts)
    
    # Save vectorizer
    joblib.dump(vectorizer, os.path.join(model_dir, "tfidf_vectorizer.joblib"))
    
    # Define models
    lr_cfg = config["models"]["logistic_regression"]
    lr_model = LogisticRegression(
        C=lr_cfg["C"],
        max_iter=lr_cfg["max_iter"],
        class_weight=lr_cfg["class_weight"],
        random_state=config["seed"]
    )
    
    svm_cfg = config["models"]["linear_svm"]
    svm_model = LinearSVC(
        C=svm_cfg["C"],
        max_iter=svm_cfg["max_iter"],
        class_weight=svm_cfg["class_weight"],
        random_state=config["seed"]
    )
    
    all_metrics = {}
    
    # 1. Train Logistic Regression
    print("Training Logistic Regression baseline...")
    lr_model.fit(X_train, train_labels)
    joblib.dump(lr_model, os.path.join(model_dir, "logistic_regression.joblib"))
    
    # Evaluate LR
    lr_val_preds = lr_model.predict(X_val)
    lr_test_preds = lr_model.predict(X_test)
    lr_test_probs = lr_model.predict_proba(X_test)
    
    all_metrics["logistic_regression"] = {
        "validation": evaluate_predictions(val_labels, lr_val_preds, labels=class_names),
        "test": evaluate_predictions(test_labels, lr_test_preds, labels=class_names)
    }
    
    # 2. Train Linear SVM
    print("Training Linear SVM baseline...")
    svm_model.fit(X_train, train_labels)
    joblib.dump(svm_model, os.path.join(model_dir, "linear_svm.joblib"))
    
    # Evaluate SVM
    svm_val_preds = svm_model.predict(X_val)
    svm_test_preds = svm_model.predict(X_test)
    
    all_metrics["linear_svm"] = {
        "validation": evaluate_predictions(val_labels, svm_val_preds, labels=class_names),
        "test": evaluate_predictions(test_labels, svm_test_preds, labels=class_names)
    }
    
    # Save Metrics
    metrics_path = os.path.join(metrics_dir, "baseline_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=4)
    print(f"Saved baseline metrics to {metrics_path}")
    
    # Output quick overview
    print("\n=== BASELINE EVALUATION ON TEST SET ===")
    print("Logistic Regression:")
    print(f"  - Accuracy: {all_metrics['logistic_regression']['test']['accuracy']:.4f}")
    print(f"  - Macro F1: {all_metrics['logistic_regression']['test']['macro_f1']:.4f}")
    print("Linear SVM:")
    print(f"  - Accuracy: {all_metrics['linear_svm']['test']['accuracy']:.4f}")
    print(f"  - Macro F1: {all_metrics['linear_svm']['test']['macro_f1']:.4f}")
    print("========================================")
    
    # Save test predictions for further comparison/error analysis
    lr_preds_df = test_df.copy()
    lr_preds_df["true_label_idx"] = test_labels
    lr_preds_df["pred_label_idx"] = lr_test_preds
    lr_preds_df["pred_label"] = lr_preds_df["pred_label_idx"].map(inv_label_map)
    for idx, name in enumerate(class_names):
        lr_preds_df[f"prob_{name}"] = lr_test_probs[:, idx]
        
    lr_preds_df.to_csv(os.path.join(preds_dir, "logistic_regression_test_predictions.csv"), index=False)
    print(f"Saved LR predictions to {preds_dir}/logistic_regression_test_predictions.csv")

if __name__ == "__main__":
    run_baseline_training()
