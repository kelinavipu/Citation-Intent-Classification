import os
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.data.preprocess import preprocess_df
from src.transformer.dataset import SciCiteDataset

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    
    # Calculate macro metrics
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, preds, average='macro', zero_division=0
    )
    acc = accuracy_score(labels, preds)
    
    results = {
        "accuracy": float(acc),
        "macro_precision": float(precision_macro),
        "macro_recall": float(macro_recall) if 'macro_recall' in locals() else float(recall_macro),
        "macro_f1": float(f1_macro),
    }
    return results

def get_device():
    """Detect GPU (CUDA/MPS) or fall back to CPU."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def train_scibert(config_path: str = "configs/scibert.yaml", smoke_test: bool = False):
    config = load_config(config_path)
    seed = config.get("seed", 42)
    set_seed(seed)
    
    device = get_device()
    print(f"Using device: {device.upper()}")
    
    raw_dir = "data/raw"
    model_dir = config["output"]["model_dir"]
    metrics_dir = config["output"]["metrics_dir"]
    preds_dir = config["output"]["predictions_dir"]
    logs_dir = config["output"]["logs_dir"]
    
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    
    # Load raw or processed fine-grained data dynamically
    dataset_name = config["dataset"]["name"]
    is_fine_grained = (dataset_name == "fine_grained")
    
    if is_fine_grained:
        data_dir = "data/processed"
        train_path = os.path.join(data_dir, "train_fine.jsonl")
        val_path = os.path.join(data_dir, "validation_fine.jsonl")
        test_path = os.path.join(data_dir, "test_fine.jsonl")
        label_col = "fine_label"
    else:
        data_dir = "data/raw"
        train_path = os.path.join(data_dir, "train.jsonl")
        val_path = os.path.join(data_dir, "validation.jsonl")
        test_path = os.path.join(data_dir, "test.jsonl")
        label_col = "label"
        
    print(f"Loading dataset from: {train_path}")
    train_df = pd.read_json(train_path, lines=True)
    val_df = pd.read_json(val_path, lines=True)
    test_df = pd.read_json(test_path, lines=True)
    
    if smoke_test:
        print("!!! RUNNING IN SMOKE TEST MODE (Using small subsets of data) !!!")
        train_df = train_df.head(20)
        val_df = val_df.head(10)
        test_df = test_df.head(10)
        config["training"]["epochs"] = 1
        config["training"]["train_batch_size"] = 2
        config["training"]["eval_batch_size"] = 2
        
    # Preprocess texts
    pre_cfg = config.get("preprocessing", {})
    replace_markers = pre_cfg.get("replace_citation_markers", False)
    citation_token = pre_cfg.get("citation_token", "<CITATION>")
    lowercase = pre_cfg.get("lowercase", False)
    use_section = pre_cfg.get("use_section_metadata", False)
    
    print(f"Preprocessing flags: lowercase={lowercase}, replace_markers={replace_markers}, use_section_metadata={use_section}")
    
    train_df = preprocess_df(train_df, lowercase=lowercase, replace_markers=replace_markers, citation_token=citation_token)
    val_df = preprocess_df(val_df, lowercase=lowercase, replace_markers=replace_markers, citation_token=citation_token)
    test_df = preprocess_df(test_df, lowercase=lowercase, replace_markers=replace_markers, citation_token=citation_token)
    
    if use_section:
        def prefix_section(df):
            df = df.copy()
            df['processed_string'] = df.apply(
                lambda r: f"[SECTION: {str(r.get('sectionName', 'Unknown')).upper()}] {r['processed_string']}", 
                axis=1
            )
            return df
        train_df = prefix_section(train_df)
        val_df = prefix_section(val_df)
        test_df = prefix_section(test_df)
    
    label_map = config["dataset"]["label_map"]
    inv_label_map = {int(v): k for k, v in label_map.items()}
    class_names = sorted(list(label_map.keys()), key=lambda x: label_map[x])
    
    train_labels = train_df[label_col].map(label_map).values
    val_labels = val_df[label_col].map(label_map).values
    test_labels = test_df[label_col].map(label_map).values
    
    # Initialize tokenizer and model
    model_name = config["model"]["name"]
    print(f"Loading SciBERT Tokenizer from '{model_name}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Check max length truncation rate
    max_len = config["model"]["max_length"]
    exceeds_max_len = sum(len(tokenizer.tokenize(text)) > max_len for text in train_df["processed_string"].values)
    truncation_rate = (exceeds_max_len / len(train_df)) * 100
    print(f"Truncation Rate check (sequences exceeding {max_len} tokens): {truncation_rate:.2f}% ({exceeds_max_len} / {len(train_df)} examples)")
    
    # Datasets
    train_dataset = SciCiteDataset(train_df["processed_string"].values, train_labels, tokenizer, max_length=max_len)
    val_dataset = SciCiteDataset(val_df["processed_string"].values, val_labels, tokenizer, max_length=max_len)
    test_dataset = SciCiteDataset(test_df["processed_string"].values, test_labels, tokenizer, max_length=max_len)
    
    print(f"Loading SciBERT Model from '{model_name}'...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=config["model"]["num_labels"]
    )
    
    # Check device support
    model.to(device)
    
    # Set TensorBoard logging directory via environment variable in v5
    os.environ["TENSORBOARD_LOGGING_DIR"] = logs_dir
    
    # Training Arguments
    train_cfg = config["training"]
    training_args = TrainingArguments(
        output_dir=os.path.join(model_dir, "checkpoints"),
        learning_rate=float(train_cfg["learning_rate"]),
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["train_batch_size"],
        per_device_eval_batch_size=train_cfg["eval_batch_size"],
        weight_decay=train_cfg["weight_decay"],
        warmup_steps=train_cfg["warmup_ratio"],  # Float in v5 behaves as ratio
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        fp16=train_cfg["fp16"] if device == "cuda" else False,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=train_cfg["metric_for_best_model"],
        greater_is_better=train_cfg["greater_is_better"],
        logging_steps=10,
        report_to="none",
        use_cpu=(device == "cpu"),
        seed=seed
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )
    
    # Train
    print("Starting SciBERT fine-tuning...")
    start_time = time.time()
    trainer.train()
    training_duration = time.time() - start_time
    print(f"Training completed in {training_duration:.2f} seconds.")
    
    # Save the Best Model
    print(f"Saving best model to '{model_dir}'...")
    trainer.save_model(model_dir)
    tokenizer.save_pretrained(model_dir)
    
    # Save metadata JSON
    metadata = {
        "base_model": model_name,
        "dataset": config["dataset"]["name"],
        "num_labels": config["model"]["num_labels"],
        "labels": class_names,
        "seed": seed,
        "max_length": max_len,
        "training_duration_seconds": training_duration,
        "device_used": device,
        "smoke_test": smoke_test
    }
    metadata_path = os.path.join(model_dir, "model_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
        
    # Evaluate best model on test split
    print("Evaluating best model on test set...")
    eval_results = trainer.evaluate(test_dataset)
    
    # Generate predictions on test set
    print("Generating predictions on test set...")
    test_preds = trainer.predict(test_dataset)
    logits = test_preds.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    pred_labels = np.argmax(logits, axis=-1)
    
    # Calculate per-class metrics dynamically
    precision_per, recall_per, f1_per, support = precision_recall_fscore_support(
        test_labels, pred_labels, average=None, labels=range(len(class_names)), zero_division=0
    )
    
    test_metrics = {
        "accuracy": eval_results["eval_accuracy"],
        "macro_precision": eval_results["eval_macro_precision"],
        "macro_recall": eval_results["eval_macro_recall"],
        "macro_f1": eval_results["eval_macro_f1"],
        "per_class": {}
    }
    
    for idx, name in enumerate(class_names):
        test_metrics["per_class"][name] = {
            "precision": float(precision_per[idx]),
            "recall": float(recall_per[idx]),
            "f1": float(f1_per[idx]),
            "support": int(support[idx])
        }
    
    metrics_path = os.path.join(metrics_dir, "scibert_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(test_metrics, f, indent=4)
    print(f"Saved test metrics to {metrics_path}")
    
    test_df_preds = test_df.copy()
    test_df_preds["true_label_idx"] = test_labels
    test_df_preds["pred_label_idx"] = pred_labels
    test_df_preds["pred_label"] = test_df_preds["pred_label_idx"].map(inv_label_map)
    for idx, name in enumerate(class_names):
        test_df_preds[f"prob_{name}"] = probs[:, idx]
        
    test_df_preds.to_csv(os.path.join(preds_dir, "scibert_test_predictions.csv"), index=False)
    print(f"Saved test predictions to {preds_dir}/scibert_test_predictions.csv")
    
    # Clean checkpoints to save disk space
    import shutil
    chkpt_dir = os.path.join(model_dir, "checkpoints")
    if os.path.exists(chkpt_dir):
        shutil.rmtree(chkpt_dir)
        print("Cleaned up checkpoints directory.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/scibert.yaml", help="Path to config file")
    parser.add_argument("--smoke-test", action="store_true", help="Run a quick smoke test on 1 epoch")
    args = parser.parse_args()
    
    train_scibert(config_path=args.config, smoke_test=args.smoke_test)
