import os
import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.data.preprocess import preprocess_df

def run_tfidf_ablation(raw_dir="data/raw", lowercase=True, replace_markers=False, use_section=False):
    """Train and evaluate TF-IDF baseline under a specific ablation setup."""
    train_df = pd.read_json(os.path.join(raw_dir, "train.jsonl"), lines=True)
    test_df = pd.read_json(os.path.join(raw_dir, "test.jsonl"), lines=True)
    
    # Preprocess
    train_df = preprocess_df(train_df, lowercase=lowercase, replace_markers=replace_markers, citation_token="<CITATION>")
    test_df = preprocess_df(test_df, lowercase=lowercase, replace_markers=replace_markers, citation_token="<CITATION>")
    
    # Add section metadata if enabled
    if use_section:
        def prefix_sec(df):
            df = df.copy()
            df['processed_string'] = df.apply(
                lambda r: f"[SECTION: {str(r.get('sectionName', 'Unknown')).upper()}] {r['processed_string']}", 
                axis=1
            )
            return df
        train_df = prefix_sec(train_df)
        test_df = prefix_sec(test_df)
        
    label_map = {"method": 0, "background": 1, "result": 2}
    train_labels = train_df["label"].map(label_map).values
    test_labels = test_df["label"].map(label_map).values
    
    train_texts = train_df["processed_string"].values
    test_texts = test_df["processed_string"].values
    
    # Extract features
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=10000)
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    
    # Train Logistic Regression
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(X_train, train_labels)
    lr_preds = lr.predict(X_test)
    
    lr_acc = accuracy_score(test_labels, lr_preds)
    _, _, lr_f1, _ = precision_recall_fscore_support(test_labels, lr_preds, average='macro', zero_division=0)
    
    # Train SVM
    svm = LinearSVC(C=1.0, max_iter=2000, random_state=42)
    svm.fit(X_train, train_labels)
    svm_preds = svm.predict(X_test)
    
    svm_acc = accuracy_score(test_labels, svm_preds)
    _, _, svm_f1, _ = precision_recall_fscore_support(test_labels, svm_preds, average='macro', zero_division=0)
    
    return {
        "lr_accuracy": float(lr_acc),
        "lr_macro_f1": float(lr_f1),
        "svm_accuracy": float(svm_acc),
        "svm_macro_f1": float(svm_f1)
    }

def compile_results(reports_dir="reports", metrics_dir="outputs/metrics"):
    """
    Compile all experimental results into a summary CSV and paper assets.
    Reads SciBERT metrics if they have been generated.
    """
    os.makedirs(reports_dir, exist_ok=True)
    assets_dir = os.path.join(reports_dir, "paper_assets")
    os.makedirs(assets_dir, exist_ok=True)
    
    print("\nRunning baseline experimental variations...")
    # E1: Original Baselines
    res_orig = run_tfidf_ablation(replace_markers=False, use_section=False)
    # E2: Citation markers replaced
    res_marker = run_tfidf_ablation(replace_markers=True, use_section=False)
    # E3: Section metadata added
    res_section = run_tfidf_ablation(replace_markers=False, use_section=True)
    
    # Check if SciBERT results are saved
    scibert_metrics_path = os.path.join(metrics_dir, "scibert_metrics.json")
    scibert_f1, scibert_acc = "N/A", "N/A"
    
    if os.path.exists(scibert_metrics_path):
        try:
            with open(scibert_metrics_path, 'r') as f:
                scibert_data = json.load(f)
                scibert_f1 = f"{scibert_data['macro_f1']:.4f}"
                scibert_acc = f"{scibert_data['accuracy']:.4f}"
        except Exception as e:
            print(f"Error reading SciBERT metrics: {e}")
            
    # Build the experiment matrix
    rows = [
        {"Experiment": "E1", "Model": "TF-IDF + LR", "Setting": "Original context", "Macro-F1": f"{res_orig['lr_macro_f1']:.4f}", "Accuracy": f"{res_orig['lr_accuracy']:.4f}"},
        {"Experiment": "E2", "Model": "TF-IDF + SVM", "Setting": "Original context", "Macro-F1": f"{res_orig['svm_macro_f1']:.4f}", "Accuracy": f"{res_orig['svm_accuracy']:.4f}"},
        {"Experiment": "E3", "Model": "TF-IDF + LR", "Setting": "Citation markers replaced", "Macro-F1": f"{res_marker['lr_macro_f1']:.4f}", "Accuracy": f"{res_marker['lr_accuracy']:.4f}"},
        {"Experiment": "E4", "Model": "TF-IDF + SVM", "Setting": "Citation markers replaced", "Macro-F1": f"{res_marker['svm_macro_f1']:.4f}", "Accuracy": f"{res_marker['svm_accuracy']:.4f}"},
        {"Experiment": "E5", "Model": "TF-IDF + LR", "Setting": "Section metadata prefixed", "Macro-F1": f"{res_section['lr_macro_f1']:.4f}", "Accuracy": f"{res_section['lr_accuracy']:.4f}"},
        {"Experiment": "E6", "Model": "TF-IDF + SVM", "Setting": "Section metadata prefixed", "Macro-F1": f"{res_section['svm_macro_f1']:.4f}", "Accuracy": f"{res_section['svm_accuracy']:.4f}"},
        {"Experiment": "E7", "Model": "SciBERT", "Setting": "Original context", "Macro-F1": scibert_f1, "Accuracy": scibert_acc}
    ]
    
    df_results = pd.DataFrame(rows)
    df_results.to_csv(os.path.join(reports_dir, "experiment_summary.csv"), index=False)
    print(f"Saved results summary to {reports_dir}/experiment_summary.csv")
    
    # Save as Markdown Table
    headers = list(df_results.columns)
    widths = [max(df_results[col].astype(str).map(len).max(), len(col)) for col in df_results.columns]
    header_row = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |"
    separator_row = "| " + " | ".join("-" * w for w in widths) + " |"
    data_rows = []
    for _, row in df_results.iterrows():
        row_str = "| " + " | ".join(str(val).ljust(w) for val, w in zip(row.values, widths)) + " |"
        data_rows.append(row_str)
    md_table = "\n".join([header_row, separator_row] + data_rows)
    
    with open(os.path.join(assets_dir, "results_table.md"), 'w') as f:
        f.write("# Research Experiment Matrix\n\n")
        f.write(md_table)
        f.write("\n")
    print(f"Saved results Markdown table to {assets_dir}/results_table.md")
    
    # Save as LaTeX Table
    latex_table = df_results.to_latex(index=False, caption="Model Performance on Citation Intent Classification", label="tab:results")
    with open(os.path.join(assets_dir, "results_table.tex"), 'w') as f:
        f.write(latex_table)
    print(f"Saved LaTeX table to {assets_dir}/results_table.tex")
    
    # Output the table to screen
    print("\n" + "="*60)
    print("                 EXPERIMENT MATRIX")
    print("="*60)
    print(md_table)
    print("="*60)

if __name__ == "__main__":
    compile_results()
