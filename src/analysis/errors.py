import os
import pandas as pd

def run_error_analysis(predictions_dir="outputs/predictions", reports_dir="reports"):
    """
    Generate reports/error_analysis.csv by analyzing classification failures.
    Prefers SciBERT predictions but falls back to Logistic Regression predictions.
    """
    os.makedirs(reports_dir, exist_ok=True)
    
    scibert_preds_path = os.path.join(predictions_dir, "scibert_test_predictions.csv")
    lr_preds_path = os.path.join(predictions_dir, "logistic_regression_test_predictions.csv")
    
    if os.path.exists(scibert_preds_path):
        print(f"Loading SciBERT predictions for error analysis: {scibert_preds_path}")
        df = pd.read_csv(scibert_preds_path)
        model_name = "SciBERT"
    elif os.path.exists(lr_preds_path):
        print(f"SciBERT predictions not found. Using Logistic Regression baseline predictions: {lr_preds_path}")
        df = pd.read_csv(lr_preds_path)
        model_name = "Logistic Regression Baseline"
    else:
        print("No prediction files found. Train and evaluate baselines or SciBERT first.")
        return
        
    print(f"Analyzing errors for {model_name}...")
    
    # Check necessary columns
    # In our prediction savers, we mapped method->0, background->1, result->2
    # The actual columns are 'label' (true label string), 'string' (text), 'sectionName' (section)
    # and 'pred_label' (predicted label string)
    if 'pred_label' not in df.columns or 'label' not in df.columns:
        print("Error: Prediction file is missing label/pred_label columns.")
        return
        
    # Calculate confidence as the probability of the predicted class
    # For baseline, we have columns prob_method, prob_background, prob_result
    # Let's map predicted label to get correct confidence column
    confidences = []
    for idx, row in df.iterrows():
        pred = row['pred_label']
        prob_col = f"prob_{pred}"
        if prob_col in df.columns:
            confidences.append(row[prob_col])
        else:
            confidences.append(1.0) # default fallback if probs are missing
            
    df['confidence'] = confidences
    
    # Identify incorrect predictions
    df['is_incorrect'] = df['label'] != df['pred_label']
    
    print(f"Total test examples: {len(df)}")
    print(f"Total errors: {df['is_incorrect'].sum()} (Error rate: {df['is_incorrect'].sum() / len(df) * 100:.2f}%)")
    
    # We want columns: id, text, true_label, predicted_label, confidence, section
    # Let's map column names
    error_analysis_df = pd.DataFrame({
        "id": df.get("id", df.index),
        "text": df["string"],
        "true_label": df["label"],
        "predicted_label": df["pred_label"],
        "confidence": df["confidence"],
        "section": df.get("sectionName", "Unknown"),
        "is_incorrect": df["is_incorrect"]
    })
    
    # Sort by incorrect first, then by high-confidence incorrect, then by low-confidence correct
    # To do this cleanly, we can sort by:
    # 1. is_incorrect (Descending, so True comes first)
    # 2. confidence (if is_incorrect is True, descending to find high-confidence errors;
    #                if is_incorrect is False, ascending to find low-confidence correct predictions)
    
    incorrect_df = error_analysis_df[error_analysis_df['is_incorrect']].sort_values(by='confidence', ascending=False)
    correct_df = error_analysis_df[~error_analysis_df['is_incorrect']].sort_values(by='confidence', ascending=True)
    
    sorted_df = pd.concat([incorrect_df, correct_df]).drop(columns=['is_incorrect'])
    
    output_path = os.path.join(reports_dir, "error_analysis.csv")
    sorted_df.to_csv(output_path, index=False)
    print(f"Saved sorted error analysis report to {output_path}")
    
    # Display a few high confidence errors
    print("\n--- Top 5 High-Confidence Errors (Highly confident, but incorrect) ---")
    high_conf_errors = incorrect_df.head(5)
    for idx, row in high_conf_errors.iterrows():
        print(f"ID: {row['id']}")
        print(f"Text: \"{row['text']}\"")
        print(f"Section: {row['section']} | True: {row['true_label'].upper()} | Pred: {row['predicted_label'].upper()} | Confidence: {row['confidence']:.4f}")
        print("-" * 50)

if __name__ == "__main__":
    run_error_analysis()
