import os
import pandas as pd

def analyze_splits(raw_dir: str = "data/raw"):
    """
    Analyze the splits for paper-level leakage by examining overlap of citingPaperId and citedPaperId.
    """
    train_path = os.path.join(raw_dir, "train.jsonl")
    val_path = os.path.join(raw_dir, "validation.jsonl")
    test_path = os.path.join(raw_dir, "test.jsonl")
    
    if not (os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path)):
        print("Data files not found. Please run src.data.load_scicite first.")
        return
        
    train_df = pd.read_json(train_path, lines=True)
    val_df = pd.read_json(val_path, lines=True)
    test_df = pd.read_json(test_path, lines=True)
    
    print("--- SPLIT ANALYSIS ---")
    print(f"Train size: {len(train_df)}")
    print(f"Validation size: {len(val_df)}")
    print(f"Test size: {len(test_df)}")
    
    # Analyze Citing Paper ID overlap
    train_citing = set(train_df['citingPaperId'].dropna())
    val_citing = set(val_df['citingPaperId'].dropna())
    test_citing = set(test_df['citingPaperId'].dropna())
    
    print("\nCiting Paper ID overlap:")
    print(f"Train unique citing papers: {len(train_citing)}")
    print(f"Val unique citing papers: {len(val_citing)}")
    print(f"Test unique citing papers: {len(test_citing)}")
    print(f"Overlap Train-Val citing: {len(train_citing.intersection(val_citing))}")
    print(f"Overlap Train-Test citing: {len(train_citing.intersection(test_citing))}")
    print(f"Overlap Val-Test citing: {len(val_citing.intersection(test_citing))}")
    
    # Analyze Cited Paper ID overlap
    train_cited = set(train_df['citedPaperId'].dropna())
    val_cited = set(val_df['citedPaperId'].dropna())
    test_cited = set(test_df['citedPaperId'].dropna())
    
    print("\nCited Paper ID overlap:")
    print(f"Train unique cited papers: {len(train_cited)}")
    print(f"Val unique cited papers: {len(val_cited)}")
    print(f"Test unique cited papers: {len(test_cited)}")
    print(f"Overlap Train-Val cited: {len(train_cited.intersection(val_cited))}")
    print(f"Overlap Train-Test cited: {len(train_cited.intersection(test_cited))}")
    print(f"Overlap Val-Test cited: {len(val_cited.intersection(test_cited))}")
    
    # Let's count how many rows are affected
    val_leaked_citing = val_df[val_df['citingPaperId'].isin(train_citing)]
    test_leaked_citing = test_df[test_df['citingPaperId'].isin(train_citing)]
    print(f"\nRows in Val with citingPaperId already in Train: {len(val_leaked_citing)} ({len(val_leaked_citing)/len(val_df)*100:.2f}%)")
    print(f"Rows in Test with citingPaperId already in Train: {len(test_leaked_citing)} ({len(test_leaked_citing)/len(test_df)*100:.2f}%)")

if __name__ == "__main__":
    analyze_splits()
