import os
import pandas as pd
from src.taxonomy.mapping import map_coarse_to_fine
from src.taxonomy.labels import FINE_GRAINED_LABEL_MAP

def generate_fine_grained_datasets(raw_dir: str = "data/raw", processed_dir: str = "data/processed"):
    """
    Generate fine-grained annotated dataset splits by applying lexical mapping
    rules to the raw SciCite dataset, and save them to data/processed/.
    """
    os.makedirs(processed_dir, exist_ok=True)
    
    splits = ["train", "validation", "test"]
    for split in splits:
        raw_path = os.path.join(raw_dir, f"{split}.jsonl")
        if not os.path.exists(raw_path):
            print(f"Error: Raw file not found at {raw_path}. Run load_scicite first.")
            return
            
        df = pd.read_json(raw_path, lines=True)
        
        # Apply the mapping function to generate fine-grained labels
        fine_labels = []
        for idx, row in df.iterrows():
            text = row['string']
            coarse = row['label']
            fine_label = map_coarse_to_fine(text, coarse)
            fine_labels.append(fine_label)
            
        df['fine_label'] = fine_labels
        df['fine_label_idx'] = df['fine_label'].map(FINE_GRAINED_LABEL_MAP)
        
        # Save to processed directory
        output_path = os.path.join(processed_dir, f"{split}_fine.jsonl")
        df.to_json(output_path, orient="records", lines=True)
        print(f"Generated and saved {len(df)} fine-grained examples for {split} to {output_path}")
        
        # Print class distributions for train split to check frequencies
        if split == "train":
            print("\n--- Fine-Grained Label Frequencies (Train Split) ---")
            counts = df['fine_label'].value_counts()
            pcts = df['fine_label'].value_counts(normalize=True) * 100
            for name in counts.index:
                print(f"  - {name}: {counts[name]} ({pcts[name]:.2f}%)")
            print("-" * 50)

if __name__ == "__main__":
    generate_fine_grained_datasets()
