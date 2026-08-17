import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda(raw_dir: str = "data/raw", figures_dir: str = "outputs/figures"):
    """
    Perform Exploratory Data Analysis on the SciCite dataset.
    """
    train_path = os.path.join(raw_dir, "train.jsonl")
    if not os.path.exists(train_path):
        print(f"Data file not found at {train_path}. Please download the dataset first.")
        return
        
    df = pd.read_json(train_path, lines=True)
    os.makedirs(figures_dir, exist_ok=True)
    
    print("=========================================")
    print("   EXPLORATORY DATA ANALYSIS (TRAIN SPLIT)")
    print("=========================================")
    
    # 1. Class Distribution
    counts = df['label'].value_counts()
    percentages = df['label'].value_counts(normalize=True) * 100
    imbalance_ratio = counts.max() / counts.min()
    
    print("\n1. Class Distribution:")
    for label, count in counts.items():
        print(f"  - {label}: {count} ({percentages[label]:.2f}%)")
    print(f"  - Imbalance Ratio (Max/Min): {imbalance_ratio:.2f}")
    
    # Plot and save class distribution
    plt.figure(figsize=(8, 5))
    sns.barplot(x=counts.index, y=counts.values, palette="viridis")
    plt.title("SciCite Class Distribution (Train Split)")
    plt.ylabel("Number of Samples")
    plt.xlabel("Citation Intent")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "class_distribution.png"), dpi=300)
    plt.close()
    print(f"Saved class distribution plot to {figures_dir}/class_distribution.png")
    
    # 2. Text Statistics (Character and word/token counts)
    df['char_count'] = df['string'].str.len()
    df['word_count'] = df['string'].apply(lambda x: len(x.split()))
    
    print("\n2. Text Statistics (Word/Token Count):")
    print(df['word_count'].describe())
    
    # Plot and save sequence length distribution
    plt.figure(figsize=(10, 5))
    sns.histplot(df['word_count'], bins=50, kde=True, color='skyblue')
    plt.title("Distribution of Words per Citation Context")
    plt.xlabel("Word Count")
    plt.ylabel("Frequency")
    plt.axvline(df['word_count'].median(), color='red', linestyle='--', label=f"Median: {df['word_count'].median():.1f}")
    plt.axvline(df['word_count'].mean(), color='green', linestyle='-', label=f"Mean: {df['word_count'].mean():.1f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "word_count_distribution.png"), dpi=300)
    plt.close()
    print(f"Saved word count distribution plot to {figures_dir}/word_count_distribution.png")
    
    # 3. Section Distribution
    # Normalize section names (many sections are similar or lowercase)
    df['clean_section'] = df['sectionName'].fillna('Unknown').str.lower().str.strip()
    
    # Map common section variations
    def map_section(sec):
        if sec == 'unknown':
            return 'Unknown'
        elif any(x in sec for x in ['intro', 'background', 'literature']):
            return 'Introduction/Background'
        elif any(x in sec for x in ['method', 'approach', 'model', 'experiment', 'dataset', 'implementation']):
            return 'Methods/Experiments'
        elif any(x in sec for x in ['result', 'evalu', 'find', 'perform', 'compar']):
            return 'Results/Evaluation'
        elif any(x in sec for x in ['discuss', 'analys', 'limit']):
            return 'Discussion'
        elif any(x in sec for x in ['concl', 'future']):
            return 'Conclusion'
        else:
            return 'Other'
            
    df['mapped_section'] = df['clean_section'].apply(map_section)
    section_counts = df['mapped_section'].value_counts()
    
    print("\n3. Section Name Distribution (Mapped):")
    for sec, cnt in section_counts.items():
        print(f"  - {sec}: {cnt} ({cnt/len(df)*100:.2f}%)")
        
    # 4. Class x Section Cross-Tabulation
    cross_tab = pd.crosstab(df['mapped_section'], df['label'], normalize='index') * 100
    print("\n4. Class x Section Cross-Tabulation (% of Section Class distribution):")
    print(cross_tab.round(2))
    
    # Plot Class x Section heatmap
    plt.figure(figsize=(10, 6))
    sns.heatmap(cross_tab, annot=True, cmap="YlGnBu", fmt=".1f", cbar_kws={'label': '% of Class within Section'})
    plt.title("Citation Intent by Paper Section (Percentage)")
    plt.ylabel("Section Category")
    plt.xlabel("Citation Intent")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "class_by_section_heatmap.png"), dpi=300)
    plt.close()
    print(f"Saved class-by-section heatmap to {figures_dir}/class_by_section_heatmap.png")
    
    # 5. Example Contexts
    print("\n5. Representative Citation Context Examples:")
    for label in df['label'].unique():
        sample = df[df['label'] == label].sample(1, random_state=42).iloc[0]
        print(f"\nLabel: {label.upper()}")
        print(f"Section: {sample['sectionName']}")
        print(f"Context: \"{sample['string']}\"")
        print("-" * 50)

if __name__ == "__main__":
    run_eda()
