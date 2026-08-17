import os
import tarfile
import urllib.request
import shutil
import ssl
import pandas as pd

def load_and_save_scicite(raw_dir: str = "data/raw"):
    """
    Download SciCite dataset from official AllenAI S3 storage,
    extract and normalize the jsonl splits to data/raw/.
    """
    os.makedirs(raw_dir, exist_ok=True)
    
    # Bypass macOS SSL certificate verification
    try:
        ssl._create_default_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
        
    url = "https://s3-us-west-2.amazonaws.com/ai2-s2-research/scicite/scicite.tar.gz"
    tar_path = os.path.join(raw_dir, "scicite.tar.gz")
    
    print(f"Downloading SciCite dataset from {url}...")
    urllib.request.urlretrieve(url, tar_path)
    print("Download complete.")
    
    print("Extracting archive...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=raw_dir)
    print("Extraction complete.")
    
    # Locate extracted folder
    extracted_folder = os.path.join(raw_dir, "scicite")
    if not os.path.exists(extracted_folder):
        for root, dirs, files in os.walk(raw_dir):
            if "train.jsonl" in files and root != raw_dir:
                extracted_folder = root
                break
                
    print(f"Extracted folder located at: {extracted_folder}")
    
    # Move and normalize filenames
    file_mapping = {
        "train.jsonl": "train.jsonl",
        "dev.jsonl": "validation.jsonl",
        "test.jsonl": "test.jsonl"
    }
    
    for src_name, dest_name in file_mapping.items():
        src_path = os.path.join(extracted_folder, src_name)
        dest_path = os.path.join(raw_dir, dest_name)
        if os.path.exists(src_path):
            shutil.move(src_path, dest_path)
            print(f"Moved {src_path} -> {dest_path}")
            
    # Clean up archive and extracted directory
    if os.path.exists(tar_path):
        os.remove(tar_path)
    if os.path.exists(extracted_folder) and extracted_folder != raw_dir:
        shutil.rmtree(extracted_folder)
        
    print("\n--- DATA VALIDATION ---")
    splits = ["train", "validation", "test"]
    for split in splits:
        path = os.path.join(raw_dir, f"{split}.jsonl")
        df = pd.read_json(path, lines=True)
        print(f"Dataset split '{split}' loaded successfully from {path}")
        print(f"  - Size: {len(df)} records")
        print("  - Columns:", list(df.columns))
        print("  - Class distribution:")
        print(df["label"].value_counts(normalize=True))
        print(df["label"].value_counts())
        print("-" * 40)

if __name__ == "__main__":
    load_and_save_scicite()

