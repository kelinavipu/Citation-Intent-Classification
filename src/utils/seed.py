import random
import os
import numpy as np
import torch

def set_seed(seed: int = 42):
    """Set random seed for reproducibility across multiple frameworks."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Check for Apple Silicon GPU
    if torch.backends.mps.is_available():
        # MPS doesn't have a direct manual_seed_all but manual_seed applies
        pass
    
    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"Random seed set to {seed}")
