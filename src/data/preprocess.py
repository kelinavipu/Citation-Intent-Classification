import re
import pandas as pd

def normalize_whitespace(text: str) -> str:
    """Replace multiple whitespaces, tabs, and newlines with a single space."""
    if not isinstance(text, str):
        return ""
    text = re.sub(re.compile(r'\s+'), ' ', text)
    return text.strip()

def replace_citation_marker(text: str, start, end, token: str = "<CITATION>") -> str:
    """
    Replace the citation marker in the text at character indices [start, end]
    with a placeholder token.
    """
    if not isinstance(text, str):
        return ""
        
    # Check for NaN / None values
    if pd.isna(start) or pd.isna(end):
        return text
        
    try:
        start_idx = int(start)
        end_idx = int(end)
    except (ValueError, TypeError):
        return text
        
    if start_idx < 0 or end_idx < 0 or start_idx > len(text) or end_idx > len(text) or start_idx > end_idx:
        # Fallback if offsets are invalid/out of range
        return text
    
    # Slice and replace
    return text[:start_idx] + token + text[end_idx:]

def preprocess_df(
    df: pd.DataFrame,
    lowercase: bool = False,
    replace_markers: bool = False,
    citation_token: str = "<CITATION>"
) -> pd.DataFrame:
    """
    Clean and preprocess a DataFrame containing citation contexts.
    """
    df = df.copy()
    
    processed_texts = []
    for idx, row in df.iterrows():
        text = row['string']
        
        # Replace citation marker if requested
        if replace_markers:
            start = row.get('citeStart')
            end = row.get('citeEnd')
            text = replace_citation_marker(text, start, end, citation_token)
            
        # Normalize whitespace
        text = normalize_whitespace(text)
        
        # Optional lowercase
        if lowercase:
            text = text.lower()
            
        processed_texts.append(text)
        
    df['processed_string'] = processed_texts
    return df
