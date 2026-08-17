import re
from src.taxonomy.labels import FINE_GRAINED_LABELS

# Compiled regular expressions for key lexical patterns
LEXICAL_PATTERNS = {
    "METHOD_EXTENSION": re.compile(
        r"\b(extend|extending|build upon|building upon|building on|extension of|improving on|modified version|adaptation of)\b",
        re.IGNORECASE
    ),
    "METHOD_ADOPTION": re.compile(
        r"\b(we use|we adopt|adopted from|architecture of|we follow|implemented using|following the approach|based on the implementation|utilize|utilizing)\b",
        re.IGNORECASE
    ),
    "DATASET_RESOURCE": re.compile(
        r"\b(dataset|corpus|benchmark|software|library|codebase|pretrained weights|api|tool|github|dataset release)\b",
        re.IGNORECASE
    ),
    "METHOD_DESCRIPTION": re.compile(
        r"\b(proposed by|introduced a|described in|consists of|comprises|is defined as|is designed to)\b",
        re.IGNORECASE
    ),
    "HISTORICAL_ORIGIN": re.compile(
        r"\b(originally introduced|first proposed by|pioneered|the origin of|foundational work|seminal paper|earliest)\b",
        re.IGNORECASE
    ),
    "THEORETICAL_FOUNDATION": re.compile(
        r"\b(framework|theoretical|theory|formalism|postulate|theorem|hypothesis|axioms)\b",
        re.IGNORECASE
    ),
    "CONTRADICTORY_EVIDENCE": re.compile(
        r"\b(contradicts|in contrast to|differs from|contrary to|disagree|diverges|conflict|contrasting)\b",
        re.IGNORECASE
    ),
    "RESULT_COMPARISON": re.compile(
        r"\b(outperforms|compared to|higher accuracy|baseline|margin|sota|results in Table|outperformed|superior)\b",
        re.IGNORECASE
    ),
    "SUPPORTING_EVIDENCE": re.compile(
        r"\b(demonstrates|supports|shows that|confirms|proves|evidence of|validated by)\b",
        re.IGNORECASE
    ),
    "AGREEMENT": re.compile(
        r"\b(aligns with|in agreement|conforms to|same findings|replicate|consistent with|consistency)\b",
        re.IGNORECASE
    ),
    "CRITICISM_LIMITATION": re.compile(
        r"\b(limitation|weakness|problem|drawback|requires|suffer from|inefficient|expensive|bottleneck|flaw)\b",
        re.IGNORECASE
    ),
    "MOTIVATION": re.compile(
        r"\b(motivating|leads us to|to address|motivated by|in order to solve|towards solving)\b",
        re.IGNORECASE
    ),
    "RESEARCH_GAP": re.compile(
        r"\b(unaddressed|lacks|few studies|remains open|little work|has not been|neglected)\b",
        re.IGNORECASE
    ),
    "FUTURE_DIRECTION": re.compile(
        r"\b(future work|future research|future directions|leaves for future|planned study)\b",
        re.IGNORECASE
    )
}

def map_coarse_to_fine(text: str, coarse_label: str) -> str:
    """
    Apply lexical heuristics to map a citation context text and its coarse SciCite label
    to one of the 15 fine-grained taxonomy subcategories.
    """
    if not isinstance(text, str):
        return "BACKGROUND"
        
    coarse_clean = str(coarse_label).lower().strip()
    
    # 1. Check for positioning and criticism overrides (which apply across any coarse class)
    if LEXICAL_PATTERNS["CRITICISM_LIMITATION"].search(text):
        return "CRITICISM_LIMITATION"
    if LEXICAL_PATTERNS["RESEARCH_GAP"].search(text):
        return "RESEARCH_GAP"
    if LEXICAL_PATTERNS["FUTURE_DIRECTION"].search(text):
        return "FUTURE_DIRECTION"
    if LEXICAL_PATTERNS["MOTIVATION"].search(text):
        return "MOTIVATION"
        
    # 2. Map within METHOD coarse class
    if coarse_clean == "method":
        if LEXICAL_PATTERNS["METHOD_EXTENSION"].search(text):
            return "METHOD_EXTENSION"
        if LEXICAL_PATTERNS["DATASET_RESOURCE"].search(text):
            return "DATASET_RESOURCE"
        if LEXICAL_PATTERNS["METHOD_ADOPTION"].search(text):
            return "METHOD_ADOPTION"
        if LEXICAL_PATTERNS["METHOD_DESCRIPTION"].search(text):
            return "METHOD_DESCRIPTION"
        return "METHOD_ADOPTION" # Default fallback for method
        
    # 3. Map within RESULT coarse class
    elif coarse_clean == "result":
        if LEXICAL_PATTERNS["CONTRADICTORY_EVIDENCE"].search(text):
            return "CONTRADICTORY_EVIDENCE"
        if LEXICAL_PATTERNS["AGREEMENT"].search(text):
            return "AGREEMENT"
        if LEXICAL_PATTERNS["RESULT_COMPARISON"].search(text):
            return "RESULT_COMPARISON"
        if LEXICAL_PATTERNS["SUPPORTING_EVIDENCE"].search(text):
            return "SUPPORTING_EVIDENCE"
        return "RESULT_COMPARISON" # Default fallback for result
        
    # 4. Map within BACKGROUND coarse class
    else: 
        if LEXICAL_PATTERNS["HISTORICAL_ORIGIN"].search(text):
            return "HISTORICAL_ORIGIN"
        if LEXICAL_PATTERNS["THEORETICAL_FOUNDATION"].search(text):
            return "THEORETICAL_FOUNDATION"
        if LEXICAL_PATTERNS["SUPPORTING_EVIDENCE"].search(text):
            return "SUPPORTING_EVIDENCE"
        return "BACKGROUND" # Default fallback for background

# Crosswalk mapping from fine-grained labels to coarse SciCite categories
FINE_TO_COARSE = {
    "BACKGROUND": "background",
    "HISTORICAL_ORIGIN": "background",
    "THEORETICAL_FOUNDATION": "background",
    "METHOD_ADOPTION": "method",
    "METHOD_DESCRIPTION": "method",
    "METHOD_EXTENSION": "method",
    "DATASET_RESOURCE": "method",
    "SUPPORTING_EVIDENCE": "result",
    "CONTRADICTORY_EVIDENCE": "result",
    "RESULT_COMPARISON": "result",
    "AGREEMENT": "result",
    "CRITICISM_LIMITATION": "background",
    "MOTIVATION": "background",
    "RESEARCH_GAP": "background",
    "FUTURE_DIRECTION": "background"
}

# Mapping from fine-grained labels to family categories
FINE_TO_FAMILY = {
    "BACKGROUND": "Contextual",
    "HISTORICAL_ORIGIN": "Contextual",
    "THEORETICAL_FOUNDATION": "Contextual",
    "METHOD_ADOPTION": "Methodological",
    "METHOD_DESCRIPTION": "Methodological",
    "METHOD_EXTENSION": "Methodological",
    "DATASET_RESOURCE": "Methodological",
    "SUPPORTING_EVIDENCE": "Evidential",
    "CONTRADICTORY_EVIDENCE": "Evidential",
    "RESULT_COMPARISON": "Evidential",
    "AGREEMENT": "Evaluative",
    "CRITICISM_LIMITATION": "Evaluative",
    "MOTIVATION": "Research Positioning",
    "RESEARCH_GAP": "Research Positioning",
    "FUTURE_DIRECTION": "Research Positioning"
}

def extract_evidence_spans(text: str) -> list:
    """
    Deconstruct the citation context sentence into clauses and associate clauses
    with fine-grained rhetorical label indicators using lexical pattern matches.
    """
    if not isinstance(text, str):
        return []
        
    # Split by clause boundaries using punctuation and conjunctions
    clauses = re.split(r'[,;]|\band\b|\bbut\b|\bwhile\b|\balthough\b|\bwhereas\b', text)
    spans = []
    
    for clause in clauses:
        clause_str = clause.strip()
        if len(clause_str) < 8: # skip very short fragments
            continue
            
        matched_label = None
        for name, pattern in LEXICAL_PATTERNS.items():
            if pattern.search(clause_str):
                matched_label = name
                break
                
        if matched_label:
            spans.append({
                "span": clause_str,
                "label": matched_label.replace("_", " ").title()
            })
            
    # Fallback: if no clause matches, check the entire sentence
    if len(spans) == 0:
        for name, pattern in LEXICAL_PATTERNS.items():
            if pattern.search(text):
                spans.append({
                    "span": text.strip(),
                    "label": name.replace("_", " ").title()
                })
                break
                
    return spans

