import os
import sys
import re
import streamlit as st

# Resolve and inject root directory into path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.transformer.predict import predict_citation_intent

# Custom CSS for styling the Streamlit App to make it intuitive and precise
CUSTOM_CSS = """
<style>
    /* Global Styles */
    .main {
        background-color: #f7f9fc;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    
    /* Research Header Card */
    .header-card {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        color: white;
        padding: 30px;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-bottom: 25px;
    }
    .header-card h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 700;
        color: white !important;
    }
    .header-card p {
        margin: 10px 0 0 0;
        font-size: 1.05rem;
        opacity: 0.9;
    }
    
    /* Result Display Cards */
    .result-card {
        background-color: white;
        padding: 24px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05);
        margin-top: 20px;
        margin-bottom: 20px;
    }
    .result-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 15px;
        border-bottom: 1px solid #f1f5f9;
        padding-bottom: 8px;
    }
    
    /* Intent Badges */
    .badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-left: 10px;
    }
    .badge-method {
        background-color: #dbeafe;
        color: #1e40af;
        border: 1px solid #bfdbfe;
    }
    .badge-background {
        background-color: #fef3c7;
        color: #92400e;
        border: 1px solid #fde68a;
    }
    .badge-result {
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #bbf7d0;
    }
    
    /* Probability Bar styling */
    .prob-container {
        margin-bottom: 12px;
    }
    .prob-label {
        font-size: 0.9rem;
        font-weight: 500;
        color: #475569;
        display: flex;
        justify-content: space-between;
        margin-bottom: 4px;
    }
    .prob-bar-bg {
        background-color: #e2e8f0;
        border-radius: 9999px;
        height: 10px;
        width: 100%;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 9999px;
    }
    .fill-method {
        background-color: #3b82f6;
    }
    .fill-background {
        background-color: #f59e0b;
    }
    .fill-result {
        background-color: #10b981;
    }
    
    /* Keyword Highlighter */
    .highlight-box {
        background-color: #f8fafc;
        border-left: 4px solid #cbd5e1;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin-top: 15px;
        font-size: 0.95rem;
        color: #334155;
        line-height: 1.5;
    }
    .hl-method {
        background-color: #bfdbfe;
        color: #1e3a8a;
        font-weight: 600;
        padding: 2px 4px;
        border-radius: 4px;
    }
    .hl-background {
        background-color: #fde68a;
        color: #78350f;
        font-weight: 600;
        padding: 2px 4px;
        border-radius: 4px;
    }
    .hl-result {
        background-color: #bbf7d0;
        color: #065f46;
        font-weight: 600;
        padding: 2px 4px;
        border-radius: 4px;
    }
    
    /* Model Card CSS */
    .model-card {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        margin-top: 30px;
    }
    .model-card h3 {
        margin-top: 0;
        font-size: 1.1rem;
        color: #0f172a;
        font-weight: 600;
    }
    .model-card table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.85rem;
    }
    .model-card td {
        padding: 6px 12px;
        border-bottom: 1px solid #f1f5f9;
        color: #475569;
    }
    .model-card tr:last-child td {
        border-bottom: none;
    }
    .model-card td.label {
        font-weight: 600;
        color: #334155;
        width: 35%;
    }
</style>
"""

# Lexical keywords pattern compilation for explanations
KEYWORD_EXPLAINERS = {
    "method": [r"\bproposed\b", r"\bintroduced\b", r"\bused\b", r"\badopted\b", r"\bbased on\b", r"\bmethod\b", r"\balgorithm\b", r"\bapproach\b"],
    "background": [r"\bprevious\b", r"\breported\b", r"\bshown\b", r"\bliterature\b", r"\bstudies\b", r"\bwork\b", r"\btraditionally\b", r"\bconjectured\b"],
    "result": [r"\bcompared\b", r"\bdemonstrated\b", r"\boutperform\b", r"\bconsistent\b", r"\bsimilar to\b", r"\bresults\b", r"\bachieved\b", r"\bfindings\b"]
}

def highlight_keywords(text: str) -> str:
    """Highlight semantic clues in the citation context text using HTML markup."""
    highlighted = text
    for category, patterns in KEYWORD_EXPLAINERS.items():
        css_class = f"hl-{category}"
        for pattern in patterns:
            # Highlight with case insensitivity
            highlighted = re.sub(
                pattern,
                lambda m: f'<span class="{css_class}">{m.group(0)}</span>',
                highlighted,
                flags=re.IGNORECASE
            )
    return highlighted

def main():
    st.set_page_config(
        page_title="Citation Intent Classifier",
        page_icon="🎓",
        layout="centered"
    )
    
    # Inject Custom CSS Stylesheet
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    
    # Header Section
    st.markdown(
        """
        <div class="header-card">
            <h1>🎓 Citation Intent Classifier</h1>
            <p>Classify the rhetorical function of citation contexts in academic publications using SciBERT.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Main form input
    st.subheader("Analyze Citation Context")
    
    default_text = "The proposed network structure was adopted from Cohan et al. [12] to compute the embeddings."
    citation_text = st.text_area(
        "Enter the citation sentence from a scientific paper:",
        value=default_text,
        height=120,
        help="Paste a sentence that contains a reference index or author name to classify its intent."
    )
    
    # Predict Action
    if st.button("Predict Citation Intent", type="primary"):
        if not citation_text.strip():
            st.error("Please enter a valid citation context.")
            return
            
        with st.spinner("Analyzing context..."):
            try:
                # Reusable model interface prediction call
                result = predict_citation_intent(citation_text)
                
                # Fetch output fields
                pred_label = result["label"]
                confidence = result["confidence"]
                probs = result["probabilities"]
                model_used = result["model_used"]
                
                # Setup class-specific styles
                badge_class = f"badge-{pred_label}"
                
                # Render predicted intent card
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-header">
                            Predicted Intent: 
                            <span class="badge {badge_class}">{pred_label}</span>
                            <span style="float: right; font-size: 0.95rem; font-weight: normal; color: #64748b;">
                                Confidence: <strong>{confidence*100:.1f}%</strong>
                            </span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Class Probability bars
                st.write("##### Class Probability Distribution")
                for label_name in ["method", "background", "result"]:
                    prob_val = probs[label_name]
                    fill_class = f"fill-{label_name}"
                    st.markdown(
                        f"""
                        <div class="prob-container">
                            <div class="prob-label">
                                <span>{label_name.upper()}</span>
                                <span>{prob_val*100:.1f}%</span>
                            </div>
                            <div class="prob-bar-bg">
                                <div class="prob-bar-fill {fill_class}" style="width: {prob_val*100}%;"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                # Highlighted tokens section (Linguistic explainability)
                st.write("##### Token-Level Semantic Explanations")
                st.markdown(
                    f"""
                    <div class="highlight-box">
                        {highlight_keywords(citation_text)}
                    </div>
                    <div style="font-size: 0.75rem; color: #64748b; margin-top: 5px; font-style: italic;">
                        Highlights show potential lexical cues associated with: 
                        <span class="hl-method" style="padding: 1px 3px; font-size: 0.7rem;">method</span>, 
                        <span class="hl-background" style="padding: 1px 3px; font-size: 0.7rem;">background</span>, or 
                        <span class="hl-result" style="padding: 1px 3px; font-size: 0.7rem;">result</span>.
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
            except Exception as e:
                st.error(f"Error executing prediction: {e}")
                st.info("Tip: Ensure you have trained a baseline model using 'python3 -m src.baseline.train' before classifying.")
                
    # Sidebar or Bottom Model Metadata Card
    st.markdown(
        """
        <div class="model-card">
            <h3>🔬 Model Card Details</h3>
            <table>
                <tr>
                    <td class="label">Benchmark Dataset</td>
                    <td>AllenAI SciCite Dataset</td>
                </tr>
                <tr>
                    <td class="label">Classification Tasks</td>
                    <td>3-class Intent: method, background, result</td>
                </tr>
                <tr>
                    <td class="label">Primary Encoder</td>
                    <td>allenai/scibert_scivocab_uncased</td>
                </tr>
                <tr>
                    <td class="label">Vocabulary</td>
                    <td>scivocab (scientific wordpieces)</td>
                </tr>
                <tr>
                    <td class="label">Hardware Fallback</td>
                    <td>CPU / Apple Silicon MPS / CUDA Detection</td>
                </tr>
                <tr>
                    <td class="label">Research Status</td>
                    <td>Experimental Research Prototype</td>
                </tr>
            </table>
            <div style="margin-top: 15px; padding-top: 10px; border-top: 1px solid #f1f5f9; font-size: 0.75rem; color: #94a3b8; font-style: italic; line-height: 1.4;">
                <strong>Disclaimer:</strong> Predictions generated by this system are experimental statistical inferences. They are meant for research purposes and should not be treated as authoritative scientific interpretations.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
