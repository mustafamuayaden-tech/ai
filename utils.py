"""
utils.py - Helper functions for the AI vs Human Text Analyzer.

Provides file I/O, text processing, readability scoring, report generation,
and custom CSS styling utilities.
"""

import re
import io
import json
import math
import hashlib
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime

import nltk
import textstat
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# NLTK bootstrap – download tokeniser data once, silently
# ---------------------------------------------------------------------------
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)


# ──────────────────────────────────────────────────────────────────────────────
# TEXT EXTRACTION
# ──────────────────────────────────────────────────────────────────────────────
def extract_text_from_file(uploaded_file) -> str:
    """Extract text content from uploaded files (.txt, .docx, .pdf).

    Parameters
    ----------
    uploaded_file : streamlit.UploadedFile
        The file uploaded through the Streamlit file-uploader widget.

    Returns
    -------
    str
        Extracted plain-text content.

    Raises
    ------
    ValueError
        If the file type is not supported.
    """
    file_type = uploaded_file.name.split(".")[-1].lower()

    if file_type == "txt":
        return uploaded_file.read().decode("utf-8", errors="replace")

    elif file_type == "docx":
        from docx import Document

        doc = Document(io.BytesIO(uploaded_file.read()))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    elif file_type == "pdf":
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(uploaded_file.read()))
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    raise ValueError(f"Unsupported file type: .{file_type}")


# ──────────────────────────────────────────────────────────────────────────────
# TEXT STATISTICS
# ──────────────────────────────────────────────────────────────────────────────
def count_words(text: str) -> int:
    """Return the number of whitespace-delimited words in *text*."""
    return len(text.split())


def count_characters(text: str) -> int:
    """Return the total number of characters (including whitespace)."""
    return len(text)


def count_sentences(text: str) -> int:
    """Return an approximate sentence count based on punctuation."""
    sentences = re.split(r'[.!?]+', text)
    return len([s for s in sentences if s.strip()])


def get_text_hash(text: str) -> str:
    """Return an MD5 hex-digest used for caching / dedup."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


# ──────────────────────────────────────────────────────────────────────────────
# READABILITY ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────
def calculate_readability(text: str) -> Dict[str, Any]:
    """Compute a suite of readability metrics.

    Returns
    -------
    dict
        Keys: flesch_reading_ease, flesch_kincaid_grade, gunning_fog,
        coleman_liau, ari, dale_chall, avg_sentence_length,
        avg_word_length, complex_word_pct, reading_time_min,
        grade_level (human-friendly label).
    """
    if count_words(text) < 10:
        return _empty_readability()

    words = text.split()
    sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]
    avg_sent_len = len(words) / max(len(sentences), 1)
    avg_word_len = np.mean([len(w) for w in words]) if words else 0
    complex_words = sum(1 for w in words if textstat.syllable_count(w) >= 3)
    complex_pct = (complex_words / max(len(words), 1)) * 100

    fre = textstat.flesch_reading_ease(text)
    fkg = textstat.flesch_kincaid_grade(text)

    return {
        "flesch_reading_ease": round(fre, 1),
        "flesch_kincaid_grade": round(fkg, 1),
        "gunning_fog": round(textstat.gunning_fog(text), 1),
        "coleman_liau": round(textstat.coleman_liau_index(text), 1),
        "ari": round(textstat.automated_readability_index(text), 1),
        "dale_chall": round(textstat.dale_chall_readability_score(text), 1),
        "avg_sentence_length": round(avg_sent_len, 1),
        "avg_word_length": round(avg_word_len, 1),
        "complex_word_pct": round(complex_pct, 1),
        "reading_time_min": round(len(words) / 250, 1),
        "grade_level": _grade_label(fkg),
    }


def _grade_label(grade: float) -> str:
    if grade <= 5:
        return "Elementary"
    if grade <= 8:
        return "Middle School"
    if grade <= 12:
        return "High School"
    if grade <= 16:
        return "College"
    return "Graduate / Professional"


def _empty_readability() -> Dict[str, Any]:
    return {k: 0 for k in (
        "flesch_reading_ease", "flesch_kincaid_grade", "gunning_fog",
        "coleman_liau", "ari", "dale_chall", "avg_sentence_length",
        "avg_word_length", "complex_word_pct", "reading_time_min",
    )} | {"grade_level": "N/A"}


# ──────────────────────────────────────────────────────────────────────────────
# REPORT GENERATION
# ──────────────────────────────────────────────────────────────────────────────
def generate_json_report(results: Dict[str, Any]) -> str:
    """Serialise analysis results to a pretty-printed JSON string."""
    report = {
        "timestamp": datetime.now().isoformat(),
        "analysis": results,
    }
    return json.dumps(report, indent=2, default=str)


def generate_pdf_report(results: Dict[str, Any]) -> bytes:
    """Build a simple PDF containing the analysis results.

    Returns raw PDF bytes suitable for a Streamlit download button.
    """
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter,
                            topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    styles = getSampleStyleSheet()
    story: list = []

    # Title
    title_style = ParagraphStyle(
        "CustomTitle", parent=styles["Heading1"],
        fontSize=22, spaceAfter=20,
        textColor=colors.HexColor("#6C63FF"),
    )
    story.append(Paragraph("AI vs Human — Text Analysis Report", title_style))
    story.append(Spacer(1, 12))

    # Timestamp
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        styles["Normal"],
    ))
    story.append(Spacer(1, 20))

    # AI probability
    ai_prob = results.get("ai_probability", 0)
    story.append(Paragraph(
        f"<b>AI Probability:</b> {ai_prob:.1f}%", styles["Heading2"],
    ))
    story.append(Spacer(1, 12))

    # Method breakdown
    breakdown = results.get("method_breakdown", {})
    if breakdown:
        story.append(Paragraph("Method Breakdown", styles["Heading3"]))
        table_data = [["Method", "Score", "Verdict"]]
        for method, info in breakdown.items():
            table_data.append([
                method.replace("_", " ").title(),
                f"{info.get('score', 0):.1f}%",
                info.get("verdict", "N/A"),
            ])
        t = Table(table_data, colWidths=[2.5 * inch, 1.5 * inch, 2 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#6C63FF")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 11),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 10),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F0F0F5")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        story.append(t)
        story.append(Spacer(1, 20))

    # Readability
    readability = results.get("readability", {})
    if readability:
        story.append(Paragraph("Readability Metrics", styles["Heading3"]))
        r_data = [["Metric", "Value"]]
        nice = {
            "flesch_reading_ease": "Flesch Reading Ease",
            "flesch_kincaid_grade": "Flesch-Kincaid Grade",
            "gunning_fog": "Gunning Fog Index",
            "avg_sentence_length": "Avg Sentence Length",
            "complex_word_pct": "Complex Word %",
            "grade_level": "Grade Level",
        }
        for key, label in nice.items():
            r_data.append([label, str(readability.get(key, ""))])
        t2 = Table(r_data, colWidths=[3 * inch, 2 * inch])
        t2.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#6C63FF")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        story.append(t2)

    doc.build(story)
    return buf.getvalue()


def generate_csv_report(batch_results: List[Dict[str, Any]]) -> str:
    """Convert a list of per-file analysis dicts to CSV text."""
    rows = []
    for r in batch_results:
        rows.append({
            "filename": r.get("filename", "unknown"),
            "ai_probability": r.get("ai_probability", 0),
            "confidence": r.get("confidence", "N/A"),
            "word_count": r.get("word_count", 0),
            "methods_agreeing": r.get("methods_agreeing", 0),
        })
    return pd.DataFrame(rows).to_csv(index=False)


# ──────────────────────────────────────────────────────────────────────────────
# SAMPLE TEXTS
# ──────────────────────────────────────────────────────────────────────────────
SAMPLE_AI_TEXT = (
    "The integration of artificial intelligence into modern healthcare systems "
    "represents a paradigm shift in medical diagnostics and treatment planning. "
    "Through the utilization of machine learning algorithms, healthcare "
    "providers can now analyze vast datasets to identify patterns that would "
    "otherwise remain undetectable through conventional methods. Furthermore, "
    "the implementation of natural language processing enables the automated "
    "extraction of relevant clinical information from unstructured medical "
    "records, thereby streamlining the diagnostic process. Consequently, these "
    "technological advancements have the potential to significantly reduce "
    "diagnostic errors while simultaneously improving patient outcomes across "
    "diverse medical specialties. It is worth noting that the ethical "
    "implications of such technologies must be carefully considered to ensure "
    "equitable access and prevent algorithmic bias in clinical decision-making."
)

SAMPLE_HUMAN_TEXT = (
    "So last week I went to the doctor because my knee had been bugging me for "
    "months - you know how it is, you keep putting it off thinking it'll get "
    "better on its own. Anyway, turns out I tore my meniscus playing basketball "
    "back in October! The doc was really nice about it though. She showed me "
    "the MRI on her screen and pointed out the tear. I was honestly kind of "
    "freaked out at first, but she said it's actually pretty common and most "
    "people recover well with physical therapy. I start PT next Tuesday. My "
    "buddy Jake had the same injury last year and he's back to playing pickup "
    "games, so that's encouraging at least. Still bummed I can't play for a "
    "while though. The hardest part is going to be sitting on the sidelines "
    "watching everyone else have fun..."
)

SAMPLE_MIXED_TEXT = (
    "I've been thinking a lot about climate change lately, especially after "
    "that crazy heatwave we had last summer. The scientific consensus indicates "
    "that anthropogenic greenhouse gas emissions are the primary driver of "
    "observed global temperature increases over the past century. My neighbor "
    "Bob doesn't believe in any of it though, which drives me nuts! "
    "Nevertheless, the implementation of comprehensive mitigation strategies, "
    "including carbon capture technologies and renewable energy infrastructure, "
    "remains essential for achieving the temperature targets outlined in the "
    "Paris Agreement. Honestly, I just installed solar panels on my roof last "
    "month and it feels good to do something, even if it's small."
)


# ──────────────────────────────────────────────────────────────────────────────
# COST ESTIMATION
# ──────────────────────────────────────────────────────────────────────────────
MODEL_COSTS: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
    "gpt-3.5-turbo": {"input": 0.50 / 1_000_000, "output": 1.50 / 1_000_000},
    "gpt-4o": {"input": 2.50 / 1_000_000, "output": 10.00 / 1_000_000},
}


def estimate_cost(text: str, model: str = "gpt-4o-mini") -> float:
    """Rough cost estimate in USD for analysing *text* with *model*."""
    token_estimate = len(text.split()) * 1.3  # ~1.3 tokens per word
    costs = MODEL_COSTS.get(model, MODEL_COSTS["gpt-4o-mini"])
    return (token_estimate * costs["input"]) + (200 * costs["output"])


# ──────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────────────────────────────────────
def get_custom_css() -> str:
    """Return the application's custom CSS (glassmorphism, animations, etc.)."""
    return """
    <style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ── Root variables ── */
    :root {
        --primary: #6C63FF;
        --primary-light: #8B83FF;
        --primary-dark: #4B44CC;
        --accent: #00D4AA;
        --accent-alt: #FF6B9D;
        --bg-dark: #0E1117;
        --bg-card: rgba(26, 29, 35, 0.8);
        --text-primary: #FAFAFA;
        --text-secondary: #A0A4B0;
        --border-glow: rgba(108, 99, 255, 0.3);
        --gradient-1: linear-gradient(135deg, #6C63FF 0%, #00D4AA 100%);
        --gradient-2: linear-gradient(135deg, #FF6B9D 0%, #6C63FF 100%);
        --gradient-3: linear-gradient(135deg, #00D4AA 0%, #6C63FF 50%, #FF6B9D 100%);
    }

    /* ── Global Font ── */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* ── Hide Streamlit footer & hamburger ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* ── Glassmorphism Card ── */
    .glass-card {
        background: var(--bg-card);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid var(--border-glow);
        border-radius: 16px;
        padding: 24px;
        margin: 12px 0;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .glass-card:hover {
        border-color: var(--primary);
        box-shadow: 0 12px 48px rgba(108, 99, 255, 0.2);
        transform: translateY(-2px);
    }

    /* ── Gauge Container ── */
    .gauge-container {
        text-align: center;
        padding: 30px 20px;
    }
    .gauge-value {
        font-size: 72px;
        font-weight: 800;
        background: var(--gradient-1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1.1;
        animation: pulse-glow 2s ease-in-out infinite;
    }
    .gauge-label {
        font-size: 16px;
        color: var(--text-secondary);
        margin-top: 8px;
        text-transform: uppercase;
        letter-spacing: 3px;
        font-weight: 600;
    }

    /* ── Metric Card ── */
    .metric-card {
        background: var(--bg-card);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(108, 99, 255, 0.15);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        border-color: var(--primary);
        transform: translateY(-3px);
        box-shadow: 0 8px 30px rgba(108, 99, 255, 0.15);
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: var(--primary-light);
    }
    .metric-label {
        font-size: 12px;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 4px;
    }

    /* ── Sentence Highlighting ── */
    .sentence-ai {
        background: rgba(255, 71, 87, 0.15);
        border-left: 3px solid #FF4757;
        padding: 8px 14px;
        margin: 6px 0;
        border-radius: 0 8px 8px 0;
        transition: all 0.2s ease;
        font-size: 14px;
        line-height: 1.6;
    }
    .sentence-ai:hover {
        background: rgba(255, 71, 87, 0.25);
    }
    .sentence-mixed {
        background: rgba(255, 193, 7, 0.12);
        border-left: 3px solid #FFC107;
        padding: 8px 14px;
        margin: 6px 0;
        border-radius: 0 8px 8px 0;
        transition: all 0.2s ease;
        font-size: 14px;
        line-height: 1.6;
    }
    .sentence-mixed:hover {
        background: rgba(255, 193, 7, 0.22);
    }
    .sentence-human {
        background: rgba(0, 212, 170, 0.10);
        border-left: 3px solid #00D4AA;
        padding: 8px 14px;
        margin: 6px 0;
        border-radius: 0 8px 8px 0;
        transition: all 0.2s ease;
        font-size: 14px;
        line-height: 1.6;
    }
    .sentence-human:hover {
        background: rgba(0, 212, 170, 0.20);
    }
    .sentence-score {
        float: right;
        font-weight: 700;
        font-size: 13px;
        padding: 2px 10px;
        border-radius: 20px;
        margin-left: 10px;
    }

    /* ── Verdict badge ── */
    .verdict-ai {
        background: linear-gradient(135deg, #FF4757, #FF6B81);
        color: white;
        padding: 8px 20px;
        border-radius: 30px;
        font-weight: 700;
        display: inline-block;
        font-size: 14px;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 15px rgba(255, 71, 87, 0.3);
    }
    .verdict-mixed {
        background: linear-gradient(135deg, #FFA502, #FFC312);
        color: #1A1D23;
        padding: 8px 20px;
        border-radius: 30px;
        font-weight: 700;
        display: inline-block;
        font-size: 14px;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 15px rgba(255, 165, 2, 0.3);
    }
    .verdict-human {
        background: linear-gradient(135deg, #00D4AA, #2ED573);
        color: #1A1D23;
        padding: 8px 20px;
        border-radius: 30px;
        font-weight: 700;
        display: inline-block;
        font-size: 14px;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 15px rgba(0, 212, 170, 0.3);
    }

    /* ── Progress bar animation ── */
    .stProgress > div > div > div > div {
        background: var(--gradient-1) !important;
        border-radius: 10px;
    }

    /* ── Tab styling ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 10px 20px;
        font-weight: 600;
        font-size: 14px;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(108, 99, 255, 0.15) !important;
        border-bottom: 3px solid var(--primary) !important;
    }

    /* ── Animated gradient header ── */
    .app-header {
        text-align: center;
        padding: 30px 0 20px;
        position: relative;
    }
    .app-title {
        font-size: 42px;
        font-weight: 900;
        background: var(--gradient-3);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 6px;
        animation: gradient-shift 4s ease infinite;
        background-size: 200% 200%;
    }
    .app-subtitle {
        font-size: 16px;
        color: var(--text-secondary);
        letter-spacing: 2px;
        font-weight: 400;
    }

    /* ── Section header ── */
    .section-header {
        font-size: 20px;
        font-weight: 700;
        color: var(--text-primary);
        margin: 24px 0 12px;
        padding-bottom: 8px;
        border-bottom: 2px solid var(--border-glow);
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* ── Info box ── */
    .info-box {
        background: rgba(108, 99, 255, 0.08);
        border: 1px solid rgba(108, 99, 255, 0.2);
        border-radius: 12px;
        padding: 16px 20px;
        font-size: 14px;
        color: var(--text-secondary);
        line-height: 1.6;
    }

    /* ── Explanation card ── */
    .explanation-card {
        background: linear-gradient(135deg, rgba(108, 99, 255, 0.08), rgba(0, 212, 170, 0.05));
        border: 1px solid rgba(108, 99, 255, 0.2);
        border-radius: 14px;
        padding: 22px;
        margin: 10px 0;
        line-height: 1.7;
    }

    /* ── Animations ── */
    @keyframes pulse-glow {
        0%, 100% { filter: brightness(1); }
        50% { filter: brightness(1.15); }
    }
    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes fade-in-up {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .fade-in {
        animation: fade-in-up 0.6s ease forwards;
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: var(--bg-dark); }
    ::-webkit-scrollbar-thumb {
        background: var(--primary-dark);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover { background: var(--primary); }

    /* ── Buttons ── */
    .stButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        border: 1px solid var(--border-glow) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(108, 99, 255, 0.25) !important;
    }

    /* ── Download button ── */
    .stDownloadButton > button {
        background: var(--gradient-1) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }

    /* ── Text area ── */
    .stTextArea textarea {
        border-radius: 12px !important;
        border: 1px solid var(--border-glow) !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 15px !important;
        line-height: 1.7 !important;
        transition: border-color 0.3s ease !important;
    }
    .stTextArea textarea:focus {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 3px rgba(108, 99, 255, 0.15) !important;
    }

    /* ── Expander ── */
    .streamlit-expanderHeader {
        font-weight: 600 !important;
        font-size: 15px !important;
        border-radius: 10px !important;
    }
    </style>
    """
