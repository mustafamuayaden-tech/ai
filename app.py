"""
app.py - AI vs Human Text Analyzer — Streamlit Application.

A sophisticated analysis tool that uses multiple detection methods to
distinguish between AI-generated and human-written content.
"""

from __future__ import annotations

import json
import time
from typing import Dict, Any, List, Optional

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd

from detectors import (
    AIDetector,
    generate_explanation,
    generate_writing_feedback,
    generate_fact_check,
)
from utils import (
    extract_text_from_file,
    count_words,
    count_characters,
    count_sentences,
    get_text_hash,
    calculate_readability,
    generate_json_report,
    generate_pdf_report,
    generate_csv_report,
    estimate_cost,
    get_custom_css,
    SAMPLE_AI_TEXT,
    SAMPLE_HUMAN_TEXT,
    SAMPLE_MIXED_TEXT,
)

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI vs Human — Text Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom CSS
st.markdown(get_custom_css(), unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# SESSION STATE DEFAULTS
# ──────────────────────────────────────────────────────────────────────────────
_defaults = {
    "api_key": "",
    "model": "gpt-4o-mini",
    "sensitivity": 1.0,
    "use_perplexity": True,
    "use_burstiness": True,
    "use_statistical": True,
    "use_transformer": False,
    "analysis_cache": {},
    "total_cost": 0.0,
    "analysis_count": 0,
    "batch_results": [],
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # ── Logo / title ──
    st.markdown(
        """
        <div style="text-align:center;padding:16px 0 10px;">
            <span style="font-size:42px;">🔬</span>
            <div style="font-size:18px;font-weight:800;
                        background:linear-gradient(135deg,#6C63FF,#00D4AA);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                        margin-top:6px;">
                AI vs Human
            </div>
            <div style="font-size:11px;color:#A0A4B0;letter-spacing:2px;
                        text-transform:uppercase;margin-top:2px;">
                Text Analyzer
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # ── API Key ──
    st.markdown("#### 🔑 API Configuration")
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        value=st.session_state.api_key,
        placeholder="sk-...",
        help="Required for explanations, writing feedback, and fact-checking. "
             "Core detection works without an API key.",
    )
    if api_key != st.session_state.api_key:
        st.session_state.api_key = api_key

    st.divider()

    # ── Advanced Settings ──
    with st.expander("⚙️ Advanced Settings", expanded=False):
        model = st.selectbox(
            "AI Model",
            ["gpt-4o-mini", "gpt-3.5-turbo", "gpt-4o"],
            index=["gpt-4o-mini", "gpt-3.5-turbo", "gpt-4o"].index(
                st.session_state.model
            ),
            help="Model used for explanations and feedback. "
                 "gpt-4o-mini is recommended for cost efficiency.",
        )
        st.session_state.model = model

        sensitivity = st.slider(
            "Detection Sensitivity",
            min_value=0.5,
            max_value=2.0,
            value=st.session_state.sensitivity,
            step=0.1,
            help="Higher values amplify detection signals. "
                 "1.0 is balanced; >1.5 is aggressive.",
        )
        st.session_state.sensitivity = sensitivity

        st.markdown("**Detection Methods**")
        st.session_state.use_perplexity = st.checkbox(
            "Perplexity Analysis", value=st.session_state.use_perplexity
        )
        st.session_state.use_burstiness = st.checkbox(
            "Burstiness Analysis", value=st.session_state.use_burstiness
        )
        st.session_state.use_statistical = st.checkbox(
            "Statistical Patterns", value=st.session_state.use_statistical
        )
        st.session_state.use_transformer = st.checkbox(
            "Transformer Model (slower)",
            value=st.session_state.use_transformer,
            help="Uses roberta-base-openai-detector. "
                 "Requires ~500 MB download on first use.",
        )

    st.divider()

    # ── Usage Stats ──
    st.markdown("#### 📊 Session Stats")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Analyses", st.session_state.analysis_count)
    col_s2.metric("Est. Cost", f"${st.session_state.total_cost:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <div class="app-header fade-in">
        <div class="app-title">AI vs Human Text Analyzer</div>
        <div class="app-subtitle">Advanced multi-method text origin detection</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# HELPER: build detector
# ══════════════════════════════════════════════════════════════════════════════
def _build_detector() -> AIDetector:
    methods = []
    if st.session_state.use_perplexity:
        methods.append("perplexity")
    if st.session_state.use_burstiness:
        methods.append("burstiness")
    if st.session_state.use_statistical:
        methods.append("statistical")
    if st.session_state.use_transformer:
        methods.append("transformer")
    if not methods:
        methods = ["perplexity", "burstiness", "statistical"]
    return AIDetector(
        methods=methods,
        use_transformer=st.session_state.use_transformer,
        sensitivity=st.session_state.sensitivity,
    )


# ══════════════════════════════════════════════════════════════════════════════
# HELPER: run analysis (with caching)
# ══════════════════════════════════════════════════════════════════════════════
def _run_analysis(text: str) -> Dict[str, Any]:
    """Run the full analysis pipeline, caching results by text hash."""
    text_hash = get_text_hash(text)
    cache_key = f"{text_hash}_{st.session_state.sensitivity}"

    if cache_key in st.session_state.analysis_cache:
        return st.session_state.analysis_cache[cache_key]

    detector = _build_detector()
    results = detector.get_consensus_score(text)
    results["readability"] = calculate_readability(text)
    results["word_count"] = count_words(text)
    results["char_count"] = count_characters(text)
    results["sentence_count"] = count_sentences(text)

    st.session_state.analysis_cache[cache_key] = results
    st.session_state.analysis_count += 1
    st.session_state.total_cost += estimate_cost(text, st.session_state.model)

    return results


# ══════════════════════════════════════════════════════════════════════════════
# CHART GENERATORS
# ══════════════════════════════════════════════════════════════════════════════
def _gauge_chart(probability: float) -> go.Figure:
    """Create a beautiful semicircular gauge chart."""
    if probability >= 70:
        bar_color = "#FF4757"
    elif probability >= 30:
        bar_color = "#FFC107"
    else:
        bar_color = "#00D4AA"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability,
        number={"suffix": "%", "font": {"size": 48, "color": "#FAFAFA", "family": "Inter"}},
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 2,
                "tickcolor": "#333",
                "tickfont": {"size": 12, "color": "#888"},
            },
            "bar": {"color": bar_color, "thickness": 0.3},
            "bgcolor": "rgba(26,29,35,0.5)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30], "color": "rgba(0,212,170,0.12)"},
                {"range": [30, 70], "color": "rgba(255,193,7,0.10)"},
                {"range": [70, 100], "color": "rgba(255,71,87,0.12)"},
            ],
            "threshold": {
                "line": {"color": "#FAFAFA", "width": 3},
                "thickness": 0.8,
                "value": probability,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(l=30, r=30, t=40, b=10),
        font=dict(family="Inter"),
    )
    return fig


def _method_breakdown_chart(breakdown: Dict[str, Dict]) -> go.Figure:
    """Horizontal bar chart of per-method scores."""
    names = [m.replace("_", " ").title() for m in breakdown]
    scores = [breakdown[m]["score"] for m in breakdown]
    colors = ["#FF4757" if s >= 70 else "#FFC107" if s >= 30 else "#00D4AA" for s in scores]

    fig = go.Figure(go.Bar(
        x=scores,
        y=names,
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(width=0),
            cornerradius=6,
        ),
        text=[f"{s:.1f}%" for s in scores],
        textposition="auto",
        textfont=dict(size=14, family="Inter", color="#FFF"),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=45 * max(len(names), 1) + 80,
        margin=dict(l=10, r=20, t=10, b=10),
        xaxis=dict(
            range=[0, 105], showgrid=False, zeroline=False,
            tickfont=dict(color="#888"),
        ),
        yaxis=dict(tickfont=dict(size=13, color="#CCC", family="Inter")),
        font=dict(family="Inter"),
    )
    return fig


def _sentence_distribution_chart(sentence_scores: List[Dict]) -> go.Figure:
    """Scatter plot of per-sentence AI probability."""
    indices = list(range(1, len(sentence_scores) + 1))
    scores = [s["score"] for s in sentence_scores]
    colors = ["#FF4757" if s >= 70 else "#FFC107" if s >= 30 else "#00D4AA" for s in scores]
    texts = [s["text"][:60] + "..." if len(s["text"]) > 60 else s["text"] for s in sentence_scores]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=indices,
        y=scores,
        mode="markers+lines",
        marker=dict(size=12, color=colors, line=dict(width=1, color="#333")),
        line=dict(color="rgba(108,99,255,0.3)", width=2),
        text=texts,
        hovertemplate="<b>Sentence %{x}</b><br>AI Score: %{y:.1f}%<br>%{text}<extra></extra>",
    ))
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,71,87,0.4)",
                  annotation_text="AI threshold", annotation_font_color="#FF4757")
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,212,170,0.4)",
                  annotation_text="Human threshold", annotation_font_color="#00D4AA")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=320,
        margin=dict(l=10, r=10, t=20, b=30),
        xaxis=dict(title="Sentence #", showgrid=False, tickfont=dict(color="#888")),
        yaxis=dict(title="AI Probability %", range=[-5, 105],
                   showgrid=True, gridcolor="rgba(255,255,255,0.05)",
                   tickfont=dict(color="#888")),
        font=dict(family="Inter"),
    )
    return fig


def _readability_radar(readability: Dict[str, Any]) -> go.Figure:
    """Radar chart of normalised readability metrics."""
    categories = [
        "Reading Ease", "Grade Level", "Gunning Fog",
        "Coleman-Liau", "ARI", "Dale-Chall",
    ]
    raw = [
        readability.get("flesch_reading_ease", 0),
        readability.get("flesch_kincaid_grade", 0),
        readability.get("gunning_fog", 0),
        readability.get("coleman_liau", 0),
        readability.get("ari", 0),
        readability.get("dale_chall", 0),
    ]
    # Normalise to 0-100 for radar
    maxes = [120, 20, 20, 20, 20, 12]
    normed = [min(abs(r) / m * 100, 100) for r, m in zip(raw, maxes)]

    fig = go.Figure(go.Scatterpolar(
        r=normed + [normed[0]],
        theta=categories + [categories[0]],
        fill="toself",
        fillcolor="rgba(108,99,255,0.15)",
        line=dict(color="#6C63FF", width=2),
        marker=dict(size=6, color="#6C63FF"),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True, range=[0, 100],
                gridcolor="rgba(255,255,255,0.08)",
                tickfont=dict(size=10, color="#888"),
            ),
            angularaxis=dict(
                tickfont=dict(size=12, color="#CCC", family="Inter"),
                gridcolor="rgba(255,255,255,0.08)",
            ),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=340,
        margin=dict(l=60, r=60, t=40, b=40),
        font=dict(family="Inter"),
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# MAIN INPUT AREA
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    '<div class="section-header">📝 Input Text</div>',
    unsafe_allow_html=True,
)

# Tabs for single / batch
input_tab, batch_tab = st.tabs(["📄 Single Analysis", "📁 Batch Analysis"])

with input_tab:
    # ── Sample text button callbacks ──
    def _set_sample(text: str) -> None:
        st.session_state["text_area_main"] = text

    sample_cols = st.columns(4)
    with sample_cols[0]:
        st.button("🤖 AI Sample", use_container_width=True, key="btn_ai",
                   on_click=_set_sample, args=(SAMPLE_AI_TEXT,))
    with sample_cols[1]:
        st.button("👤 Human Sample", use_container_width=True, key="btn_human",
                   on_click=_set_sample, args=(SAMPLE_HUMAN_TEXT,))
    with sample_cols[2]:
        st.button("🔀 Mixed Sample", use_container_width=True, key="btn_mixed",
                   on_click=_set_sample, args=(SAMPLE_MIXED_TEXT,))
    with sample_cols[3]:
        st.button("🗑️ Clear", use_container_width=True, key="btn_clear",
                   on_click=_set_sample, args=("",))

    # ── Text input ──
    text_input = st.text_area(
        "Paste your text here",
        height=220,
        placeholder="Paste your text here (essay, article, email)...",
        label_visibility="collapsed",
        key="text_area_main",
    )

    # ── File upload ──
    uploaded = st.file_uploader(
        "Or upload a file",
        type=["txt", "docx", "pdf"],
        help="Supported formats: .txt, .docx, .pdf (max 50 MB)",
    )
    if uploaded is not None:
        try:
            file_text = extract_text_from_file(uploaded)
            if st.session_state.get("text_area_main", "") != file_text:
                st.session_state["text_area_main"] = file_text
                st.success(f"✅ Extracted {count_words(file_text)} words from **{uploaded.name}**")
                st.rerun()
        except Exception as exc:
            st.error(f"Error reading file: {exc}")

    # ── Live stats ──
    if text_input:
        w, c, s = count_words(text_input), count_characters(text_input), count_sentences(text_input)
        m1, m2, m3 = st.columns(3)
        m1.markdown(
            f'<div class="metric-card"><div class="metric-value">{w:,}</div>'
            f'<div class="metric-label">Words</div></div>',
            unsafe_allow_html=True,
        )
        m2.markdown(
            f'<div class="metric-card"><div class="metric-value">{c:,}</div>'
            f'<div class="metric-label">Characters</div></div>',
            unsafe_allow_html=True,
        )
        m3.markdown(
            f'<div class="metric-card"><div class="metric-value">{s}</div>'
            f'<div class="metric-label">Sentences</div></div>',
            unsafe_allow_html=True,
        )

    # ── Analyze button ──
    st.markdown("")
    analyze_btn = st.button(
        "🚀 Analyze Text",
        use_container_width=True,
        type="primary",
        disabled=not text_input or len(text_input.strip()) < 20,
    )

    # ──────────────────────────────────────────────────────────────────────
    # RESULTS
    # ──────────────────────────────────────────────────────────────────────
    if analyze_btn and text_input and len(text_input.strip()) >= 20:
        with st.spinner("🔍 Analyzing text with multiple detection methods..."):
            progress = st.progress(0, text="Initializing detectors...")
            time.sleep(0.3)
            progress.progress(20, text="Running perplexity analysis...")
            time.sleep(0.2)
            progress.progress(40, text="Calculating burstiness...")
            time.sleep(0.2)
            progress.progress(60, text="Statistical pattern matching...")
            time.sleep(0.2)

            results = _run_analysis(text_input)

            progress.progress(80, text="Generating results...")
            time.sleep(0.2)
            progress.progress(100, text="Complete!")
            time.sleep(0.3)
            progress.empty()

        # Store for other tabs
        st.session_state["last_results"] = results
        st.session_state["last_text"] = text_input

    # ── Display results if available ──
    if "last_results" in st.session_state and st.session_state.get("last_text"):
        results = st.session_state["last_results"]
        text_input = st.session_state["last_text"]
        ai_prob = results["ai_probability"]

        # ── Verdict ──
        if ai_prob >= 70:
            verdict_class = "verdict-ai"
            verdict_text = "🤖 Likely AI-Generated"
            verdict_emoji = "🔴"
        elif ai_prob >= 30:
            verdict_class = "verdict-mixed"
            verdict_text = "🔀 Mixed / Uncertain"
            verdict_emoji = "🟡"
        else:
            verdict_class = "verdict-human"
            verdict_text = "👤 Likely Human-Written"
            verdict_emoji = "🟢"

        st.markdown("---")
        st.markdown(
            '<div class="section-header">📊 Analysis Results</div>',
            unsafe_allow_html=True,
        )

        # ── TOP ROW: Gauge + Verdict + Confidence ──
        r1, r2 = st.columns([3, 2])

        with r1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.plotly_chart(_gauge_chart(ai_prob), use_container_width=True, key="gauge")
            st.markdown(
                f'<div style="text-align:center;margin-top:-10px;">'
                f'<span class="{verdict_class}">{verdict_text}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with r2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown(
                f'<div class="gauge-container">'
                f'<div class="gauge-value">{ai_prob:.1f}%</div>'
                f'<div class="gauge-label">AI Probability</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            conf = results["confidence"]
            agree = results["methods_agreeing"]
            total = len(results["method_breakdown"])
            st.markdown(
                f'<div style="text-align:center;color:#A0A4B0;font-size:14px;">'
                f'Confidence: <b style="color:#6C63FF;">{conf}</b> &nbsp;|&nbsp; '
                f'{agree}/{total} methods agree'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

        # ── FEATURE TABS ──
        tabs = st.tabs([
            "🔬 Core Analysis",
            "🗺️ Sentence Map",
            "📖 Readability",
            "✍️ Writing Feedback",
            "🔍 Plagiarism Check",
            "✅ Fact Check",
        ])

        # ────── TAB 1: Core Analysis ──────
        with tabs[0]:
            st.markdown("##### Method Breakdown")
            breakdown = results.get("method_breakdown", {})
            if breakdown:
                st.plotly_chart(
                    _method_breakdown_chart(breakdown),
                    use_container_width=True,
                    key="method_bar",
                )

                # Detail expanders
                for method, info in breakdown.items():
                    with st.expander(
                        f"📋 {method.replace('_', ' ').title()} — "
                        f"{info['score']:.1f}% ({info['verdict']})"
                    ):
                        details = info.get("details", {})
                        if details:
                            for k, v in details.items():
                                st.markdown(
                                    f"- **{k.replace('_', ' ').title()}**: `{v}`"
                                )
                        else:
                            st.info("No detailed metrics available for this method.")

            # Explanation
            st.markdown("##### 💡 Explanation")
            if st.session_state.api_key:
                if st.button("Generate AI Explanation", key="btn_explain"):
                    with st.spinner("Generating explanation..."):
                        explanation = generate_explanation(
                            text_input, results,
                            st.session_state.api_key,
                            st.session_state.model,
                        )
                    st.markdown(
                        f'<div class="explanation-card">{explanation}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                # Provide a heuristic explanation
                reasons = []
                if ai_prob >= 60:
                    if breakdown.get("statistical", {}).get("details", {}).get("ai_phrase_density", 0) > 2:
                        reasons.append("High density of formal transition phrases typically used by AI")
                    if breakdown.get("burstiness", {}).get("details", {}).get("coefficient_of_variation", 1) < 0.35:
                        reasons.append("Very uniform sentence structure with low variation")
                    if breakdown.get("statistical", {}).get("details", {}).get("pronoun_ratio", 1) < 0.02:
                        reasons.append("Absence of personal pronouns suggesting non-personal writing")
                    if breakdown.get("statistical", {}).get("details", {}).get("contraction_rate", 1) < 0.005:
                        reasons.append("Lack of contractions common in natural human speech")
                else:
                    if breakdown.get("statistical", {}).get("details", {}).get("pronoun_ratio", 0) > 0.04:
                        reasons.append("Frequent use of personal pronouns")
                    if breakdown.get("burstiness", {}).get("details", {}).get("coefficient_of_variation", 0) > 0.5:
                        reasons.append("Natural variation in sentence length and structure")
                    if breakdown.get("statistical", {}).get("details", {}).get("human_marker_density", 0) > 1:
                        reasons.append("Presence of conversational markers and informal language")

                if reasons:
                    reason_html = "".join(f"<li>{r}</li>" for r in reasons)
                    st.markdown(
                        f'<div class="explanation-card">'
                        f'<b>Key signals detected:</b><ul>{reason_html}</ul>'
                        f'<br><em style="color:#A0A4B0;">Add an OpenAI API key for '
                        f'a more detailed AI-generated explanation.</em></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="info-box">Enter an OpenAI API key in the '
                        'sidebar for detailed AI-powered explanations.</div>',
                        unsafe_allow_html=True,
                    )

        # ────── TAB 2: Sentence Map ──────
        with tabs[1]:
            sentence_scores = results.get("sentence_scores", [])
            if sentence_scores:
                st.markdown("##### Sentence-by-Sentence AI Probability")
                st.plotly_chart(
                    _sentence_distribution_chart(sentence_scores),
                    use_container_width=True,
                    key="sentence_scatter",
                )

                show_highlight = st.toggle("Show color-coded sentences", value=True, key="tgl_highlight")

                if show_highlight:
                    for i, ss in enumerate(sentence_scores, 1):
                        sc = ss["score"]
                        if sc >= 70:
                            cls = "sentence-ai"
                            emoji = "🔴"
                            sc_color = "#FF4757"
                        elif sc >= 30:
                            cls = "sentence-mixed"
                            emoji = "🟡"
                            sc_color = "#FFC107"
                        else:
                            cls = "sentence-human"
                            emoji = "🟢"
                            sc_color = "#00D4AA"

                        st.markdown(
                            f'<div class="{cls}" title="AI Probability: {sc:.1f}%">'
                            f'<span class="sentence-score" style="color:{sc_color};">'
                            f'{emoji} {sc:.1f}%</span>'
                            f'<strong>[{i}]</strong> {ss["text"]}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
            else:
                st.info("No sentences to analyze. Provide longer text for sentence-level analysis.")

        # ────── TAB 3: Readability ──────
        with tabs[2]:
            readability = results.get("readability", {})
            if readability:
                rcol1, rcol2 = st.columns([2, 3])
                with rcol1:
                    st.markdown("##### Key Metrics")
                    r_metrics = {
                        "📊 Flesch Reading Ease": readability.get("flesch_reading_ease", 0),
                        "🎓 Flesch-Kincaid Grade": readability.get("flesch_kincaid_grade", 0),
                        "🌫️ Gunning Fog Index": readability.get("gunning_fog", 0),
                        "📏 Coleman-Liau Index": readability.get("coleman_liau", 0),
                        "📐 ARI": readability.get("ari", 0),
                        "📚 Dale-Chall Score": readability.get("dale_chall", 0),
                    }
                    for label, val in r_metrics.items():
                        st.metric(label, val)

                with rcol2:
                    st.markdown("##### Readability Radar")
                    st.plotly_chart(
                        _readability_radar(readability),
                        use_container_width=True,
                        key="radar",
                    )

                st.markdown("---")
                sc1, sc2, sc3, sc4 = st.columns(4)
                sc1.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value">{readability.get("avg_sentence_length", 0)}</div>'
                    f'<div class="metric-label">Avg Sentence Length</div></div>',
                    unsafe_allow_html=True,
                )
                sc2.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value">{readability.get("avg_word_length", 0)}</div>'
                    f'<div class="metric-label">Avg Word Length</div></div>',
                    unsafe_allow_html=True,
                )
                sc3.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value">{readability.get("complex_word_pct", 0)}%</div>'
                    f'<div class="metric-label">Complex Words</div></div>',
                    unsafe_allow_html=True,
                )
                sc4.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value">{readability.get("reading_time_min", 0)} min</div>'
                    f'<div class="metric-label">Reading Time</div></div>',
                    unsafe_allow_html=True,
                )

                st.markdown("")
                st.markdown(
                    f'<div class="info-box">📚 <b>Grade Level:</b> '
                    f'{readability.get("grade_level", "N/A")} &nbsp;—&nbsp; '
                    f'This text is most appropriate for '
                    f'{readability.get("grade_level", "N/A").lower()} readers.</div>',
                    unsafe_allow_html=True,
                )

        # ────── TAB 4: Writing Feedback ──────
        with tabs[3]:
            if st.session_state.api_key:
                if st.button("📝 Generate Writing Feedback", key="btn_feedback"):
                    with st.spinner("Analyzing writing quality..."):
                        feedback = generate_writing_feedback(
                            text_input,
                            st.session_state.api_key,
                            st.session_state.model,
                        )
                    st.markdown(
                        f'<div class="explanation-card">{feedback}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    '<div class="info-box">🔑 Enter an OpenAI API key in the '
                    'sidebar to get AI-powered writing feedback including grammar, '
                    'style, and clarity suggestions.</div>',
                    unsafe_allow_html=True,
                )

        # ────── TAB 5: Plagiarism Check ──────
        with tabs[4]:
            st.markdown(
                '<div class="glass-card">'
                '<div style="text-align:center;padding:30px 0;">'
                '<span style="font-size:48px;">🚧</span>'
                '<h3 style="color:#FFC107;margin-top:12px;">Coming Soon</h3>'
                '<p style="color:#A0A4B0;">Plagiarism checking will be integrated '
                'in a future update using academic databases and web search APIs.</p>'
                '<p style="color:#666;font-size:13px;">Planned integrations: '
                'Copyscape API, Google Scholar, CrossRef</p>'
                '</div></div>',
                unsafe_allow_html=True,
            )

        # ────── TAB 6: Fact Check ──────
        with tabs[5]:
            if st.session_state.api_key:
                if st.button("✅ Run Fact Check", key="btn_fact"):
                    with st.spinner("Fact-checking claims..."):
                        fact_result = generate_fact_check(
                            text_input,
                            st.session_state.api_key,
                            st.session_state.model,
                        )
                    st.markdown(
                        f'<div class="explanation-card">{fact_result}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    '<div class="info-box">🔑 Enter an OpenAI API key in the '
                    'sidebar to fact-check key claims in the text using AI.</div>',
                    unsafe_allow_html=True,
                )

        # ── Download Results ──
        st.markdown("---")
        st.markdown(
            '<div class="section-header">📥 Export Results</div>',
            unsafe_allow_html=True,
        )
        dl1, dl2 = st.columns(2)
        with dl1:
            json_data = generate_json_report(results)
            st.download_button(
                "📄 Download JSON Report",
                data=json_data,
                file_name="ai_analysis_report.json",
                mime="application/json",
                use_container_width=True,
            )
        with dl2:
            try:
                pdf_data = generate_pdf_report(results)
                st.download_button(
                    "📑 Download PDF Report",
                    data=pdf_data,
                    file_name="ai_analysis_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception:
                st.button("📑 PDF (install reportlab)", disabled=True,
                          use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# BATCH ANALYSIS TAB
# ══════════════════════════════════════════════════════════════════════════════
with batch_tab:
    st.markdown("##### 📁 Upload Multiple Files for Batch Processing")
    batch_files = st.file_uploader(
        "Upload files",
        type=["txt", "docx", "pdf"],
        accept_multiple_files=True,
        key="batch_uploader",
        label_visibility="collapsed",
    )

    if batch_files:
        st.info(f"📂 {len(batch_files)} file(s) ready for analysis")

        if st.button("🚀 Analyze All Files", use_container_width=True, key="btn_batch"):
            batch_results = []
            progress = st.progress(0)

            for idx, f in enumerate(batch_files):
                progress.progress(
                    (idx) / len(batch_files),
                    text=f"Processing {f.name}...",
                )
                try:
                    file_text = extract_text_from_file(f)
                    res = _run_analysis(file_text)
                    res["filename"] = f.name
                    batch_results.append(res)
                except Exception as exc:
                    batch_results.append({
                        "filename": f.name,
                        "ai_probability": -1,
                        "confidence": "Error",
                        "error": str(exc),
                    })

            progress.progress(1.0, text="Complete!")
            st.session_state.batch_results = batch_results

    # ── Display batch results ──
    if st.session_state.batch_results:
        st.markdown("##### 📊 Batch Results")

        for br in st.session_state.batch_results:
            fname = br.get("filename", "Unknown")
            prob = br.get("ai_probability", -1)
            conf = br.get("confidence", "N/A")

            if prob < 0:
                st.error(f"❌ **{fname}**: {br.get('error', 'Unknown error')}")
                continue

            if prob >= 70:
                vc, emoji = "verdict-ai", "🔴"
            elif prob >= 30:
                vc, emoji = "verdict-mixed", "🟡"
            else:
                vc, emoji = "verdict-human", "🟢"

            st.markdown(
                f'<div class="glass-card" style="display:flex;'
                f'justify-content:space-between;align-items:center;">'
                f'<div><b>{fname}</b><br>'
                f'<span style="color:#A0A4B0;font-size:13px;">'
                f'{br.get("word_count", 0)} words · Confidence: {conf}'
                f'</span></div>'
                f'<span class="{vc}">{emoji} {prob:.1f}%</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        csv_data = generate_csv_report(st.session_state.batch_results)
        st.download_button(
            "📥 Download Batch CSV",
            data=csv_data,
            file_name="batch_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;padding:20px 0;color:#555;font-size:13px;">
        <div style="font-weight:600;color:#6C63FF;margin-bottom:4px;">
            AI vs Human Text Analyzer
        </div>
        <div>
            Built with Streamlit · Multi-method detection engine ·
            <span style="color:#888;">v1.0.0</span>
        </div>
        <div style="margin-top:8px;font-size:12px;color:#444;">
            ⚠️ This tool provides estimates only. No AI detector is 100% accurate.
            Results should be used as one factor in a broader assessment.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
