"""
detectors.py - Multi-method AI text detection engine.

Implements perplexity scoring, burstiness analysis, statistical pattern
detection, and optional transformer-based classification.  All methods
feed into a weighted consensus score.
"""

from __future__ import annotations

import re
import math
import string
from collections import Counter
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats

import nltk

# ── Ensure tokeniser data is available ──
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPER CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
# Transition phrases favoured by LLMs
AI_TRANSITION_PHRASES: List[str] = [
    "furthermore", "moreover", "additionally", "consequently",
    "nevertheless", "in conclusion", "it is worth noting",
    "it is important to note", "significantly", "subsequently",
    "in this context", "it can be observed", "this suggests",
    "the implementation of", "the utilization of", "paradigm shift",
    "comprehensive", "facilitate", "leverage", "utilize",
    "streamline", "optimize", "enhance", "robust",
    "in light of", "it should be noted", "with respect to",
    "in the context of", "plays a crucial role", "is essential",
    "delve", "tapestry", "multifaceted", "holistic",
    "synergy", "ecosystem", "landscape", "framework",
]

# Common human filler / conversational markers
HUMAN_MARKERS: List[str] = [
    "i think", "i mean", "you know", "honestly", "basically",
    "actually", "kinda", "sort of", "pretty much", "like",
    "anyway", "well,", "so,", "but yeah", "i guess",
    "lol", "haha", "lmao", "omg", "tbh", "imo",
    "btw", "idk", "ngl", "bruh", "dude",
    "!", "...", "–", "—",
]

# Uniform sentence starters typical of AI
AI_SENTENCE_STARTERS: List[str] = [
    "this", "the", "it", "these", "those",
    "however", "furthermore", "moreover", "additionally",
    "consequently", "nevertheless", "in", "through",
    "by", "with", "as", "such",
]


# ══════════════════════════════════════════════════════════════════════════════
# PerplexityDetector – estimates how "predictable" the text is
# ══════════════════════════════════════════════════════════════════════════════
class PerplexityDetector:
    """Heuristic perplexity proxy using character-level entropy and
    word-frequency uniformity.  Lower values → more AI-like."""

    @staticmethod
    def _char_entropy(text: str) -> float:
        freq = Counter(text.lower())
        total = sum(freq.values())
        return -sum(
            (c / total) * math.log2(c / total)
            for c in freq.values() if c > 0
        )

    @staticmethod
    def _word_entropy(text: str) -> float:
        words = text.lower().split()
        freq = Counter(words)
        total = sum(freq.values())
        return -sum(
            (c / total) * math.log2(c / total)
            for c in freq.values() if c > 0
        )

    @staticmethod
    def _bigram_entropy(text: str) -> float:
        words = text.lower().split()
        if len(words) < 2:
            return 0.0
        bigrams = [(words[i], words[i + 1]) for i in range(len(words) - 1)]
        freq = Counter(bigrams)
        total = sum(freq.values())
        return -sum(
            (c / total) * math.log2(c / total)
            for c in freq.values() if c > 0
        )

    @staticmethod
    def _vocabulary_richness(text: str) -> float:
        words = text.lower().split()
        if not words:
            return 0.0
        return len(set(words)) / len(words)

    def score(self, text: str) -> Dict[str, Any]:
        """Return a perplexity-proxy AI probability (0-100)."""
        if len(text.split()) < 5:
            return {"score": 50.0, "details": {}, "verdict": "Insufficient text"}

        char_ent = self._char_entropy(text)
        word_ent = self._word_entropy(text)
        bigram_ent = self._bigram_entropy(text)
        vocab_rich = self._vocabulary_richness(text)

        # AI text tends toward moderate entropy, high vocab richness,
        # and lower bigram entropy (more predictable word pairs).
        ai_signals = 0.0

        # Character entropy – AI hovers in a narrow band
        if 3.8 <= char_ent <= 4.5:
            ai_signals += 15
        elif char_ent < 3.8:
            ai_signals += 5

        # Word entropy – AI tends toward moderate values
        if 7.0 <= word_ent <= 10.0:
            ai_signals += 15
        elif word_ent > 10.0:
            ai_signals -= 5

        # Bigram entropy – lower = more predictable
        if bigram_ent < 8.0:
            ai_signals += 15
        elif bigram_ent > 10.0:
            ai_signals -= 10

        # Vocabulary richness – AI tends to be uniformly rich
        if 0.55 <= vocab_rich <= 0.75:
            ai_signals += 15
        elif vocab_rich < 0.45:
            ai_signals -= 10

        probability = max(0.0, min(100.0, 50 + ai_signals))

        details = {
            "char_entropy": round(char_ent, 3),
            "word_entropy": round(word_ent, 3),
            "bigram_entropy": round(bigram_ent, 3),
            "vocabulary_richness": round(vocab_rich, 3),
        }
        return {
            "score": round(probability, 1),
            "details": details,
            "verdict": _verdict(probability),
        }


# ══════════════════════════════════════════════════════════════════════════════
# BurstinessDetector – measures variance in sentence structure
# ══════════════════════════════════════════════════════════════════════════════
class BurstinessDetector:
    """Low burstiness (uniform sentences) → more likely AI."""

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        return [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]

    def score(self, text: str) -> Dict[str, Any]:
        sentences = self._split_sentences(text)
        if len(sentences) < 3:
            return {"score": 50.0, "details": {}, "verdict": "Insufficient text"}

        lengths = [len(s.split()) for s in sentences]
        arr = np.array(lengths, dtype=float)

        mean_len = float(np.mean(arr))
        std_len = float(np.std(arr))
        cv = std_len / mean_len if mean_len else 0          # coefficient of variation
        range_ratio = (max(lengths) - min(lengths)) / mean_len if mean_len else 0

        # Sentence-start diversity
        starters = [s.split()[0].lower() for s in sentences if s.split()]
        unique_start_ratio = len(set(starters)) / len(starters) if starters else 0

        # Punctuation variety
        punct_counts = [sum(1 for c in s if c in "!?,;:—–-()\"'") for s in sentences]
        punct_var = float(np.std(punct_counts)) if len(punct_counts) > 1 else 0.0

        # Score: low CV, low range, low punctuation variance → AI
        ai_prob = 50.0
        if cv < 0.35:
            ai_prob += 20
        elif cv > 0.6:
            ai_prob -= 20

        if range_ratio < 1.0:
            ai_prob += 10
        elif range_ratio > 2.0:
            ai_prob -= 10

        if unique_start_ratio < 0.5:
            ai_prob += 10
        elif unique_start_ratio > 0.8:
            ai_prob -= 10

        if punct_var < 1.0:
            ai_prob += 10
        elif punct_var > 2.0:
            ai_prob -= 10

        ai_prob = max(0.0, min(100.0, ai_prob))

        details = {
            "mean_sentence_length": round(mean_len, 1),
            "std_sentence_length": round(std_len, 1),
            "coefficient_of_variation": round(cv, 3),
            "range_ratio": round(range_ratio, 2),
            "unique_starter_ratio": round(unique_start_ratio, 2),
            "punctuation_variance": round(punct_var, 2),
        }
        return {"score": round(ai_prob, 1), "details": details, "verdict": _verdict(ai_prob)}


# ══════════════════════════════════════════════════════════════════════════════
# StatisticalDetector – lexical & structural fingerprints
# ══════════════════════════════════════════════════════════════════════════════
class StatisticalDetector:
    """Looks for AI-typical lexical patterns, transition-phrase density,
    pronoun usage, and sentence-starter uniformity."""

    def score(self, text: str) -> Dict[str, Any]:
        words = text.lower().split()
        if len(words) < 10:
            return {"score": 50.0, "details": {}, "verdict": "Insufficient text"}

        text_lower = text.lower()
        word_count = len(words)

        # ── AI transition phrases ──
        ai_phrase_hits = sum(
            1 for p in AI_TRANSITION_PHRASES if p in text_lower
        )
        ai_phrase_density = ai_phrase_hits / (word_count / 100)

        # ── Human markers ──
        human_hits = sum(1 for m in HUMAN_MARKERS if m in text_lower)
        human_density = human_hits / (word_count / 100)

        # ── Personal pronoun ratio ──
        personal = {"i", "me", "my", "we", "us", "our", "you", "your"}
        pronoun_ratio = sum(1 for w in words if w in personal) / word_count

        # ── Sentence-starter diversity ──
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        starters = [s.split()[0].lower() for s in sentences if s.split()]
        ai_starter_ratio = (
            sum(1 for s in starters if s in AI_SENTENCE_STARTERS) / len(starters)
            if starters else 0
        )

        # ── Word-length distribution uniformity ──
        wl = [len(w.strip(string.punctuation)) for w in words if w.strip(string.punctuation)]
        wl_std = float(np.std(wl)) if wl else 0

        # ── Contraction usage ──
        contractions = sum(1 for w in words if "'" in w and len(w) > 2)
        contraction_rate = contractions / word_count

        # ── Aggregate ──
        ai_prob = 50.0
        ai_prob += min(ai_phrase_density * 5, 25)
        ai_prob -= min(human_density * 5, 25)
        if pronoun_ratio < 0.02:
            ai_prob += 10
        elif pronoun_ratio > 0.05:
            ai_prob -= 15
        if ai_starter_ratio > 0.6:
            ai_prob += 10
        elif ai_starter_ratio < 0.3:
            ai_prob -= 10
        if wl_std < 2.0:
            ai_prob += 5
        if contraction_rate < 0.005:
            ai_prob += 8
        elif contraction_rate > 0.02:
            ai_prob -= 10

        ai_prob = max(0.0, min(100.0, ai_prob))

        details = {
            "ai_phrase_density": round(ai_phrase_density, 2),
            "human_marker_density": round(human_density, 2),
            "pronoun_ratio": round(pronoun_ratio, 3),
            "ai_starter_ratio": round(ai_starter_ratio, 2),
            "word_length_std": round(wl_std, 2),
            "contraction_rate": round(contraction_rate, 3),
        }
        return {"score": round(ai_prob, 1), "details": details, "verdict": _verdict(ai_prob)}


# ══════════════════════════════════════════════════════════════════════════════
# TransformerDetector – Optional deep-learning classifier
# ══════════════════════════════════════════════════════════════════════════════
class TransformerDetector:
    """Uses a HuggingFace zero-shot or fine-tuned model.
    Falls back gracefully if the model is unavailable."""

    def __init__(self, model_name: str = "roberta-base-openai-detector"):
        self.model_name = model_name
        self._pipe = None
        self._available = False
        self._load_error: Optional[str] = None
        self._try_load()

    def _try_load(self) -> None:
        try:
            from transformers import pipeline
            self._pipe = pipeline(
                "text-classification",
                model=f"openai-community/{self.model_name}",
                truncation=True,
                max_length=512,
            )
            self._available = True
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def score(self, text: str) -> Dict[str, Any]:
        if not self._available:
            return {
                "score": 50.0,
                "details": {"error": self._load_error or "Model not loaded"},
                "verdict": "Model unavailable",
            }
        try:
            result = self._pipe(text[:512])[0]
            # Model outputs "LABEL_0" (Real/Human) or "LABEL_1" (Fake/AI)
            label = result["label"]
            conf = result["score"]
            if label in ("Fake", "LABEL_1"):
                ai_prob = conf * 100
            else:
                ai_prob = (1 - conf) * 100
            return {
                "score": round(ai_prob, 1),
                "details": {"model_label": label, "model_confidence": round(conf, 4)},
                "verdict": _verdict(ai_prob),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "score": 50.0,
                "details": {"error": str(exc)},
                "verdict": "Error",
            }


# ══════════════════════════════════════════════════════════════════════════════
# Per-sentence scoring helper
# ══════════════════════════════════════════════════════════════════════════════
def score_sentence(sentence: str) -> float:
    """Return an AI-probability (0–100) for a single sentence."""
    if len(sentence.split()) < 3:
        return 50.0

    text_lower = sentence.lower()
    ai_prob = 50.0

    # Transition / formal phrases
    hits = sum(1 for p in AI_TRANSITION_PHRASES if p in text_lower)
    ai_prob += min(hits * 12, 30)

    # Human markers
    human_hits = sum(1 for m in HUMAN_MARKERS if m in text_lower)
    ai_prob -= min(human_hits * 12, 30)

    # Sentence length
    wc = len(sentence.split())
    if 15 <= wc <= 25:
        ai_prob += 8
    elif wc > 35 or wc < 6:
        ai_prob -= 8

    # Personal pronouns
    words = text_lower.split()
    personal = {"i", "me", "my", "we", "us", "our", "you", "your"}
    p_ratio = sum(1 for w in words if w in personal) / max(len(words), 1)
    if p_ratio == 0:
        ai_prob += 8
    elif p_ratio > 0.1:
        ai_prob -= 10

    # Contractions
    if any("'" in w and len(w) > 2 for w in words):
        ai_prob -= 8

    return max(0.0, min(100.0, ai_prob))


# ══════════════════════════════════════════════════════════════════════════════
# AIDetector – orchestrates all methods
# ══════════════════════════════════════════════════════════════════════════════
class AIDetector:
    """Main detection class that runs multiple methods and aggregates
    their results into a single consensus score."""

    DEFAULT_WEIGHTS: Dict[str, float] = {
        "perplexity": 0.25,
        "burstiness": 0.25,
        "statistical": 0.30,
        "transformer": 0.20,
    }

    def __init__(
        self,
        methods: Optional[List[str]] = None,
        use_transformer: bool = False,
        sensitivity: float = 1.0,
    ) -> None:
        self.sensitivity = max(0.5, min(2.0, sensitivity))
        self._perplexity = PerplexityDetector()
        self._burstiness = BurstinessDetector()
        self._statistical = StatisticalDetector()
        self._transformer: Optional[TransformerDetector] = None

        if use_transformer:
            self._transformer = TransformerDetector()

        if methods is None:
            self.methods = ["perplexity", "burstiness", "statistical"]
            if use_transformer and self._transformer and self._transformer.available:
                self.methods.append("transformer")
        else:
            self.methods = methods

    # ── Individual method runners ──
    def calculate_perplexity(self, text: str) -> Dict[str, Any]:
        return self._perplexity.score(text)

    def calculate_burstiness(self, text: str) -> Dict[str, Any]:
        return self._burstiness.score(text)

    def statistical_analysis(self, text: str) -> Dict[str, Any]:
        return self._statistical.score(text)

    def transformer_analysis(self, text: str) -> Dict[str, Any]:
        if self._transformer:
            return self._transformer.score(text)
        return {"score": 50.0, "details": {}, "verdict": "Not enabled"}

    # ── Consensus ──
    def get_consensus_score(self, text: str) -> Dict[str, Any]:
        """Run all enabled methods and return an aggregated result dict."""
        results: Dict[str, Dict[str, Any]] = {}
        scores: List[float] = []
        weights: List[float] = []

        dispatch = {
            "perplexity": self.calculate_perplexity,
            "burstiness": self.calculate_burstiness,
            "statistical": self.statistical_analysis,
            "transformer": self.transformer_analysis,
        }

        for method in self.methods:
            fn = dispatch.get(method)
            if fn is None:
                continue
            res = fn(text)
            results[method] = res
            scores.append(res["score"])
            weights.append(self.DEFAULT_WEIGHTS.get(method, 0.2))

        if not scores:
            return {
                "ai_probability": 50.0,
                "confidence": "Low",
                "method_breakdown": {},
                "methods_agreeing": 0,
                "sentence_scores": [],
            }

        # Weighted average
        w_arr = np.array(weights)
        w_arr = w_arr / w_arr.sum()
        raw = float(np.dot(scores, w_arr))

        # Sensitivity adjustment
        adjusted = 50 + (raw - 50) * self.sensitivity
        ai_probability = max(0.0, min(100.0, adjusted))

        # Confidence based on agreement
        above_60 = sum(1 for s in scores if s > 60)
        below_40 = sum(1 for s in scores if s < 40)
        methods_agreeing = max(above_60, below_40)

        if methods_agreeing >= len(scores):
            confidence = "High"
        elif methods_agreeing >= len(scores) * 0.6:
            confidence = "Medium"
        else:
            confidence = "Low"

        # Per-sentence breakdown
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
        sentence_scores = [
            {"text": s, "score": round(score_sentence(s), 1)}
            for s in sentences
        ]

        return {
            "ai_probability": round(ai_probability, 1),
            "confidence": confidence,
            "method_breakdown": results,
            "methods_agreeing": methods_agreeing,
            "sentence_scores": sentence_scores,
        }


# ══════════════════════════════════════════════════════════════════════════════
# GPT-based Explanation Generator
# ══════════════════════════════════════════════════════════════════════════════
def generate_explanation(
    text: str,
    results: Dict[str, Any],
    api_key: str,
    model: str = "gpt-4o-mini",
) -> str:
    """Use OpenAI to produce a human-friendly explanation of the analysis."""
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        prompt = _build_explanation_prompt(text, results)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert linguist who can explain why a piece "
                        "of text appears to be AI-generated or human-written. "
                        "Provide your explanation in clear, accessible language. "
                        "Use bullet points for key observations. Be concise."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=600,
            temperature=0.4,
        )
        return resp.choices[0].message.content or "No explanation generated."
    except Exception as exc:  # noqa: BLE001
        return f"⚠️ Could not generate explanation: {exc}"


def generate_writing_feedback(
    text: str,
    api_key: str,
    model: str = "gpt-4o-mini",
) -> str:
    """Use OpenAI to produce grammar and style suggestions."""
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional writing coach. Provide concise, "
                        "actionable feedback on grammar, style, clarity, and "
                        "structure. Use bullet points. Keep it under 400 words."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Please review this text and provide writing feedback:\n\n{text[:3000]}",
                },
            ],
            max_tokens=500,
            temperature=0.3,
        )
        return resp.choices[0].message.content or "No feedback generated."
    except Exception as exc:  # noqa: BLE001
        return f"⚠️ Could not generate feedback: {exc}"


def generate_fact_check(
    text: str,
    api_key: str,
    model: str = "gpt-4o-mini",
) -> str:
    """Attempt to fact-check major claims in the text via GPT."""
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a fact-checker. Identify the key factual claims "
                        "in the text and assess their likely accuracy. For each "
                        "claim: state the claim, give a verdict (Likely True / "
                        "Uncertain / Likely False), and briefly explain. "
                        "If there are no factual claims, say so."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Fact-check the following text:\n\n{text[:3000]}",
                },
            ],
            max_tokens=600,
            temperature=0.2,
        )
        return resp.choices[0].message.content or "No fact-check generated."
    except Exception as exc:  # noqa: BLE001
        return f"⚠️ Could not perform fact-check: {exc}"


# ══════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ══════════════════════════════════════════════════════════════════════════════
def _verdict(probability: float) -> str:
    if probability >= 70:
        return "Likely AI"
    if probability >= 30:
        return "Mixed / Uncertain"
    return "Likely Human"


def _build_explanation_prompt(text: str, results: Dict[str, Any]) -> str:
    breakdown = results.get("method_breakdown", {})
    method_lines = []
    for method, info in breakdown.items():
        method_lines.append(
            f"- {method}: score {info['score']}% ({info['verdict']})"
        )
    methods_str = "\n".join(method_lines) if method_lines else "No methods."

    return (
        f"The following text was analysed for AI-generation probability.\n\n"
        f"TEXT:\n\"{text[:2000]}\"\n\n"
        f"ANALYSIS RESULTS:\n"
        f"Overall AI Probability: {results['ai_probability']}%\n"
        f"Confidence: {results['confidence']}\n\n"
        f"Method Breakdown:\n{methods_str}\n\n"
        f"Please explain why this text was scored this way. "
        f"What specific patterns led to this conclusion? "
        f"Include both AI-like and human-like features you observe."
    )
