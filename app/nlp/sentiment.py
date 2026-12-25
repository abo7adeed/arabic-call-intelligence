"""Lexicon sentiment baseline with negation and intensifier handling."""
from __future__ import annotations

from app.asr.base import TranscriptSegment
from app.nlp.base import ComponentResult, Evidence
from app.nlp.lexicons import NEGATIVE_TERMS, POSITIVE_TERMS
from app.nlp.text import INTENSIFIERS, word_variants
from app.nlp.text import normalize_arabic

METHOD = "lexicon-sentiment-v1"


def _score_text(text: str) -> tuple[float, list[str], int]:
    toks = normalize_arabic(text).split()
    score = 0.0
    matched: list[str] = []
    hits = 0
    for i, tok in enumerate(toks):
        weight = _lookup(tok)
        if weight is None:
            # tolerate one-letter ASR slips on longer words
            weight = _fuzzy_weight(tok)
            if weight is None:
                continue
        hits += 1
        matched.append(tok)
        # negation within two tokens flips polarity, softened
        window = toks[max(0, i - 2):i]
        negated = any(w in {"مش", "لا", "مب", "مو", "غير", "بدون", "مفيش", "ليس", "لم", "لن"} for w in window)
        if negated:
            weight = -weight * 0.8
        # intensifier right after the term
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if nxt in INTENSIFIERS:
            weight *= 1.5
        score += weight
    return score, matched, hits


def _lookup(token: str) -> float | None:
    for variant in word_variants(token):
        weight = POSITIVE_TERMS.get(variant) or NEGATIVE_TERMS.get(variant)
        if weight is not None:
            return weight
    return None


def _fuzzy_weight(token: str) -> float | None:
    if len(token) < 4:
        return None
    from difflib import SequenceMatcher

    best: float | None = None
    best_ratio = 0.0
    for term, weight in list(POSITIVE_TERMS.items()) + list(NEGATIVE_TERMS.items()):
        norm_term = normalize_arabic(term)
        if len(norm_term) < 4 or abs(len(norm_term) - len(token)) > 2:
            continue
        ratio = SequenceMatcher(None, token, norm_term).ratio()
        if ratio >= 0.87 and ratio > best_ratio:
            best_ratio, best = ratio, weight
    return best


def _label(score: float, hits: int) -> str:
    if hits == 0:
        return "neutral"
    normalized = score / max(1.0, hits)
    if normalized >= 0.6:
        return "positive"
    if normalized <= -0.6:
        return "negative"
    return "neutral"


def analyze_sentiment(segments: list[TranscriptSegment]) -> ComponentResult:
    per_segment = []
    total_score = 0.0
    total_hits = 0
    evidence = Evidence()

    for seg in segments:
        score, matched, hits = _score_text(seg.text)
        if hits == 0:
            continue
        label = _label(score, hits)
        per_segment.append({
            "segment_id": seg.id,
            "speaker": seg.speaker,
            "label": label,
            "score": round(score, 2),
            "terms": matched[:8],
        })
        total_score += score
        total_hits += hits
        evidence.segment_ids.append(seg.id)
        evidence.terms.extend(t for t in matched if t not in evidence.terms)
        if len(evidence.quotes) < 5:
            evidence.quotes.append({"segment_id": seg.id, "text": seg.text[:180]})

    call_label = _label(total_score, total_hits)
    avg = total_score / total_hits if total_hits else 0.0
    confidence = None
    if total_hits:
        confidence = round(min(1.0, 0.35 + 0.15 * total_hits), 2)

    return ComponentResult(
        value=call_label,
        method=METHOD,
        kind="interpreted",
        confidence=confidence,
        evidence=evidence,
        notes=None if total_hits else "no lexicon terms matched; sentiment defaults to neutral",
        details={
            "score": round(total_score, 2),
            "average_weight_per_hit": round(avg, 2),
            "term_hits": total_hits,
            "segments": per_segment,
            "label_thresholds": {"positive": "mean weight >= 0.6", "negative": "mean weight <= -0.6"},
        },
    )
