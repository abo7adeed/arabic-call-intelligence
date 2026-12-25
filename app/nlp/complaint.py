"""Complaint detection from explicit complaint language, escalation and repetition."""
from __future__ import annotations

from app.asr.base import TranscriptSegment
from app.nlp.base import ComponentResult, Evidence
from app.nlp.lexicons import COMPLAINT_TERMS, ESCALATION_TERMS, REPETITION_TERMS
from app.nlp.text import fuzzy_term_hits, normalize_arabic

METHOD = "rules-complaint-v1"
DETECTION_THRESHOLD = 2.0


def detect_complaint(segments: list[TranscriptSegment], sentiment_score: float | None = None) -> ComponentResult:
    score = 0.0
    signals: list[dict] = []
    evidence = Evidence()

    def _scan(terms: list[str], weight: float, signal: str) -> None:
        nonlocal score
        for seg in segments:
            text = normalize_arabic(seg.text)
            found = fuzzy_term_hits(text, terms)
            if not found:
                continue
            score += weight * len(found)
            signals.append({"signal": signal, "segment_id": seg.id, "terms": found[:5]})
            if seg.id not in evidence.segment_ids:
                evidence.segment_ids.append(seg.id)
            for t in found[:5]:
                if t not in evidence.terms:
                    evidence.terms.append(t)

    _scan(COMPLAINT_TERMS, 1.0, "complaint_language")
    _scan(ESCALATION_TERMS, 1.5, "escalation")
    _scan(REPETITION_TERMS, 0.7, "repetition")

    if sentiment_score is not None and sentiment_score < -3:
        score += 1.0
        signals.append({"signal": "negative_sentiment", "value": round(sentiment_score, 2)})

    detected = score >= DETECTION_THRESHOLD
    if len(evidence.quotes) < 4:
        for seg_id in evidence.segment_ids[:4]:
            seg = next((s for s in segments if s.id == seg_id), None)
            if seg:
                evidence.quotes.append({"segment_id": seg.id, "text": seg.text[:180]})

    return ComponentResult(
        value=detected,
        method=METHOD,
        kind="interpreted",
        confidence=round(min(0.95, 0.3 + 0.08 * score), 2) if score else 0.1,
        evidence=evidence,
        notes=None if detected else "no complaint signals above threshold",
        details={
            "score": round(score, 2),
            "threshold": DETECTION_THRESHOLD,
            "signals": signals[:12],
            "escalation_detected": any(s["signal"] == "escalation" for s in signals),
        },
    )
