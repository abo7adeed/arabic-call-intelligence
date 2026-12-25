"""Rule-based intent classifier over weighted keyword patterns."""
from __future__ import annotations

from app.asr.base import TranscriptSegment
from app.nlp.base import ComponentResult, Evidence
from app.nlp.lexicons import INTENT_PATTERNS
from app.nlp.text import fuzzy_term_hits, normalize_arabic

METHOD = "keyword-intent-v1"
MIN_SCORE = 2.0


def classify_intent(segments: list[TranscriptSegment]) -> ComponentResult:
    scores: dict[str, float] = {intent: 0.0 for intent in INTENT_PATTERNS}
    hits: dict[str, list[str]] = {intent: [] for intent in INTENT_PATTERNS}
    evidence = Evidence()

    for seg in segments:
        text = normalize_arabic(seg.text)
        for intent, patterns in INTENT_PATTERNS.items():
            matched = fuzzy_term_hits(text, [term for term, _ in patterns])
            for term in matched:
                weight = dict(patterns)[term]
                scores[intent] += weight
                if term not in hits[intent]:
                    hits[intent].append(term)
                    evidence.segment_ids.append(seg.id)
                    evidence.terms.append(term)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_intent, top_score = ranked[0]
    second_intent, second_score = ranked[1] if len(ranked) > 1 else ("other", 0.0)

    if top_score < MIN_SCORE:
        label = "other"
        confidence = 0.2
    else:
        label = top_intent
        margin = top_score - second_score
        confidence = round(min(0.95, 0.4 + 0.1 * top_score + 0.05 * margin), 2)

    top_k = [
        {"intent": intent, "score": round(score, 2), "terms": hits[intent][:6]}
        for intent, score in ranked[:4] if score > 0
    ]
    evidence.segment_ids = sorted(set(evidence.segment_ids))

    return ComponentResult(
        value=label,
        method=METHOD,
        kind="interpreted",
        confidence=confidence,
        evidence=evidence,
        notes="keyword rules only; no trained classifier is applied",
        details={
            "scores": {k: round(v, 2) for k, v in scores.items() if v},
            "top_k": top_k,
            "runner_up": second_intent if second_score >= MIN_SCORE else None,
            "min_score": MIN_SCORE,
        },
    )
