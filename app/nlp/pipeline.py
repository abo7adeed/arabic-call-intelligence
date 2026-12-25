"""Runs the Arabic NLP components over a transcript."""
from __future__ import annotations

import logging

from app.asr.base import TranscriptSegment
from app.config import Settings
from app.nlp.complaint import detect_complaint
from app.nlp.intent import classify_intent
from app.nlp.quality import agent_indicators, compliance_checks
from app.nlp.sentiment import analyze_sentiment
from app.nlp.summarize import extractive_summary, llm_summary
from app.nlp.topics import extract_topics

logger = logging.getLogger(__name__)


class NLPAnalyzer:
    """Transparent rule-based Arabic NLP with swap-friendly component boundaries."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings

    def analyze(
        self,
        segments: list[TranscriptSegment],
        *,
        roles: dict[str, str] | None = None,
        silence_gaps: list[tuple[float, float]] | None = None,
    ) -> dict:
        roles = roles or {}
        sentiment = analyze_sentiment(segments)
        intent = classify_intent(segments)
        topics = extract_topics(segments)
        complaint = detect_complaint(segments, sentiment_score=sentiment.details.get("score"))
        indicators = agent_indicators(segments, roles=roles, silence_gaps=silence_gaps)
        compliance = compliance_checks(segments, roles=roles, agent_indicators_result=indicators.details)
        summary = extractive_summary(segments, roles=roles, intent=intent.value, complaint=complaint.value)

        result = {
            "sentiment": sentiment.to_dict(),
            "intent": intent.to_dict(),
            "topics": topics.to_dict(),
            "complaint": complaint.to_dict(),
            "agent_indicators": indicators.to_dict(),
            "compliance": compliance.to_dict(),
            "summary": summary.to_dict(),
            "summary_llm": None,
        }

        if roles:
            for role in ("customer", "agent"):
                subset = [s for s in segments if roles.get(s.speaker or "") == role]
                if subset:
                    result[f"sentiment_{role}"] = analyze_sentiment(subset).to_dict()

        if self.settings is not None and self.settings.llm_enabled:
            llm_result = llm_summary(segments, self.settings)
            if llm_result is not None:
                result["summary_llm"] = llm_result.to_dict()

        return result
