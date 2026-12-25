"""Agent behaviour indicators and text-detectable compliance checks.

Only things visible in the transcript are checked. Interruption, tone of voice and
"was the customer told the truth" are not detectable from text and are not claimed.
"""
from __future__ import annotations

from app.asr.base import TranscriptSegment
from app.nlp.base import ComponentResult, Evidence
from app.nlp.lexicons import (
    ABSOLUTE_PROMISE_TERMS, APOLOGY_TERMS, CLOSING_TERMS, EMPATHY_TERMS, GREETING_TERMS,
    HOLD_TERMS, PROFANITY_TERMS, RESOLUTION_TERMS, TIMELINE_TERMS, VERIFICATION_TERMS,
)
from app.nlp.text import normalize_arabic

AGENT_METHOD = "rules-agent-indicators-v1"
COMPLIANCE_METHOD = "rules-compliance-v1"


def _find(segments: list[TranscriptSegment], terms: list[str]) -> list[dict]:
    found: list[dict] = []
    for seg in segments:
        text = f" {normalize_arabic(seg.text)} "
        matched = [t for t in terms if f" {normalize_arabic(t)} " in text]
        if matched:
            found.append({"segment_id": seg.id, "terms": matched[:5], "text": seg.text[:160]})
    return found


def agent_indicators(
    segments: list[TranscriptSegment],
    *,
    roles: dict[str, str] | None = None,
    silence_gaps: list[tuple[float, float]] | None = None,
) -> ComponentResult:
    """Descriptive indicators about how the call was handled."""
    roles = roles or {}
    agent_segments = [s for s in segments if roles.get(s.speaker or "") == "agent"]
    customer_segments = [s for s in segments if roles.get(s.speaker or "") == "customer"]
    scope = "agent_turns" if agent_segments else "all_turns"
    target = agent_segments or segments

    greetings = _find(target, GREETING_TERMS)
    apologies = _find(target, APOLOGY_TERMS)
    empathy = _find(target, EMPATHY_TERMS)
    holds = _find(target, HOLD_TERMS)
    resolutions = _find(target, RESOLUTION_TERMS)
    timelines = _find(target, TIMELINE_TERMS)
    closings = _find(target, CLOSING_TERMS)
    verification = _find(target, VERIFICATION_TERMS)

    first_seconds = target[0].start if target else 0.0
    greeting_in_opening = bool(greetings) and greetings[0]["segment_id"] == target[0].id
    if not greetings:
        greeting_in_opening = False

    agent_talk = sum(s.duration for s in agent_segments)
    customer_talk = sum(s.duration for s in customer_segments)
    total_talk = agent_talk + customer_talk

    evidence = Evidence(
        segment_ids=sorted({e["segment_id"] for e in (greetings + apologies + resolutions + verification)}),
        terms=[t for e in (apologies + resolutions + verification) for t in e["terms"]][:20],
        quotes=(resolutions[:2] + verification[:2])[:4],
    )

    details = {
        "scope": scope,
        "greeting": {"present": bool(greetings), "in_opening_segment": greeting_in_opening,
                     "opening_time_seconds": round(first_seconds, 2), "examples": greetings[:3]},
        "apology_count": len(apologies),
        "apology_examples": apologies[:3],
        "empathy_examples": empathy[:3],
        "hold_phrase_count": len(holds),
        "resolution_phrases": resolutions[:5],
        "timeline_phrases": timelines[:5],
        "closing_present": bool(closings),
        "verification_requested": bool(verification),
        "verification_examples": verification[:3],
        "agent_talk_seconds": round(agent_talk, 2),
        "customer_talk_seconds": round(customer_talk, 2),
        "agent_talk_ratio": round(agent_talk / total_talk, 3) if total_talk else None,
        "long_silences": [{"start": g[0], "end": g[1], "seconds": round(g[1] - g[0], 2)}
                          for g in (silence_gaps or [])[:5]],
    }
    return ComponentResult(
        value=details,
        method=AGENT_METHOD,
        kind="detected",
        confidence=None,
        evidence=evidence,
        notes=("speaker roles unknown; indicators computed over the whole transcript"
               if scope == "all_turns" else None),
        details=details,
    )


def compliance_checks(
    segments: list[TranscriptSegment],
    *,
    roles: dict[str, str] | None = None,
    agent_indicators_result: dict | None = None,
) -> ComponentResult:
    """Flag text-detectable policy risks. Each flag is a review prompt, not a verdict."""
    roles = roles or {}
    agent_segments = [s for s in segments if roles.get(s.speaker or "") == "agent"]
    target = agent_segments or segments
    indicators = agent_indicators_result or {}

    violations: list[dict] = []

    greeting = (indicators.get("greeting") or {})
    if indicators.get("scope") == "agent_turns" and not greeting.get("in_opening_segment"):
        violations.append({
            "code": "missing_greeting",
            "severity": "low",
            "evidence_segment_ids": [target[0].id] if target else [],
            "note": "no scripted greeting in the agent's opening turn",
            "detected": True,
        })

    verification = indicators.get("verification_requested")
    if verification is False:
        violations.append({
            "code": "no_identity_verification_language",
            "severity": "low",
            "evidence_segment_ids": [],
            "note": "no identity-verification phrasing found; some flows do not require it, so review against your own policy",
            "detected": True,
        })

    profanity = _find(target, PROFANITY_TERMS)
    if profanity:
        violations.append({
            "code": "agent_profanity",
            "severity": "high",
            "evidence_segment_ids": [p["segment_id"] for p in profanity],
            "note": "profane or insulting wording in an agent turn",
            "detected": True,
            "examples": profanity[:3],
        })

    promises = _find(target, ABSOLUTE_PROMISE_TERMS)
    if promises:
        violations.append({
            "code": "absolute_promise",
            "severity": "medium",
            "evidence_segment_ids": [p["segment_id"] for p in promises],
            "note": "unconditional commitment language; check it matches the offer",
            "detected": True,
            "examples": promises[:3],
        })

    resolutions = indicators.get("resolution_phrases") or []
    timelines = indicators.get("timeline_phrases") or []
    if resolutions and not timelines:
        violations.append({
            "code": "commitment_without_timeline",
            "severity": "medium",
            "evidence_segment_ids": [r["segment_id"] for r in resolutions],
            "note": "a commitment was made but no timeframe was stated",
            "detected": True,
        })

    return ComponentResult(
        value=violations,
        method=COMPLIANCE_METHOD,
        kind="interpreted",
        confidence=None,
        evidence=Evidence(segment_ids=sorted({i for v in violations for i in v["evidence_segment_ids"]})),
        notes="text-only checks; interruption, tone and disclosure rules are not evaluated",
        details={"checked": ["missing_greeting", "no_identity_verification_language", "agent_profanity",
                             "absolute_promise", "commitment_without_timeline"],
                 "violation_count": len(violations)},
    )
