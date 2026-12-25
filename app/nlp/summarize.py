"""Call summarisation.

Default is extractive: the summary is built from the customer's own sentences, so
nothing is invented. An optional LLM path exists behind a provider interface and is
off by default; when it runs, its output is labelled `llm` and kept separate from the
extractive facts.
"""
from __future__ import annotations

import json
import logging

import httpx

from app.asr.base import TranscriptSegment
from app.config import Settings
from app.nlp.base import ComponentResult, Evidence
from app.nlp.text import normalize_arabic

logger = logging.getLogger(__name__)

METHOD_EXTRACTIVE = "extractive-summary-v1"


def _segment_score(segment: TranscriptSegment) -> float:
    """Prefer informative sentences: real words, domain keywords, moderate length."""
    from app.nlp.lexicons import COMPLAINT_TERMS, INTENT_PATTERNS

    words = segment.text.split()
    if not words:
        return -1.0
    digits = sum(1 for w in words if w.isdigit() or any(ch.isdigit() for ch in w))
    if digits > len(words) * 0.4:
        return -1.0
    norm = normalize_arabic(segment.text)
    keyword_hits = 0
    for terms in INTENT_PATTERNS.values():
        keyword_hits += sum(1 for term, _ in terms if normalize_arabic(term) in norm)
    keyword_hits += sum(1 for term in COMPLAINT_TERMS if normalize_arabic(term) in norm)
    length_bonus = min(len(words), 25) / 25.0
    return keyword_hits * 1.5 + length_bonus


def _pick_key_segments(segments: list[TranscriptSegment], roles: dict[str, str] | None) -> list[TranscriptSegment]:
    roles = roles or {}
    if not segments:
        return []
    customer = [s for s in segments if roles.get(s.speaker or "") == "customer"]
    agent = [s for s in segments if roles.get(s.speaker or "") == "agent"]
    customer_pool = customer or segments[: max(1, len(segments) // 2)]
    agent_pool = agent or segments[len(segments) // 2:]

    picked: list[TranscriptSegment] = []
    if customer_pool:
        picked.append(max(customer_pool, key=_segment_score))
    if agent_pool:
        picked.append(max(agent_pool, key=_segment_score))
    return [p for p in picked if _segment_score(p) >= 0]


def extractive_summary(segments: list[TranscriptSegment], *, roles: dict[str, str] | None = None,
                       intent: str | None = None, complaint: bool | None = None) -> ComponentResult:
    picked = _pick_key_segments(segments, roles)
    parts = []
    for seg in picked:
        speaker = seg.speaker or "speaker"
        parts.append(f"[{seg.start:.1f}s {speaker}] {seg.text.strip()}")
    summary_text = " ".join(parts).strip()
    if not summary_text:
        summary_text = "No speech was transcribed, so there is nothing to summarise."

    structured = {
        "issue": picked[0].text.strip()[:400] if picked else None,
        "handling": picked[1].text.strip()[:400] if len(picked) > 1 else None,
        "detected_intent": intent,
        "complaint_flagged": complaint,
    }
    return ComponentResult(
        value=summary_text,
        method=METHOD_EXTRACTIVE,
        kind="detected",
        confidence=None,
        evidence=Evidence(segment_ids=[s.id for s in picked],
                          quotes=[{"segment_id": s.id, "text": s.text[:180]} for s in picked]),
        notes="extractive: built from the transcript's own sentences, no generation",
        details={"structured": structured},
    )


LLM_PROMPT = """You are analysing a customer service call transcript in Arabic (Egyptian dialect or MSA).
Return strict JSON with keys:
  "summary": one or two sentences in Arabic summarising the call,
  "issue": the customer's problem in Arabic,
  "agent_action": what the agent did or promised, in Arabic,
  "resolution_status": one of "resolved", "promised", "unresolved", "unclear".
Only use information present in the transcript. If something is not stated, use null.

TRANSCRIPT:
"""


def llm_summary(segments: list[TranscriptSegment], settings: Settings) -> ComponentResult | None:
    """Optional. Returns None when the LLM layer is not configured or the call fails."""
    if not settings.llm_enabled:
        return None
    transcript = "\n".join(f"[{s.start:.1f}-{s.end:.1f}] {s.speaker or 'speaker'}: {s.text}" for s in segments)
    if len(transcript) > 24000:
        transcript = transcript[:24000]
    try:
        response = httpx.post(
            f"{settings.llm_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            json={
                "model": settings.llm_model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": LLM_PROMPT + transcript},
                ],
            },
            timeout=settings.llm_timeout_seconds,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)
    except (httpx.HTTPError, KeyError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("llm_summary_failed", extra={"error": str(exc)})
        return None

    return ComponentResult(
        value=parsed.get("summary"),
        method=f"llm:{settings.llm_model}",
        kind="interpreted",
        confidence=None,
        notes="generated by an LLM; treat as interpretation, not as transcript fact",
        details={"raw": parsed},
    )
