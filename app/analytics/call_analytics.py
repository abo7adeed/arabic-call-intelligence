"""Turn the pipeline outputs into the structured call-quality report.

The report keeps two separate blocks on purpose:
  facts           - measured from audio or read off the transcript (counts, times, matched terms)
  interpretations - produced by rules or an LLM (labels, scores, summaries)
"""
from __future__ import annotations

from app.asr.base import ASRResult
from app.audio.vad import VADResult
from app.diarization.base import DiarizationResult


def _followups(nlp: dict, roles_known: bool) -> list[dict]:
    actions: list[dict] = []
    intent = (nlp.get("intent") or {}).get("value")
    complaint = (nlp.get("complaint") or {}).get("value")
    compliance = (nlp.get("compliance") or {}).get("value") or []
    sentiment_label = (nlp.get("sentiment") or {}).get("value")
    complaint_details = (nlp.get("complaint") or {}).get("details") or {}

    if complaint:
        actions.append({
            "action": "Open a complaint case and call the customer back",
            "reason": "complaint language detected in the transcript",
            "priority": "high" if complaint_details.get("escalation_detected") else "medium",
            "source": "rules",
        })
    if complaint_details.get("escalation_detected"):
        actions.append({
            "action": "Route to a supervisor before the customer escalates externally",
            "reason": "the customer mentioned a manager, a regulator or a formal complaint",
            "priority": "high",
            "source": "rules",
        })

    intent_actions = {
        "billing_invoice": "Re-check the invoice and any charges with the billing system",
        "payment_issue": "Verify the payment attempt and any duplicate charge with the payment provider",
        "technical_support": "Check the service or device status on the customer's line",
        "order_status": "Confirm the order or shipment status and give a delivery estimate",
        "cancellation": "Send the cancellation or retention follow-up the customer asked for",
        "account_access": "Reset access or verification for the customer's account",
        "product_inquiry": "Send the requested pricing or product details",
    }
    if intent in intent_actions:
        actions.append({"action": intent_actions[intent], "reason": f"main intent classified as {intent}",
                        "priority": "medium", "source": "rules"})

    for violation in compliance:
        if violation.get("severity") == "high":
            actions.append({"action": "QA review of the agent's handling", "reason": violation.get("code"),
                            "priority": "high", "source": "rules"})
        elif violation.get("code") == "commitment_without_timeline":
            actions.append({"action": "Confirm the promised action has a date attached",
                            "reason": "commitment made without a timeframe", "priority": "medium",
                            "source": "rules"})

    if sentiment_label == "negative" and not complaint:
        actions.append({"action": "Follow-up call to confirm the issue was solved",
                        "reason": "negative sentiment without an explicit complaint", "priority": "low",
                        "source": "rules"})
    if not roles_known:
        actions.append({"action": "Map speaker roles (agent/customer) and re-run for per-role metrics",
                        "reason": "diarization or role mapping unavailable", "priority": "low",
                        "source": "system"})
    return actions


def build_call_analytics(
    *,
    asr: ASRResult,
    vad: VADResult,
    diarization: DiarizationResult,
    nlp: dict,
    roles: dict[str, str] | None,
    silence_gaps: list[tuple[float, float]],
    timings: dict,
) -> dict:
    roles = roles or {}
    roles_known = bool(roles)

    facts = {
        "audio": {
            "duration_seconds": round(asr.audio_duration, 2),
            "speech_ratio": round(vad.speech_ratio, 3),
            "voiced_seconds": round(vad.voiced_seconds, 2),
            "longest_silences": [{"start": g[0], "end": g[1], "seconds": round(g[1] - g[0], 2)}
                                 for g in silence_gaps[:3]],
            "vad_method": vad.method,
        },
        "transcript": {
            "segment_count": len(asr.segments),
            "word_count": len(asr.text.split()),
            "language": asr.language,
            "language_probability": asr.language_probability,
            "asr_backend": asr.backend,
            "asr_model": asr.model,
            "device": asr.device,
            "compute_type": asr.compute_type,
        },
        "speakers": {
            "diarization_available": diarization.available,
            "diarization_reason": diarization.reason,
            "diarization_backend": diarization.backend,
            "speaker_count": diarization.speaker_count if diarization.available else None,
            "roles_known": roles_known,
            "roles": roles or None,
            "labelled_segments": sum(1 for s in asr.segments if s.speaker),
        },
        "timing": {k: round(v, 3) for k, v in timings.items()},
    }

    interpretations = {
        "overall_sentiment": nlp.get("sentiment"),
        "customer_sentiment": nlp.get("sentiment_customer"),
        "agent_sentiment": nlp.get("sentiment_agent"),
        "main_intent": nlp.get("intent"),
        "topics": nlp.get("topics"),
        "complaint": nlp.get("complaint"),
        "agent_response": nlp.get("agent_indicators"),
        "compliance": nlp.get("compliance"),
        "summary": nlp.get("summary"),
        "summary_llm": nlp.get("summary_llm"),
    }

    if not roles_known:
        interpretations["customer_sentiment"] = {
            "value": None,
            "method": "n/a",
            "kind": "interpreted",
            "confidence": None,
            "evidence": {"segment_ids": [], "terms": [], "quotes": []},
            "notes": "customer speaker is unknown because diarization or a manual role map was not "
                     "provided; overall_sentiment is reported instead",
            "details": {},
        }

    return {
        "facts": facts,
        "interpretations": interpretations,
        "follow_up_actions": _followups(nlp, roles_known),
        "disclaimer": (
            "Facts are measured from the audio or matched in the transcript. Interpretations come from "
            "rule-based baselines (or an LLM when explicitly enabled) and are not validated against "
            "labelled data. Treat them as triage signals, not decisions."
        ),
    }


def suggest_followups(nlp: dict, roles_known: bool = False) -> list[dict]:
    return _followups(nlp, roles_known)
