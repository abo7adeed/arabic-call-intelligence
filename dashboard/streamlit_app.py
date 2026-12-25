"""Streamlit dashboard for the Arabic Call Intelligence Platform.

    streamlit run dashboard/streamlit_app.py

It talks to the FastAPI service (default http://localhost:8000), so start the API
first. Everything shown here comes from the API response; nothing is computed twice.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("ACI_API_URL", "http://localhost:8000").rstrip("/")
POLL_SECONDS = 1.5
POLL_TIMEOUT = 900

st.set_page_config(page_title="Arabic Call Intelligence", page_icon="📞", layout="wide")


# --------------------------------------------------------------------------- API
def api_get(path: str) -> dict:
    with httpx.Client(timeout=30) as client:
        response = client.get(f"{API_URL}{path}")
    response.raise_for_status()
    return response.json()


def api_upload(file_bytes: bytes, filename: str, language: str, diarization: bool,
               speaker_roles: dict[str, str]) -> dict:
    files = {"file": (filename, file_bytes)}
    data: dict[str, Any] = {"language": language, "diarization": "true" if diarization else "false"}
    if speaker_roles:
        data["speaker_roles"] = json.dumps(speaker_roles)
    with httpx.Client(timeout=120) as client:
        response = client.post(f"{API_URL}/api/v1/calls", files=files, data=data)
    if response.status_code >= 400:
        raise RuntimeError(response.json().get("error", {}).get("message", response.text))
    return response.json()


def poll_job(job_id: str) -> dict:
    deadline = time.time() + POLL_TIMEOUT
    while time.time() < deadline:
        job = api_get(f"/api/v1/jobs/{job_id}")
        if job["status"] in ("succeeded", "failed"):
            return job
        time.sleep(POLL_SECONDS)
    raise TimeoutError("Analysis did not finish in time; check the API logs")


# ------------------------------------------------------------------------ layout
st.title("Arabic Call Intelligence")
st.caption("Arabic customer-service call analytics: transcript with timestamps, optional speaker "
           "labels, rule-based Arabic NLP, and a facts/interpretations split.")

with st.sidebar:
    st.header("Service")
    st.code(API_URL, language=None)
    try:
        health = api_get("/health")
        st.success(f"API {health['version']} - {health['status']}")
        st.json(health["components"], expanded=False)
    except Exception as exc:  # noqa: BLE001 - surface any connection problem
        st.error(f"Cannot reach the API: {exc}")
        st.stop()

    st.header("Run settings")
    language = st.selectbox("Audio language", ["ar", "en"], index=0)
    diarization = st.toggle("Speaker diarization", value=False,
                            help="Needs pyannote.audio and ACI_HF_TOKEN on the server")
    roles_text = st.text_area("Speaker roles (optional JSON)", value="",
                              placeholder='{"SPEAKER_00": "agent", "SPEAKER_01": "customer"}',
                              help="Only needed when diarization is available and you know who is who")

uploaded = st.file_uploader("Upload a call recording", type=["wav", "mp3", "m4a", "flac"])

if uploaded:
    st.audio(uploaded.read())
    uploaded.seek(0)
    if st.button("Analyse call", type="primary"):
        roles: dict[str, str] = {}
        if roles_text.strip():
            try:
                roles = json.loads(roles_text)
            except json.JSONDecodeError:
                st.error("Speaker roles must be valid JSON")
                st.stop()
        with st.spinner("Uploading and analysing..."):
            try:
                created = api_upload(uploaded.read(), uploaded.name, language, diarization, roles)
                job = poll_job(created["job_id"])
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
                st.stop()
        if job["status"] == "failed":
            st.error(f"Analysis failed: {job.get('error')}")
            st.stop()
        st.session_state["call_id"] = created["call_id"]
        st.rerun()

call_id = st.session_state.get("call_id")
if not call_id:
    st.info("Upload a recording to see the analysis. Sample audio is in the project's samples/ folder.")
    st.stop()

try:
    record = api_get(f"/api/v1/calls/{call_id}")
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the call: {exc}")
    st.stop()

result = record.get("result") or {}
analytics = result.get("analytics", {})
facts = analytics.get("facts", {})
interp = analytics.get("interpretations", {})
audio_facts = facts.get("audio", {})
transcript_facts = facts.get("transcript", {})
speaker_facts = facts.get("speakers", {})

st.subheader(record["filename"])
cols = st.columns(5)
cols[0].metric("Duration", f"{audio_facts.get('duration_seconds', 0):.1f}s")
cols[1].metric("Speech", f"{audio_facts.get('speech_ratio', 0) * 100:.0f}%")
cols[2].metric("Segments", transcript_facts.get("segment_count", 0))
cols[3].metric("ASR model", transcript_facts.get("asr_model", "-"))
cols[4].metric("RTF", facts.get("timing", {}).get("real_time_factor", "-"))

tabs = st.tabs(["Overview", "Transcript", "Analytics", "Facts vs interpretations", "Raw JSON"])

with tabs[0]:
    left, right = st.columns(2)
    with left:
        sentiment = interp.get("overall_sentiment") or {}
        st.markdown("**Overall sentiment**")
        st.metric("Label", sentiment.get("value", "-"), help="Lexicon baseline, not a trained model")
        if sentiment.get("notes"):
            st.caption(sentiment["notes"])
        intent = interp.get("main_intent") or {}
        st.markdown("**Main intent**")
        st.write(f"{intent.get('value', '-')}  (confidence {intent.get('confidence')})")
        complaint = interp.get("complaint") or {}
        st.markdown("**Complaint**")
        st.write("detected" if complaint.get("value") else "not detected")
    with right:
        st.markdown("**Summary (extractive)**")
        st.write((interp.get("summary") or {}).get("value", "-"))
        st.markdown("**Suggested follow-ups**")
        for action in analytics.get("follow_up_actions", []):
            st.write(f"- [{action['priority']}] {action['action']}")

with tabs[1]:
    segments = (result.get("transcript") or {}).get("segments", [])
    if not segments:
        st.warning("No transcript segments were produced.")
    else:
        st.dataframe(
            [{"start": s["start"], "end": s["end"], "speaker": s.get("speaker") or "", "text": s["text"]}
             for s in segments],
            use_container_width=True, hide_index=True,
        )
        if not speaker_facts.get("diarization_available"):
            st.info("Diarization is unavailable on this server, so speaker labels are empty. "
                    "The platform does not guess them.")

with tabs[2]:
    sentiment_details = (interp.get("overall_sentiment") or {}).get("details", {})
    per_segment = sentiment_details.get("segments", [])
    if per_segment:
        st.markdown("**Sentiment score by segment**")
        st.bar_chart({str(row["segment_id"]): row["score"] for row in per_segment})
    talk = (result.get("diarization") or {}).get("talk_time_seconds") or {}
    if talk:
        st.markdown("**Talk time by speaker (seconds)**")
        st.bar_chart(talk)
    topics = (interp.get("topics") or {}).get("details", {}).get("buckets", [])
    if topics:
        st.markdown("**Topic mentions**")
        st.bar_chart({t["topic"]: t["mentions"] for t in topics})
    compliance = (interp.get("compliance") or {}).get("value", [])
    st.markdown("**Compliance flags**")
    if compliance:
        st.dataframe([{"code": v["code"], "severity": v["severity"], "note": v["note"]} for v in compliance],
                     use_container_width=True, hide_index=True)
    else:
        st.write("none")

with tabs[3]:
    st.markdown("**Measured facts**")
    st.json(facts)
    st.markdown("**Interpretations (rules, not validated against labels)**")
    st.json({k: {"value": (v or {}).get("value"), "method": (v or {}).get("method"),
                 "confidence": (v or {}).get("confidence")}
             for k, v in interp.items() if isinstance(v, dict)})
    st.caption(analytics.get("disclaimer", ""))

with tabs[4]:
    st.json(result)
    st.download_button("Download JSON", json.dumps(result, ensure_ascii=False, indent=2),
                       file_name=f"{record['id']}.json", mime="application/json")
