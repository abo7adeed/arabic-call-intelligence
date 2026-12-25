from pathlib import Path

from app.analytics.call_analytics import build_call_analytics
from app.asr.base import ASRResult, TranscriptSegment
from app.audio.vad import detect_speech
from app.config import Settings
from app.diarization.base import DiarizationResult, NullDiarizer
from app.services.pipeline import CallAnalysisPipeline
from tests.conftest import FakeASR, FakeDiarizer


def _pipeline(settings, diarizer=None, *, diarization_enabled=None):
    if diarization_enabled is not None:
        settings = settings.model_copy(update={"diarization_enabled": diarization_enabled})
    return CallAnalysisPipeline(settings, FakeASR(), diarizer or NullDiarizer())


def test_pipeline_end_to_end_without_diarization(settings, speech_wav):
    result = _pipeline(settings).analyze(speech_wav, filename="call.wav")
    assert result["status"] == "completed"
    assert result["transcript"]["segments"]
    assert all(s["speaker"] is None for s in result["transcript"]["segments"])
    assert result["analytics"]["facts"]["speakers"]["diarization_available"] is False
    assert result["analytics"]["interpretations"]["customer_sentiment"]["value"] is None
    assert result["analytics"]["facts"]["audio"]["duration_seconds"] > 15
    assert result["analytics"]["facts"]["timing"]["real_time_factor"] > 0


def test_pipeline_with_diarization_and_roles(settings, speech_wav):
    pipeline = _pipeline(settings, FakeDiarizer(), diarization_enabled=True)
    result = pipeline.analyze(speech_wav, filename="call.wav",
                              speaker_roles={"SPEAKER_00": "agent", "SPEAKER_01": "customer"})
    speakers = {s["speaker"] for s in result["transcript"]["segments"]}
    assert speakers == {"SPEAKER_00", "SPEAKER_01"}
    assert result["analytics"]["interpretations"]["customer_sentiment"]["value"] in ("negative", "neutral")
    assert result["diarization"]["alignment"]["assigned"] == 4
    assert result["diarization"]["talk_time_seconds"]


def test_pipeline_with_diarization_but_no_roles_keeps_speakers_unknown_roles(settings, speech_wav):
    pipeline = _pipeline(settings, FakeDiarizer(), diarization_enabled=True)
    result = pipeline.analyze(speech_wav, filename="call.wav")
    assert {s["speaker"] for s in result["transcript"]["segments"]} == {"SPEAKER_00", "SPEAKER_01"}
    assert result["analytics"]["interpretations"]["customer_sentiment"]["value"] is None
    assert result["analytics"]["facts"]["speakers"]["roles_known"] is False


def test_pipeline_warns_when_diarization_requested_but_unavailable(settings, speech_wav):
    result = _pipeline(settings).analyze(speech_wav, enable_diarization=True)
    assert any("diarization" in w for w in result["warnings"])


def test_analytics_separates_facts_and_interpretations(settings, speech_wav):
    result = _pipeline(settings).analyze(speech_wav)
    analytics = result["analytics"]
    assert "facts" in analytics and "interpretations" in analytics
    assert analytics["follow_up_actions"]
    assert analytics["disclaimer"]
    assert analytics["interpretations"]["main_intent"]["method"].startswith("keyword")


def test_empty_transcript_is_reported_not_invented(settings, speech_wav):
    pipeline = CallAnalysisPipeline(settings, FakeASR(segments=[]), NullDiarizer())
    result = pipeline.analyze(speech_wav)
    assert result["transcript"]["segments"] == []
    assert any("no segments" in w for w in result["warnings"])
    assert result["analytics"]["interpretations"]["overall_sentiment"]["value"] == "neutral"
