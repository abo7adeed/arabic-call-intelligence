"""Shared fixtures. Tests never download a model: the ASR backend is a test double."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.asr.base import ASRBackend, ASRResult, TranscriptSegment
from app.config import Settings
from app.diarization.base import DiarizationBackend, DiarizationResult, NullDiarizer, SpeakerTurn
from app.main import create_app

SAMPLE_RATE = 16000

FAKE_SEGMENTS = [
    (0.0, 3.0, "السلام عليكم، معاك خدمة العملاء، أهلا بيك"),
    (3.0, 9.0, "الفاتورة بتاعة الشهر ده غلط والمبلغ اتخصم مرتين، أنا مش راضي خالص"),
    (9.0, 14.0, "معلش يا فندم أنا آسف، هحلها وهبعتلك تصحيح الفاتورة خلال 48 ساعة"),
    (14.0, 18.0, "شكرا، أهو ده اللي كنت عايزاه، مع السلامة"),
]


class FakeASR(ASRBackend):
    name = "fake"

    def __init__(self, segments=FAKE_SEGMENTS):
        self.segments = segments
        self.calls = 0

    def transcribe(self, audio, sample_rate, *, language="ar"):
        self.calls += 1
        duration = len(audio) / sample_rate
        segs = [TranscriptSegment(id=i, start=s, end=e, text=t, avg_logprob=-0.2, no_speech_prob=0.01)
                for i, (s, e, t) in enumerate(self.segments)]
        return ASRResult(segments=segs, language=language, language_probability=0.98,
                         audio_duration=duration, processing_time=0.01, backend=self.name,
                         model="fake", device="cpu", compute_type="int8")

    def describe(self):
        return {"backend": self.name, "model": "fake", "loaded": True}


class FakeDiarizer(DiarizationBackend):
    name = "fake-diarizer"

    def __init__(self):
        self.turns = [
            SpeakerTurn(0.0, 3.0, "SPEAKER_00"),
            SpeakerTurn(3.0, 9.0, "SPEAKER_01"),
            SpeakerTurn(9.0, 14.0, "SPEAKER_00"),
            SpeakerTurn(14.0, 18.0, "SPEAKER_01"),
        ]

    def availability(self):
        return True, None

    def diarize(self, audio, sample_rate):
        return DiarizationResult(available=True, turns=list(self.turns), backend=self.name,
                                 speaker_count=2, processing_time=0.01)


@pytest.fixture
def speech_wav(tmp_path: Path) -> Path:
    """~18s of tone bursts separated by silence, long enough for the fake transcript."""
    total = 18 * SAMPLE_RATE
    audio = np.zeros(total, dtype=np.float32)
    for start, end in ((0.0, 3.0), (3.0, 9.0), (9.0, 14.0), (14.0, 18.0)):
        s, e = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
        t = np.arange(e - s) / SAMPLE_RATE
        audio[s:e] = 0.3 * np.sin(2 * np.pi * 180 * t)
    path = tmp_path / "call.wav"
    sf.write(str(path), audio, SAMPLE_RATE, subtype="PCM_16")
    return path


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", asr_model="fake", log_json=False,
                    max_upload_mb=5, diarization_enabled=False)


@pytest.fixture
def client(settings):
    app = create_app(settings, asr=FakeASR(), diarizer=NullDiarizer())
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def client_with_diarization(settings):
    app = create_app(settings, asr=FakeASR(), diarizer=FakeDiarizer())
    with TestClient(app) as test_client:
        yield test_client


def wait_for_call(client, call_id: str, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        record = client.get(f"/api/v1/calls/{call_id}").json()
        if record["status"] in ("completed", "failed"):
            return record
        time.sleep(0.05)
    raise AssertionError(f"call {call_id} did not finish in {timeout}s")
