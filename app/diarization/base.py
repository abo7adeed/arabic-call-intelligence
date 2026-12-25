"""Diarization interface.

Two rules the implementation enforces:
  * when pyannote is not installed, or no HF token is configured, the platform
    reports diarization as unavailable and leaves speaker fields empty;
  * nothing here ever invents a speaker label, a name, or a role.
"""
from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from app.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class SpeakerTurn:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class DiarizationResult:
    available: bool
    turns: list[SpeakerTurn] = field(default_factory=list)
    backend: str = "none"
    reason: str | None = None
    processing_time: float | None = None
    speaker_count: int = 0

    def to_dict(self) -> dict:
        return {
            "available": self.available,
            "backend": self.backend,
            "reason": self.reason,
            "speaker_count": self.speaker_count,
            "processing_time": round(self.processing_time, 3) if self.processing_time else None,
            "turns": [
                {"start": round(t.start, 3), "end": round(t.end, 3), "speaker": t.speaker}
                for t in self.turns
            ],
        }


class DiarizationBackend(ABC):
    name = "base"

    @abstractmethod
    def availability(self) -> tuple[bool, str | None]:
        """(available, reason_when_unavailable)"""

    @abstractmethod
    def diarize(self, audio: np.ndarray, sample_rate: int) -> DiarizationResult:
        ...

    def describe(self) -> dict:
        available, reason = self.availability()
        return {"backend": self.name, "available": available, "reason": reason}


class NullDiarizer(DiarizationBackend):
    """Used when diarization is disabled or its dependencies are missing."""

    name = "none"

    def __init__(self, reason: str = "Diarization is disabled (set ACI_DIARIZATION_ENABLED=true and ACI_HF_TOKEN)") -> None:
        self.reason = reason

    def availability(self) -> tuple[bool, str | None]:
        return False, self.reason

    def diarize(self, audio: np.ndarray, sample_rate: int) -> DiarizationResult:
        return DiarizationResult(available=False, turns=[], backend=self.name, reason=self.reason)


class PyannoteDiarizer(DiarizationBackend):
    name = "pyannote"

    def __init__(self, model_id: str, hf_token: str | None):
        self.model_id = model_id
        self.hf_token = hf_token
        self._pipeline = None
        self._lock = threading.Lock()

    def availability(self) -> tuple[bool, str | None]:
        if not self.hf_token:
            return False, "ACI_HF_TOKEN is not set; pyannote models are gated on Hugging Face"
        try:
            import pyannote.audio  # noqa: F401
        except ImportError:
            return False, "pyannote.audio is not installed (pip install 'pyannote.audio>=3.1')"
        return True, None

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        with self._lock:
            if self._pipeline is not None:
                return self._pipeline
            try:
                from pyannote.audio import Pipeline
            except ImportError as exc:
                raise RuntimeError("pyannote.audio is not installed") from exc
            logger.info("loading_diarization_model", extra={"model": self.model_id})
            pipeline = Pipeline.from_pretrained(self.model_id, use_auth_token=self.hf_token)
            self._pipeline = pipeline
            return pipeline

    def diarize(self, audio: np.ndarray, sample_rate: int) -> DiarizationResult:
        import time

        available, reason = self.availability()
        if not available:
            return DiarizationResult(available=False, backend=self.name, reason=reason)

        pipeline = self._ensure_pipeline()
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("torch is required for pyannote diarization") from exc

        started = time.perf_counter()
        waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
        annotation = pipeline({"waveform": waveform, "sample_rate": sample_rate})
        turns = [
            SpeakerTurn(start=round(float(segment.start), 3), end=round(float(segment.end), 3),
                        speaker=str(label))
            for segment, _, label in annotation.itertracks(yield_label=True)
        ]
        turns.sort(key=lambda t: t.start)
        return DiarizationResult(
            available=True,
            turns=turns,
            backend=self.name,
            processing_time=time.perf_counter() - started,
            speaker_count=len({t.speaker for t in turns}),
        )


def build_diarizer(settings: Settings) -> DiarizationBackend:
    if not settings.diarization_enabled:
        return NullDiarizer("Diarization is disabled (set ACI_DIARIZATION_ENABLED=true to enable it)")
    backend = PyannoteDiarizer(settings.diarization_model, settings.hf_token)
    available, reason = backend.availability()
    if not available:
        logger.warning("diarization_unavailable", extra={"reason": reason})
        return NullDiarizer(reason or "diarization unavailable")
    return backend
