"""ASR interface. Swapping models means implementing this interface and registering it."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class TranscriptSegment:
    id: int
    start: float
    end: float
    text: str
    speaker: str | None = None
    speaker_confidence: float | None = None
    avg_logprob: float | None = None
    no_speech_prob: float | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ASRResult:
    segments: list[TranscriptSegment]
    language: str
    audio_duration: float
    processing_time: float
    backend: str
    model: str
    language_probability: float | None = None
    device: str | None = None
    compute_type: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments).strip()

    @property
    def real_time_factor(self) -> float | None:
        if not self.audio_duration:
            return None
        return self.processing_time / self.audio_duration

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "language_probability": self.language_probability,
            "backend": self.backend,
            "model": self.model,
            "device": self.device,
            "compute_type": self.compute_type,
            "text": self.text,
            "audio_duration": round(self.audio_duration, 3),
            "processing_time": round(self.processing_time, 3),
            "real_time_factor": round(self.real_time_factor, 3) if self.real_time_factor else None,
            "segments": [s.to_dict() for s in self.segments],
            "extra": self.extra,
        }


class ASRBackend(ABC):
    name: str = "base"

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int, *, language: str = "ar") -> ASRResult:
        ...

    @abstractmethod
    def describe(self) -> dict:
        """Model name, device, compute type, and whether the model is currently loaded."""

    def unload(self) -> None:  # optional
        return None
