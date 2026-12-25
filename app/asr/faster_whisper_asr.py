"""faster-whisper backend (CTranslate2). CPU int8 by default."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np

from app.asr.base import ASRBackend, ASRResult, TranscriptSegment
from app.errors import ConfigurationError

logger = logging.getLogger(__name__)


class FasterWhisperASR(ASRBackend):
    name = "faster-whisper"

    def __init__(
        self,
        model_name: str = "small",
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 5,
        model_dir: Path | None = None,
        cpu_threads: int = 0,
    ):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.model_dir = str(model_dir) if model_dir else None
        self.cpu_threads = cpu_threads
        self._model = None
        self._lock = threading.Lock()

    # -- model lifecycle ---------------------------------------------------
    def _ensure_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise ConfigurationError(
                    "faster-whisper is not installed. Run: pip install faster-whisper"
                ) from exc
            logger.info("loading_asr_model", extra={"model": self.model_name, "device": self.device,
                                                    "compute_type": self.compute_type})
            started = time.perf_counter()
            kwargs = dict(device=self.device, compute_type=self.compute_type)
            if self.model_dir:
                kwargs["download_root"] = self.model_dir
            if self.cpu_threads:
                kwargs["cpu_threads"] = self.cpu_threads
            self._model = WhisperModel(self.model_name, **kwargs)
            logger.info("asr_model_loaded", extra={"model": self.model_name,
                                                   "seconds": round(time.perf_counter() - started, 2)})
            return self._model

    def unload(self) -> None:
        with self._lock:
            self._model = None
            logger.info("asr_model_unloaded", extra={"model": self.model_name})

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "model": self.model_name,
            "device": self.device,
            "compute_type": self.compute_type,
            "beam_size": self.beam_size,
            "loaded": self._model is not None,
        }

    # -- inference ---------------------------------------------------------
    def transcribe(self, audio: np.ndarray, sample_rate: int, *, language: str = "ar") -> ASRResult:
        if sample_rate != 16000:
            raise ValueError(f"faster-whisper expects 16 kHz audio, got {sample_rate}")
        model = self._ensure_model()
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        duration = audio.size / sample_rate

        started = time.perf_counter()
        segments_iter, info = model.transcribe(
            audio,
            language=language or None,
            beam_size=self.beam_size,
            vad_filter=False,              # our own VAD runs upstream
            condition_on_previous_text=False,
            word_timestamps=False,
            temperature=0.0,
        )
        segments: list[TranscriptSegment] = []
        for i, seg in enumerate(segments_iter):
            text = (seg.text or "").strip()
            if not text:
                continue
            segments.append(
                TranscriptSegment(
                    id=len(segments),
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=text,
                    avg_logprob=round(float(seg.avg_logprob), 4) if seg.avg_logprob is not None else None,
                    no_speech_prob=round(float(seg.no_speech_prob), 4) if seg.no_speech_prob is not None else None,
                )
            )
        elapsed = time.perf_counter() - started
        return ASRResult(
            segments=segments,
            language=getattr(info, "language", language) or language,
            language_probability=round(float(getattr(info, "language_probability", 0.0) or 0.0), 4),
            audio_duration=duration,
            processing_time=elapsed,
            backend=self.name,
            model=self.model_name,
            device=self.device,
            compute_type=self.compute_type,
            extra={"duration_after_vad": round(float(getattr(info, "duration", duration)), 3),
                   "duration": round(float(getattr(info, "duration", duration)), 3)},
        )
