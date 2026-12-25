"""ASR backend registry so a different model can be swapped in by name."""
from __future__ import annotations

import logging
from typing import Callable

from app.asr.base import ASRBackend
from app.config import Settings
from app.errors import ConfigurationError

logger = logging.getLogger(__name__)

_FACTORIES: dict[str, Callable[[Settings], ASRBackend]] = {}


def register_backend(name: str, factory: Callable[[Settings], ASRBackend]) -> None:
    _FACTORIES[name] = factory


def available_backends() -> list[str]:
    return sorted(_FACTORIES)


def _faster_whisper_factory(settings: Settings) -> ASRBackend:
    from app.asr.faster_whisper_asr import FasterWhisperASR

    return FasterWhisperASR(
        settings.asr_model,
        device=settings.asr_device,
        compute_type=settings.asr_compute_type,
        beam_size=settings.asr_beam_size,
        model_dir=settings.asr_model_dir,
        cpu_threads=settings.asr_cpu_threads,
    )


register_backend("faster-whisper", _faster_whisper_factory)


def build_asr(settings: Settings) -> ASRBackend:
    try:
        factory = _FACTORIES[settings.asr_backend]
    except KeyError as exc:
        raise ConfigurationError(
            f"Unknown ASR backend '{settings.asr_backend}'. Available: {', '.join(available_backends())}"
        ) from exc
    return factory(settings)
