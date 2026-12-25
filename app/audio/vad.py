"""Energy-based Voice Activity Detection.

Deliberately dependency-free (numpy only) so it runs identically on Windows, Linux
and in Docker. It is a classic short-time energy detector with an adaptive noise
floor and hysteresis, not a neural VAD: on very noisy telephony audio it will
over-trigger, and the README says so.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SpeechRegion:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class VADResult:
    regions: list[SpeechRegion]
    speech_ratio: float
    voiced_seconds: float
    frame_ms: int
    method: str = "energy-vad-v1"
    parameters: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "frame_ms": self.frame_ms,
            "speech_ratio": round(self.speech_ratio, 4),
            "voiced_seconds": round(self.voiced_seconds, 3),
            "region_count": len(self.regions),
            "parameters": self.parameters,
        }


def _frame_energy_db(samples: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    if samples.size < frame_len:
        pad = frame_len - samples.size
        samples = np.pad(samples, (0, pad))
    n_frames = 1 + (samples.size - frame_len) // hop
    if n_frames <= 0:
        return np.zeros(1, dtype=np.float32)
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = samples[idx]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return (20.0 * np.log10(rms)).astype(np.float32)


def detect_speech(
    samples: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: int = 30,
    hop_ms: int = 10,
    margin_db: float = 8.0,
    absolute_floor_db: float = -48.0,
    min_speech_ms: int = 180,
    min_silence_ms: int = 300,
    pad_ms: int = 100,
) -> VADResult:
    """Return speech regions in seconds."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size == 0:
        return VADResult([], 0.0, 0.0, frame_ms, parameters={"reason": "empty audio"})

    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    hop = max(1, int(sample_rate * hop_ms / 1000))
    energy = _frame_energy_db(samples, frame_len, hop)

    noise_floor = float(np.percentile(energy, 10))
    threshold = max(noise_floor + margin_db, absolute_floor_db)
    # A second, stricter gate stops quiet-but-steady background noise.
    threshold = max(threshold, float(np.percentile(energy, 30)) - 6.0)

    active = energy > threshold
    min_speech_frames = max(1, int(min_speech_ms / hop_ms))
    min_silence_frames = max(1, int(min_silence_ms / hop_ms))

    regions: list[SpeechRegion] = []
    start_frame: int | None = None
    silence_run = 0
    for i, is_active in enumerate(active):
        if is_active:
            if start_frame is None:
                start_frame = i
            silence_run = 0
        elif start_frame is not None:
            silence_run += 1
            if silence_run >= min_silence_frames:
                end_frame = i - silence_run + 1
                if end_frame - start_frame >= min_speech_frames:
                    regions.append(SpeechRegion(start_frame * hop / sample_rate,
                                                end_frame * hop / sample_rate))
                start_frame = None
                silence_run = 0
    if start_frame is not None:
        end_frame = len(active)
        if end_frame - start_frame >= min_speech_frames:
            regions.append(SpeechRegion(start_frame * hop / sample_rate, end_frame * hop / sample_rate))

    # Merge regions separated by a short gap, then pad.
    merged: list[SpeechRegion] = []
    gap = 0.25
    for region in regions:
        if merged and region.start - merged[-1].end < gap:
            merged[-1].end = region.end
        else:
            merged.append(SpeechRegion(region.start, region.end))

    duration = samples.size / sample_rate
    pad = pad_ms / 1000.0
    padded = [SpeechRegion(max(0.0, r.start - pad), min(duration, r.end + pad)) for r in merged]

    voiced = sum(r.duration for r in padded)
    return VADResult(
        regions=padded,
        speech_ratio=min(1.0, voiced / duration) if duration else 0.0,
        voiced_seconds=voiced,
        frame_ms=frame_ms,
        parameters={
            "hop_ms": hop_ms,
            "noise_floor_db": round(noise_floor, 2),
            "threshold_db": round(threshold, 2),
            "min_speech_ms": min_speech_ms,
            "min_silence_ms": min_silence_ms,
            "margin_db": margin_db,
        },
    )


def speech_mask(vad: VADResult, duration: float, sample_rate: int) -> np.ndarray:
    """Boolean sample mask of speech regions, useful for trimming or silence stats."""
    n = int(duration * sample_rate)
    mask = np.zeros(n, dtype=bool)
    for region in vad.regions:
        s = max(0, int(region.start * sample_rate))
        e = min(n, int(region.end * sample_rate))
        mask[s:e] = True
    return mask


def longest_silence_gaps(vad: VADResult, duration: float) -> list[tuple[float, float]]:
    """Gaps between speech regions, longest first. Used as a call-quality signal."""
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for region in vad.regions:
        if region.start - cursor > 0.5:
            gaps.append((round(cursor, 2), round(region.start, 2)))
        cursor = max(cursor, region.end)
    if duration - cursor > 0.5:
        gaps.append((round(cursor, 2), round(duration, 2)))
    return sorted(gaps, key=lambda g: g[1] - g[0], reverse=True)
