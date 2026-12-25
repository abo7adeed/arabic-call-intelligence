"""Audio validation and decoding.

Every accepted file is decoded to 16 kHz mono float32 in memory. ffmpeg does the
decoding because it is the only tool that handles WAV/MP3/M4A/FLAC uniformly;
soundfile is the fallback for WAV/FLAC when ffmpeg is not installed.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.errors import AudioDecodeError, AudioTooLong, PayloadTooLarge, UnsupportedMediaType

TARGET_SAMPLE_RATE = 16000


@dataclass
class AudioBuffer:
    samples: np.ndarray          # float32, mono, -1..1
    sample_rate: int
    duration: float              # seconds
    source_format: str
    source_sample_rate: int | None = None
    channels: int | None = None
    decoded_with: str = "ffmpeg"

    def trimmed(self, start: float, end: float) -> "AudioBuffer":
        s = max(0, int(start * self.sample_rate))
        e = min(len(self.samples), int(end * self.sample_rate))
        return AudioBuffer(
            samples=self.samples[s:e],
            sample_rate=self.sample_rate,
            duration=max(0.0, (e - s) / self.sample_rate),
            source_format=self.source_format,
            source_sample_rate=self.source_sample_rate,
            channels=self.channels,
            decoded_with=self.decoded_with,
        )


def validate_upload(filename: str | None, size_bytes: int, *, allowed: tuple[str, ...], max_bytes: int) -> str:
    """Check name and size before touching the bytes. Returns the normalised extension."""
    if not filename:
        raise UnsupportedMediaType("Uploaded file has no filename")
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in allowed:
        raise UnsupportedMediaType(
            f"Unsupported file type '.{ext}'. Supported: {', '.join('.' + a for a in allowed)}",
            details={"extension": ext, "allowed": list(allowed)},
        )
    if size_bytes <= 0:
        raise AudioDecodeError("Uploaded file is empty")
    if size_bytes > max_bytes:
        raise PayloadTooLarge(
            f"File is {size_bytes / 1048576:.1f} MB, limit is {max_bytes / 1048576:.0f} MB",
            details={"size_bytes": size_bytes, "max_bytes": max_bytes},
        )
    return ext


def _probe(path: Path, ffprobe: str) -> dict:
    if not shutil.which(ffprobe):
        return {}
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if out.returncode != 0:
            return {}
        return json.loads(out.stdout or "{}")
    except (subprocess.SubprocessError, json.JSONDecodeError, OSError):
        return {}


def load_audio(path: Path, *, target_sr: int = TARGET_SAMPLE_RATE, max_duration: float = 1800.0,
               ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe") -> AudioBuffer:
    """Decode any supported container to mono float32 at target_sr."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        raise AudioDecodeError("Audio file is missing or empty", details={"path": str(path)})

    probe = _probe(path, ffprobe)
    source_sr = None
    channels = None
    source_format = path.suffix.lower().lstrip(".")
    streams = probe.get("streams") or []
    if streams:
        source_sr = int(streams[0].get("sample_rate") or 0) or None
        channels = int(streams[0].get("channels") or 0) or None
        source_format = streams[0].get("codec_name") or source_format

    # Reject obviously over-long files before decoding them fully.
    fmt_duration = None
    try:
        fmt_duration = float(probe.get("format", {}).get("duration") or 0) or None
    except (TypeError, ValueError):
        fmt_duration = None
    if fmt_duration and fmt_duration > max_duration:
        raise AudioTooLong(
            f"Audio is {fmt_duration / 60:.1f} minutes, limit is {max_duration / 60:.0f} minutes",
            details={"duration_seconds": fmt_duration, "max_duration_seconds": max_duration},
        )

    samples: np.ndarray | None = None
    decoded_with = "ffmpeg"
    if shutil.which(ffmpeg):
        cmd = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-vn", "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=600, check=False)
        except subprocess.TimeoutExpired as exc:
            raise AudioDecodeError("ffmpeg timed out while decoding the file") from exc
        if proc.returncode != 0 or not proc.stdout:
            stderr = proc.stderr.decode("utf-8", "replace").strip().splitlines()
            raise AudioDecodeError(
                "ffmpeg could not decode this file",
                details={"reason": stderr[-1] if stderr else "unknown", "format": source_format},
            )
        samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    else:
        decoded_with = "soundfile"
        try:
            import soundfile as sf
        except ImportError as exc:  # pragma: no cover - depends on install
            raise AudioDecodeError(
                "Neither ffmpeg nor soundfile is available; install ffmpeg to decode audio"
            ) from exc
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        except Exception as exc:  # soundfile raises several unrelated types
            raise AudioDecodeError(f"soundfile could not decode this file: {exc}") from exc
        data = data.mean(axis=1)
        if sr != target_sr:
            data = _resample_linear(data, sr, target_sr)
        samples = data.astype(np.float32)

    if samples is None or samples.size == 0:
        raise AudioDecodeError("Decoded audio contains no samples")

    duration = samples.size / float(target_sr)
    if duration > max_duration:
        raise AudioTooLong(
            f"Audio is {duration / 60:.1f} minutes, limit is {max_duration / 60:.0f} minutes",
            details={"duration_seconds": duration, "max_duration_seconds": max_duration},
        )

    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 1.0:  # integer-scaled input that escaped normalisation
        samples = samples / peak
    if peak == 0.0:
        raise AudioDecodeError("Audio is silent (all samples are zero)")

    return AudioBuffer(
        samples=samples,
        sample_rate=target_sr,
        duration=duration,
        source_format=source_format,
        source_sample_rate=source_sr,
        channels=channels,
        decoded_with=decoded_with,
    )


def _resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    x_old = np.arange(len(x), dtype=np.float64)
    x_new = np.linspace(0, len(x) - 1, n_out, dtype=np.float64)
    return np.interp(x_new, x_old, x.astype(np.float64)).astype(np.float32)
