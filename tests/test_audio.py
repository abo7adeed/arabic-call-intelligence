from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.audio.loader import load_audio, validate_upload
from app.audio.vad import detect_speech, longest_silence_gaps
from app.errors import AudioDecodeError, PayloadTooLarge, UnsupportedMediaType


def test_validate_upload_accepts_supported_types():
    assert validate_upload("call.MP3", 1000, allowed=("wav", "mp3", "m4a", "flac"), max_bytes=10_000) == "mp3"


def test_validate_upload_rejects_bad_extension():
    with pytest.raises(UnsupportedMediaType):
        validate_upload("call.ogg", 1000, allowed=("wav", "mp3"), max_bytes=10_000)


def test_validate_upload_rejects_oversize():
    with pytest.raises(PayloadTooLarge):
        validate_upload("call.wav", 20_000, allowed=("wav",), max_bytes=10_000)


def test_validate_upload_rejects_empty():
    with pytest.raises(AudioDecodeError):
        validate_upload("call.wav", 0, allowed=("wav",), max_bytes=10_000)


def test_load_audio_resamples_to_16k_mono(tmp_path: Path):
    sr = 44100
    mono = (0.2 * np.sin(np.arange(sr) / 100)).astype(np.float32)
    stereo = np.stack([mono, mono], axis=1)
    path = tmp_path / "stereo.wav"
    sf.write(str(path), stereo, sr)
    audio = load_audio(path, target_sr=16000)
    assert audio.sample_rate == 16000
    assert audio.samples.ndim == 1
    assert abs(audio.duration - 1.0) < 0.05


def test_load_audio_rejects_silent_file(tmp_path: Path):
    path = tmp_path / "silent.wav"
    sf.write(str(path), np.zeros(16000, dtype=np.float32), 16000)
    with pytest.raises(AudioDecodeError):
        load_audio(path)


def test_load_audio_rejects_missing_file(tmp_path: Path):
    with pytest.raises(AudioDecodeError):
        load_audio(tmp_path / "nope.wav")


def test_vad_finds_bursts_and_silence():
    sr = 16000
    audio = np.zeros(sr * 6, dtype=np.float32)
    for start, end in ((1, 2), (4, 5)):
        audio[start * sr:end * sr] = 0.2 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    result = detect_speech(audio, sr)
    assert len(result.regions) == 2
    assert 0.75 < result.regions[0].start < 1.3
    assert result.speech_ratio > 0.2
    gaps = longest_silence_gaps(result, 6.0)
    assert gaps and gaps[0][1] - gaps[0][0] > 1.0


def test_vad_empty_audio():
    result = detect_speech(np.zeros(0, dtype=np.float32), 16000)
    assert result.regions == []
    assert result.speech_ratio == 0.0
