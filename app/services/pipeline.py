"""End-to-end pipeline: audio -> VAD -> ASR -> (diarization) -> NLP -> analytics."""
from __future__ import annotations

import logging
import time
from pathlib import Path

from app.analytics.call_analytics import build_call_analytics
from app.asr.base import ASRBackend, TranscriptSegment
from app.audio.loader import load_audio
from app.audio.vad import detect_speech, longest_silence_gaps
from app.config import Settings
from app.diarization.alignment import align_speakers, speaker_talk_time
from app.diarization.base import DiarizationBackend, DiarizationResult
from app.nlp.pipeline import NLPAnalyzer

logger = logging.getLogger(__name__)


class CallAnalysisPipeline:
    def __init__(self, settings: Settings, asr: ASRBackend, diarizer: DiarizationBackend,
                 nlp: NLPAnalyzer | None = None):
        self.settings = settings
        self.asr = asr
        self.diarizer = diarizer
        self.nlp = nlp or NLPAnalyzer(settings)

    def analyze(
        self,
        path: Path,
        *,
        filename: str | None = None,
        language: str | None = None,
        speaker_roles: dict[str, str] | None = None,
        enable_diarization: bool | None = None,
        call_id: str | None = None,
    ) -> dict:
        timings: dict[str, float] = {}
        warnings: list[str] = []

        t0 = time.perf_counter()
        audio = load_audio(
            path,
            target_sr=self.settings.target_sample_rate,
            max_duration=self.settings.max_duration_seconds,
            ffmpeg=self.settings.ffmpeg_binary,
            ffprobe=self.settings.ffprobe_binary,
        )
        timings["audio_load"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        vad = detect_speech(audio.samples, audio.sample_rate)
        timings["vad"] = time.perf_counter() - t1
        if not vad.regions:
            warnings.append("VAD found no speech; the transcript will probably be empty")

        want_diarization = self.settings.diarization_enabled if enable_diarization is None else enable_diarization
        t2 = time.perf_counter()
        if want_diarization:
            diarization = self.diarizer.diarize(audio.samples, audio.sample_rate)
        else:
            reason = ("diarization is disabled on this server (ACI_DIARIZATION_ENABLED=false)"
                      if not self.settings.diarization_enabled
                      else "diarization disabled for this request")
            diarization = DiarizationResult(
                available=False, turns=[], backend=self.diarizer.name, reason=reason,
            )
        timings["diarization"] = time.perf_counter() - t2
        if want_diarization and not diarization.available:
            warnings.append(f"diarization requested but unavailable: {diarization.reason}")

        t3 = time.perf_counter()
        asr_result = self.asr.transcribe(audio.samples, audio.sample_rate,
                                         language=language or self.settings.asr_language)
        timings["asr"] = time.perf_counter() - t3
        if not asr_result.segments:
            warnings.append("ASR returned no segments; check the audio language and level")

        segments = asr_result.segments
        alignment_meta = {"method": "none", "assigned": 0, "unassigned": len(segments)}
        if diarization.available and diarization.turns:
            segments, alignment_meta = align_speakers(segments, diarization.turns)
            asr_result.segments = segments
        else:
            alignment_meta = {"method": "none", "assigned": 0, "unassigned": len(segments),
                              "note": "no diarization turns; speaker fields left empty"}

        roles = {k: v for k, v in (speaker_roles or {}).items() if v in ("agent", "customer")}
        unknown_speakers = sorted({s.speaker for s in segments if s.speaker and s.speaker not in roles})
        if roles and unknown_speakers:
            warnings.append(f"speakers without a role mapping: {', '.join(unknown_speakers)}")

        silence_gaps = longest_silence_gaps(vad, audio.duration)

        t4 = time.perf_counter()
        nlp_result = self.nlp.analyze(segments, roles=roles, silence_gaps=silence_gaps)
        timings["nlp"] = time.perf_counter() - t4
        timings["total"] = time.perf_counter() - t0
        timings["real_time_factor"] = timings["total"] / audio.duration if audio.duration else 0.0
        timings["asr_real_time_factor"] = timings["asr"] / audio.duration if audio.duration else 0.0

        analytics = build_call_analytics(
            asr=asr_result, vad=vad, diarization=diarization, nlp=nlp_result,
            roles=roles, silence_gaps=silence_gaps, timings=timings,
        )

        return {
            "call_id": call_id,
            "filename": filename or path.name,
            "status": "completed",
            "audio": {
                "duration_seconds": round(audio.duration, 3),
                "sample_rate": audio.sample_rate,
                "source_format": audio.source_format,
                "source_sample_rate": audio.source_sample_rate,
                "channels": audio.channels,
                "decoded_with": audio.decoded_with,
            },
            "vad": vad.to_dict(),
            "transcript": asr_result.to_dict(),
            "diarization": {**diarization.to_dict(), "alignment": alignment_meta,
                            "talk_time_seconds": speaker_talk_time(segments)},
            "analytics": analytics,
            "warnings": warnings,
            "config": {
                "asr_backend": self.settings.asr_backend,
                "asr_model": self.settings.asr_model,
                "device": self.settings.asr_device,
                "compute_type": self.settings.asr_compute_type,
                "diarization_enabled": self.settings.diarization_enabled,
                "llm_enabled": self.settings.llm_enabled,
            },
        }
