"""Attach diarization turns to transcript segments by temporal overlap."""
from __future__ import annotations

from app.asr.base import TranscriptSegment
from app.diarization.base import SpeakerTurn


def align_speakers(
    segments: list[TranscriptSegment],
    turns: list[SpeakerTurn],
    *,
    min_overlap_ratio: float = 0.2,
) -> tuple[list[TranscriptSegment], dict]:
    """Return segments with speaker labels where overlap is convincing.

    A segment keeps speaker=None when no turn covers at least `min_overlap_ratio`
    of it. That is intentional: a guess here would be a fabricated identity.
    """
    if not turns:
        return [TranscriptSegment(**{**s.__dict__, "speaker": None}) for s in segments], {
            "method": "overlap",
            "assigned": 0,
            "unassigned": len(segments),
            "note": "no diarization turns available",
        }

    aligned: list[TranscriptSegment] = []
    assigned = 0
    for seg in segments:
        overlap_by_speaker: dict[str, float] = {}
        for turn in turns:
            start = max(seg.start, turn.start)
            end = min(seg.end, turn.end)
            if end > start:
                overlap_by_speaker[turn.speaker] = overlap_by_speaker.get(turn.speaker, 0.0) + (end - start)
        speaker = None
        confidence = None
        if overlap_by_speaker:
            best_speaker, best_overlap = max(overlap_by_speaker.items(), key=lambda kv: kv[1])
            seg_duration = max(1e-6, seg.end - seg.start)
            ratio = best_overlap / seg_duration
            if ratio >= min_overlap_ratio:
                speaker = best_speaker
                confidence = round(min(1.0, ratio), 3)
                assigned += 1
        aligned.append(
            TranscriptSegment(
                id=seg.id, start=seg.start, end=seg.end, text=seg.text,
                speaker=speaker, speaker_confidence=confidence,
                avg_logprob=seg.avg_logprob, no_speech_prob=seg.no_speech_prob,
            )
        )
    return aligned, {
        "method": "max-temporal-overlap",
        "min_overlap_ratio": min_overlap_ratio,
        "assigned": assigned,
        "unassigned": len(segments) - assigned,
    }


def speaker_talk_time(segments: list[TranscriptSegment]) -> dict[str, float]:
    talk: dict[str, float] = {}
    for seg in segments:
        if not seg.speaker:
            continue
        talk[seg.speaker] = talk.get(seg.speaker, 0.0) + seg.duration
    return {k: round(v, 2) for k, v in sorted(talk.items())}
