from app.asr.base import TranscriptSegment
from app.config import Settings
from app.diarization.alignment import align_speakers, speaker_talk_time
from app.diarization.base import NullDiarizer, SpeakerTurn, build_diarizer


def test_alignment_assigns_by_overlap():
    segments = [TranscriptSegment(0, 0.0, 2.0, "a"), TranscriptSegment(1, 2.0, 4.0, "b")]
    turns = [SpeakerTurn(0.0, 2.5, "SPEAKER_00"), SpeakerTurn(2.5, 4.0, "SPEAKER_01")]
    aligned, meta = align_speakers(segments, turns)
    assert [s.speaker for s in aligned] == ["SPEAKER_00", "SPEAKER_01"]
    assert meta["assigned"] == 2


def test_alignment_leaves_weak_overlap_unassigned():
    segments = [TranscriptSegment(0, 0.0, 10.0, "a")]
    turns = [SpeakerTurn(0.0, 1.0, "SPEAKER_00")]  # 10% overlap only
    aligned, meta = align_speakers(segments, turns, min_overlap_ratio=0.2)
    assert aligned[0].speaker is None
    assert meta["unassigned"] == 1


def test_no_turns_means_no_speakers():
    segments = [TranscriptSegment(0, 0.0, 2.0, "a")]
    aligned, meta = align_speakers(segments, [])
    assert aligned[0].speaker is None
    assert meta["assigned"] == 0


def test_null_diarizer_is_explicitly_unavailable():
    diarizer = NullDiarizer("disabled in tests")
    available, reason = diarizer.availability()
    assert available is False
    assert reason == "disabled in tests"
    result = diarizer.diarize([], 16000)
    assert result.available is False and result.turns == []


def test_build_diarizer_without_token_returns_null(tmp_path):
    settings = Settings(data_dir=tmp_path, diarization_enabled=True, hf_token=None)
    diarizer = build_diarizer(settings)
    assert diarizer.availability()[0] is False
    assert "HF_TOKEN" in (diarizer.availability()[1] or "")


def test_talk_time_ignores_unlabelled_segments():
    segments = [TranscriptSegment(0, 0.0, 2.0, "a", speaker="S1"),
                TranscriptSegment(1, 2.0, 5.0, "b", speaker=None)]
    assert speaker_talk_time(segments) == {"S1": 2.0}
