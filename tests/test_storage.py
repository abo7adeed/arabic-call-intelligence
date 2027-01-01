"""Tests for the SQLite call store."""

from __future__ import annotations

import pytest

from app.errors import NotFound
from app.services.storage import CallStore


@pytest.fixture()
def store(tmp_path) -> CallStore:
    return CallStore(tmp_path / "calls.sqlite")


def test_create_then_get_returns_the_queued_call(store):
    created = store.create("call_1", "recording.wav")

    assert created["id"] == "call_1"
    assert created["filename"] == "recording.wav"
    assert created["status"] == "queued"
    assert created["created_at"] == created["updated_at"]


def test_get_on_an_unknown_id_raises_not_found(store):
    with pytest.raises(NotFound):
        store.get("call_missing")


def test_set_status_keeps_an_earlier_error_when_none_is_passed(store):
    store.create("call_1", "a.wav")

    store.set_status("call_1", "failed", error="ffmpeg died")
    store.set_status("call_1", "failed")

    assert store.get("call_1")["error"] == "ffmpeg died"


def test_save_result_writes_the_columns_and_clears_the_error(store):
    store.create("call_1", "a.wav")
    store.set_status("call_1", "failed", error="first attempt died")
    result = {
        "analytics": {
            "facts": {
                "audio": {"duration_seconds": 12.5},
                "transcript": {"language": "ar", "asr_model": "fake"},
            }
        },
        "transcript": {"segments": [{"text": "مرحبا"}]},
    }

    store.save_result("call_1", result)

    record = store.get("call_1")
    assert record["status"] == "completed"
    assert record["duration_seconds"] == 12.5
    assert record["language"] == "ar"
    assert record["asr_model"] == "fake"
    assert record["error"] is None
    assert record["result"] == result


def test_list_is_paged_and_leaves_the_result_payload_out(store):
    for position in range(5):
        store.create(f"call_{position}", f"{position}.wav")

    assert len(store.list(limit=2)) == 2
    assert len(store.list(limit=2, offset=4)) == 1
    assert "result" not in store.list(limit=1)[0]


def test_delete_removes_the_call(store):
    store.create("call_1", "a.wav")

    store.delete("call_1")

    with pytest.raises(NotFound):
        store.get("call_1")
