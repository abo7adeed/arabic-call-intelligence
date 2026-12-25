"""SQLite-backed store for calls and their results.

SQLite keeps the MVP single-process and dependency-free while still surviving a
restart. Swap this class for Postgres when you need multiple workers.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.errors import NotFound

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    duration_seconds REAL,
    language TEXT,
    asr_model TEXT,
    error TEXT,
    result_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_calls_created_at ON calls(created_at DESC);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CallStore:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def create(self, call_id: str, filename: str) -> dict:
        now = utcnow()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO calls (id, filename, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (call_id, filename, "queued", now, now),
            )
        return self.get(call_id)

    def set_status(self, call_id: str, status: str, *, error: str | None = None,
                   result: dict | None = None) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE calls SET status = ?, updated_at = ?, error = COALESCE(?, error), "
                "result_json = COALESCE(?, result_json) WHERE id = ?",
                (status, utcnow(), error, json.dumps(result, ensure_ascii=False) if result else None, call_id),
            )

    def save_result(self, call_id: str, result: dict) -> None:
        duration = (result.get("analytics", {}).get("facts", {}).get("audio", {}) or {}).get("duration_seconds")
        transcript = (result.get("analytics", {}).get("facts", {}).get("transcript", {}) or {})
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE calls SET status = ?, updated_at = ?, duration_seconds = ?, language = ?, "
                "asr_model = ?, result_json = ?, error = NULL WHERE id = ?",
                ("completed", utcnow(), duration, transcript.get("language"),
                 transcript.get("asr_model"), json.dumps(result, ensure_ascii=False), call_id),
            )

    def get(self, call_id: str) -> dict:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone()
        if row is None:
            raise NotFound(f"Call '{call_id}' was not found")
        return self._row_to_dict(row)

    def list(self, limit: int = 50, offset: int = 0) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, filename, status, created_at, updated_at, duration_seconds, language, asr_model, error "
                "FROM calls ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete(self, call_id: str) -> None:
        self.get(call_id)
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM calls WHERE id = ?", (call_id,))

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        data = dict(row)
        if data.get("result_json"):
            data["result"] = json.loads(data["result_json"])
        data.pop("result_json", None)
        return data
