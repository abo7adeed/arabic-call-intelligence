"""Tiny job runner.

One worker by default: ASR models are memory-hungry, and the platform should never
load two large models at once on an 8 GB laptop.
"""
from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

logger = logging.getLogger(__name__)


@dataclass
class Job:
    id: str
    call_id: str
    status: str = "queued"          # queued | running | succeeded | failed
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "job_id": self.id, "call_id": self.call_id, "status": self.status,
            "created_at": self.created_at, "started_at": self.started_at,
            "finished_at": self.finished_at, "error": self.error,
        }


class JobManager:
    def __init__(self, max_workers: int = 1):
        self._executor = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="aci-job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, call_id: str, fn: Callable[[], None]) -> Job:
        job = Job(id=f"job_{uuid.uuid4().hex[:12]}", call_id=call_id)
        with self._lock:
            self._jobs[job.id] = job
        self._executor.submit(self._run, job, fn)
        return job

    def _run(self, job: Job, fn: Callable[[], None]) -> None:
        job.status = "running"
        job.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            fn()
            job.status = "succeeded"
        except Exception as exc:  # the API reports this to the client
            logger.exception("job_failed", extra={"job_id": job.id, "call_id": job.call_id})
            job.status = "failed"
            job.error = str(exc)
        finally:
            job.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
