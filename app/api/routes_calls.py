"""Call upload and retrieval endpoints."""
from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, status

from app.api.deps import get_jobs, get_pipeline, get_settings, get_store
from app.config import Settings
from app.errors import NotFound, ValidationFailed
from app.schemas import CallCreated, CallList, CallRecord, CallSummary, JobStatus
from app.services.jobs import JobManager
from app.services.pipeline import CallAnalysisPipeline
from app.services.storage import CallStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["calls"])

CHUNK = 1024 * 256


def _uploads_dir(settings: Settings) -> Path:
    path = settings.data_dir / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path


@router.post("/calls", response_model=CallCreated, status_code=status.HTTP_202_ACCEPTED,
             summary="Upload a call recording and start analysis")
async def create_call(
    request: Request,
    file: UploadFile = File(..., description="WAV, MP3, M4A or FLAC recording"),
    language: str | None = Form(default=None, description="ASR language code, default 'ar'"),
    speaker_roles: str | None = Form(default=None,
                                     description='JSON map of speaker id to role, e.g. {"SPEAKER_00":"agent"}'),
    diarization: bool | None = Form(default=None, description="Override diarization for this call"),
    settings: Settings = Depends(get_settings),
    store: CallStore = Depends(get_store),
    jobs: JobManager = Depends(get_jobs),
    pipeline: CallAnalysisPipeline = Depends(get_pipeline),
) -> CallCreated:
    filename = file.filename or "upload"
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in settings.allowed_extensions:
        raise ValidationFailed(
            f"Unsupported file type '.{ext}'", details={"allowed": list(settings.allowed_extensions)}
        )

    roles: dict[str, str] = {}
    if speaker_roles:
        try:
            parsed = json.loads(speaker_roles)
        except json.JSONDecodeError as exc:
            raise ValidationFailed(f"speaker_roles is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict) or any(v not in ("agent", "customer") for v in parsed.values()):
            raise ValidationFailed('speaker_roles must map speaker ids to "agent" or "customer"')
        roles = {str(k): str(v) for k, v in parsed.items()}

    call_id = f"call_{uuid.uuid4().hex[:12]}"
    target = _uploads_dir(settings) / f"{call_id}.{ext}"

    written = 0
    try:
        with target.open("wb") as handle:
            while chunk := await file.read(CHUNK):
                written += len(chunk)
                if written > settings.max_upload_bytes:
                    raise ValidationFailed(
                        f"File exceeds the {settings.max_upload_mb:.0f} MB limit",
                        details={"max_bytes": settings.max_upload_bytes},
                    )
                handle.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if written == 0:
        target.unlink(missing_ok=True)
        raise ValidationFailed("Uploaded file is empty")

    store.create(call_id, filename)

    def _run() -> None:
        store.set_status(call_id, "running")
        try:
            result = pipeline.analyze(
                target, filename=filename, language=language, speaker_roles=roles,
                enable_diarization=diarization, call_id=call_id,
            )
            result["source"] = {"upload_filename": filename, "stored_path": str(target)}
            store.save_result(call_id, result)
        except Exception as exc:
            store.set_status(call_id, "failed", error=str(exc))
            raise

    job = jobs.submit(call_id, _run)
    logger.info("call_queued", extra={"call_id": call_id, "job_id": job.id, "bytes": written})

    return CallCreated(call_id=call_id, job_id=job.id, status="queued",
                       detail_url=f"/api/v1/calls/{call_id}")


@router.get("/calls", response_model=CallList, summary="List analysed calls")
def list_calls(limit: int = Query(default=50, ge=1, le=200), offset: int = Query(default=0, ge=0),
               store: CallStore = Depends(get_store)) -> CallList:
    rows = store.list(limit=limit, offset=offset)
    return CallList(count=len(rows), calls=[CallSummary(**r) for r in rows])


@router.get("/calls/{call_id}", response_model=CallRecord, summary="Get one call with its full result")
def get_call(call_id: str, store: CallStore = Depends(get_store)) -> CallRecord:
    return CallRecord(**store.get(call_id))


@router.delete("/calls/{call_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a call")
def delete_call(call_id: str, store: CallStore = Depends(get_store)) -> None:
    record = store.get(call_id)
    stored = ((record.get("result") or {}).get("source") or {}).get("stored_path")
    if stored:
        Path(stored).unlink(missing_ok=True)
    store.delete(call_id)


@router.get("/jobs/{job_id}", response_model=JobStatus, summary="Job progress")
def get_job(job_id: str, jobs: JobManager = Depends(get_jobs)) -> JobStatus:
    job = jobs.get(job_id)
    if job is None:
        raise NotFound(f"Job '{job_id}' was not found")
    return JobStatus(**job.to_dict())
