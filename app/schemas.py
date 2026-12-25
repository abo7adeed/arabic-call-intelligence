"""API contract (Pydantic v2)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ComponentHealth(BaseModel):
    available: bool
    detail: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    environment: str
    components: dict[str, ComponentHealth]


class CapabilitiesResponse(BaseModel):
    asr: dict[str, Any]
    diarization: dict[str, Any]
    llm: dict[str, Any]
    supported_formats: list[str]
    max_upload_mb: float
    max_duration_seconds: float
    intents: list[str]
    nlp_components: list[str]


class CallCreated(BaseModel):
    call_id: str
    job_id: str
    status: str
    detail_url: str


class JobStatus(BaseModel):
    job_id: str
    call_id: str
    status: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None


class CallSummary(BaseModel):
    id: str
    filename: str
    status: str
    created_at: str
    updated_at: str
    duration_seconds: float | None = None
    language: str | None = None
    asr_model: str | None = None
    error: str | None = None


class CallRecord(CallSummary):
    result: dict[str, Any] | None = None


class CallList(BaseModel):
    count: int
    calls: list[CallSummary]


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorBody
