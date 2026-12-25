from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.api.deps import get_settings
from app.config import Settings
from app.nlp.lexicons import INTENT_PATTERNS
from app.schemas import CapabilitiesResponse, ComponentHealth, HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Liveness and component status")
def health(request: Request, settings: Settings = Depends(get_settings)) -> HealthResponse:
    asr = request.app.state.asr
    diarizer = request.app.state.diarizer
    diarization_available, diarization_reason = diarizer.availability()

    components = {
        "asr": ComponentHealth(
            available=True,
            detail=f"{settings.asr_backend}:{settings.asr_model} on {settings.asr_device}/{settings.asr_compute_type}",
            extra=asr.describe(),
        ),
        "diarization": ComponentHealth(available=diarization_available, detail=diarization_reason,
                                       extra=diarizer.describe()),
        "llm": ComponentHealth(
            available=settings.llm_enabled,
            detail=settings.llm_model if settings.llm_enabled else "disabled (rule-based summaries only)",
        ),
    }
    return HealthResponse(status="ok", version=settings.version, environment=settings.environment,
                          components=components)


@router.get("/api/v1/capabilities", response_model=CapabilitiesResponse,
            summary="What this instance can do right now")
def capabilities(request: Request, settings: Settings = Depends(get_settings)) -> CapabilitiesResponse:
    diarizer = request.app.state.diarizer
    available, reason = diarizer.availability()
    return CapabilitiesResponse(
        asr=request.app.state.asr.describe(),
        diarization={"backend": diarizer.name, "available": available, "reason": reason},
        llm={"enabled": settings.llm_enabled, "provider": settings.llm_provider,
             "model": settings.llm_model if settings.llm_enabled else None},
        supported_formats=list(settings.allowed_extensions),
        max_upload_mb=settings.max_upload_mb,
        max_duration_seconds=settings.max_duration_seconds,
        intents=sorted(INTENT_PATTERNS) + ["other"],
        nlp_components=["sentiment", "intent", "topics", "complaint", "agent_indicators",
                        "compliance", "summary"],
    )
