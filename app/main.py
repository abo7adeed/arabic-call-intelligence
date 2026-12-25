"""FastAPI application factory."""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import calls_router, health_router
from app.asr.base import ASRBackend
from app.asr.registry import build_asr
from app.config import Settings, get_settings
from app.diarization.base import DiarizationBackend, build_diarizer
from app.errors import AppError
from app.logging_config import configure_logging, request_id_var
from app.nlp.pipeline import NLPAnalyzer
from app.services.jobs import JobManager
from app.services.pipeline import CallAnalysisPipeline
from app.services.storage import CallStore

logger = logging.getLogger("app")


def create_app(
    settings: Settings | None = None,
    *,
    asr: ASRBackend | None = None,
    diarizer: DiarizationBackend | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        (settings.data_dir / "uploads").mkdir(parents=True, exist_ok=True)
        logger.info(
            "startup",
            extra={
                "version": settings.version,
                "asr_backend": settings.asr_backend,
                "asr_model": settings.asr_model,
                "device": settings.asr_device,
                "compute_type": settings.asr_compute_type,
                "diarization_enabled": settings.diarization_enabled,
                "llm_enabled": settings.llm_enabled,
                "data_dir": str(settings.data_dir),
            },
        )
        yield
        app.state.jobs.shutdown()
        logger.info("shutdown")

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description=(
            "Arabic customer-service call intelligence: ASR with timestamps, optional speaker "
            "diarization, rule-based Arabic NLP, structured call analytics. Facts and "
            "interpretations are reported separately."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.state.settings = settings
    app.state.store = CallStore(settings.data_dir / "calls.sqlite3")
    app.state.jobs = JobManager(settings.max_concurrent_jobs)
    app.state.asr = asr or build_asr(settings)
    app.state.diarizer = diarizer or build_diarizer(settings)
    app.state.pipeline = CallAnalysisPipeline(
        settings, app.state.asr, app.state.diarizer, NLPAnalyzer(settings)
    )

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["x-request-id"] = rid
        response.headers["x-process-time-ms"] = f"{elapsed_ms:.1f}"
        logger.info(
            "request",
            extra={
                "request_id": rid,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round(elapsed_ms, 1),
            },
        )
        return response

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError):
        logger.warning("app_error", extra={"code": exc.code, "path": request.url.path,
                                          "details": exc.details})
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "validation_failed", "message": "Request validation failed",
                               "details": {"errors": exc.errors()}}},
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": "http_error", "message": str(exc.detail), "details": {}}},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception):
        logger.exception("unhandled_error", extra={"path": request.url.path})
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error",
                               "message": "Unexpected server error. Check the server logs.",
                               "details": {"request_id": request_id_var.get()}}},
        )

    app.include_router(health_router)
    app.include_router(calls_router)
    return app


app = create_app()
