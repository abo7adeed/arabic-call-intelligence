"""Accessors for objects created once at startup and stored on app.state."""
from __future__ import annotations

from fastapi import Request

from app.config import Settings
from app.services.jobs import JobManager
from app.services.pipeline import CallAnalysisPipeline
from app.services.storage import CallStore


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_store(request: Request) -> CallStore:
    return request.app.state.store


def get_jobs(request: Request) -> JobManager:
    return request.app.state.jobs


def get_pipeline(request: Request) -> CallAnalysisPipeline:
    return request.app.state.pipeline
