"""Typed application errors. Each one maps to an HTTP status in the API layer."""
from __future__ import annotations


class AppError(Exception):
    """Base class for expected, user-facing failures."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict:
        return {"error": {"code": self.code, "message": self.message, "details": self.details}}


class ValidationFailed(AppError):
    status_code = 422
    code = "validation_failed"


class UnsupportedMediaType(AppError):
    status_code = 415
    code = "unsupported_media_type"


class PayloadTooLarge(AppError):
    status_code = 413
    code = "payload_too_large"


class AudioDecodeError(AppError):
    status_code = 422
    code = "audio_decode_error"


class AudioTooLong(AppError):
    status_code = 422
    code = "audio_too_long"


class NotFound(AppError):
    status_code = 404
    code = "not_found"


class ConfigurationError(AppError):
    status_code = 500
    code = "configuration_error"


class JobConflict(AppError):
    status_code = 409
    code = "job_conflict"
