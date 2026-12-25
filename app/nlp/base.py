"""Shared result shape for every NLP component.

Every output says how it was produced (`method`), whether it is a fact read off the
transcript (`kind="detected"`) or a model/rule interpretation (`kind="interpreted"`),
and which transcript segments support it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Evidence:
    segment_ids: list[int] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)
    quotes: list[dict] = field(default_factory=list)  # {segment_id, text}

    def to_dict(self) -> dict:
        return {"segment_ids": self.segment_ids, "terms": self.terms, "quotes": self.quotes}


@dataclass
class ComponentResult:
    value: Any
    method: str
    kind: str = "interpreted"          # detected | interpreted
    confidence: float | None = None
    evidence: Evidence = field(default_factory=Evidence)
    notes: str | None = None
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "value": self.value,
            "method": self.method,
            "kind": self.kind,
            "confidence": self.confidence,
            "evidence": self.evidence.to_dict(),
            "notes": self.notes,
            "details": self.details,
        }
