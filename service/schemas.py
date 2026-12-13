"""Pydantic-схемы API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .features import PRIORITY_ORDER


class BatchPredictRequest(BaseModel):
    snapshots: list[dict[str, Any]] = Field(..., min_length=1, max_length=500)
    with_explanations: bool = True


class QueueRequest(BaseModel):
    queue_group_id: str | None = None
    with_explanations: bool = True


class DecisionRequest(BaseModel):
    action: Literal["accept", "override", "manual_review"]
    incident_id: str
    snapshot_id: str | None = None
    queue_group_id: str | None = None
    model_priority: str
    model_confidence: float | None = None
    model_p1_score: float | None = None
    rules_priority: str | None = None
    rules_score: float | None = None
    final_priority: str | None = None
    reason: str | None = None
    comment: str | None = None
    latency_ms: float | None = None
    request_id: str | None = None
    model_version: str | None = None

    @field_validator("model_priority", "rules_priority", "final_priority")
    @classmethod
    def _validate_priority(cls, value: str | None) -> str | None:
        if value is None:
            return value
        normalized = value.strip().upper()
        if normalized not in PRIORITY_ORDER:
            raise ValueError(f"Приоритет должен быть одним из {PRIORITY_ORDER}")
        return normalized

    @model_validator(mode="after")
    def _validate_decision(self) -> DecisionRequest:
        if self.action == "override":
            if not self.final_priority:
                raise ValueError("Для override обязателен final_priority")
            if not self.reason or not self.reason.strip():
                raise ValueError("Для override обязательна причина несогласия")
        if self.action == "accept" and not self.final_priority:
            self.final_priority = self.model_priority
        return self
