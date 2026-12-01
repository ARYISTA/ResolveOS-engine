"""Strict Pydantic schemas for structured LLM node outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ExtractedEntities(BaseModel):
    order_id: str | None = None
    amount: float | None = None
    reason: str = ""


class IntakeOutput(BaseModel):
    intent: str = Field(min_length=1, max_length=120)
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(min_length=1)


class DecisionOutput(BaseModel):
    decision: Literal["APPROVE_REFUND", "REJECT", "PARTIAL_REFUND", "NEEDS_INFO"]
    recommended_amount: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_summary: str = Field(min_length=1)
    cited_chunk_ids: list[str] = Field(default_factory=list)

    @field_validator("recommended_amount")
    @classmethod
    def round_money(cls, v: float) -> float:
        return round(v, 2)


class RiskOutput(BaseModel):
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_factors: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1)


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
