"""Strict Pydantic schemas for structured LLM node outputs."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field, WithJsonSchema, field_validator

from resolvos_engine.money import MONEY_LIMIT


def _reject_bool(value: Any) -> Any:
    # Pydantic would otherwise coerce `true` to 1, i.e. to full confidence.
    if isinstance(value, bool):
        raise ValueError("expected a number, got a boolean")
    return value


# The JSON schema shown to the model stays a plain number; parsing is exact.
Amount = Annotated[Decimal, BeforeValidator(_reject_bool), WithJsonSchema({"type": "number"})]
Money = Annotated[
    Decimal, BeforeValidator(_reject_bool), WithJsonSchema({"type": "number", "minimum": 0.0})
]
Probability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False), BeforeValidator(_reject_bool)]


class ExtractedEntities(BaseModel):
    order_id: str | None = None
    amount: Amount | None = None
    reason: str = ""


class IntakeOutput(BaseModel):
    intent: str = Field(min_length=1, max_length=120)
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    confidence: Probability
    summary: str = Field(min_length=1)


class DecisionOutput(BaseModel):
    decision: Literal["APPROVE_REFUND", "REJECT", "PARTIAL_REFUND", "NEEDS_INFO"]
    recommended_amount: Money = Field(ge=0, lt=MONEY_LIMIT)
    confidence: Probability
    reasoning_summary: str = Field(min_length=1)
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="chunkId of each policy excerpt relied on; a refund must cite at least one",
    )

    @field_validator("recommended_amount")
    @classmethod
    def round_money(cls, v: Decimal) -> Decimal:
        return v.quantize(Decimal("0.01")) + 0  # + 0 turns -0.00 into 0.00


class RiskOutput(BaseModel):
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    risk_score: Probability
    risk_factors: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1)


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    served_model: str = ""  # model name reported by the provider
