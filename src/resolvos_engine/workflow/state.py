"""Explicit typed state definition for the 8-node ResolvOS LangGraph workflow."""

from __future__ import annotations

import hashlib
from typing import Any, TypedDict


NODES_ORDER = (
    "INTAKE",
    "VALIDATION",
    "POLICY_RETRIEVAL",
    "DECISION",
    "RISK",
    "ENFORCEMENT",
    "HUMAN_REVIEW",
    "EXECUTION",
)


def make_thread_id(tenant_id: str, case_id: str) -> str:
    """Tenant-scoped deterministic thread identifier for LangGraph checkpointing.

    Ids without a colon (Spring sends UUIDs) keep the original `tenant:case` form, so existing
    checkpoints stay reachable. Otherwise the tenant length is prefixed: `tenant:case` would let
    ("a:b", "c") and ("a", "b:c") share a thread. A prefixed id has at least three colons, a
    plain one exactly one, so the two forms never meet.
    """
    if ":" in tenant_id or ":" in case_id:
        return f"{len(tenant_id)}:{tenant_id}:{case_id}"
    return f"{tenant_id}:{case_id}"


def compute_decision_version(
    tenant_id: str,
    case_id: str,
    decision: str,
    recommended_amount: str,
    confidence: float,
) -> str:
    """Cryptographic fingerprint binding a human approval to an exact decision & amount."""
    raw = f"{tenant_id}|{case_id}|{decision}|{recommended_amount}|{confidence:.4f}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class ResolutionState(TypedDict, total=False):
    # Identity & correlation
    tenant_id: str
    case_id: str
    customer_id: str
    transaction_id: str
    trace_id: str
    thread_id: str

    # Input
    ticket_text: str
    requested_amount: str

    # Trusted backend context (from BackendCallback.GetCaseContext)
    customer_name: str
    customer_tier: str
    customer_dispute_count: int
    transaction_amount: str
    transaction_status: str
    merchant: str
    occurred_at: str

    # Node 1: INTAKE
    intake_result: dict[str, Any]

    # Node 2: VALIDATION
    validation_valid: bool
    validation_checks: list[dict[str, Any]]
    validation_message: str

    # Node 3: POLICY_RETRIEVAL
    policy_chunks: list[dict[str, Any]]

    # Node 4: DECISION (LLM recommendation only)
    decision: str
    recommended_amount: str
    confidence: float
    reasoning_summary: str
    cited_chunk_ids: list[str]
    decision_version: str

    # Node 5: RISK
    risk_level: str
    risk_score: float
    risk_factors: list[str]

    # Node 6: ENFORCEMENT (authoritative Spring PEP verdict)
    pep_verdict: str  # ALLOW | DENY | ESCALATE
    pep_checks: list[dict[str, Any]]
    pep_reason: str
    enforced_amount: str  # exact amount submitted to EnforceDecision

    # Node 7: HUMAN_REVIEW
    human_decision: str  # APPROVED | REJECTED
    human_reviewer: str
    human_approved_amount: str
    human_comment: str
    human_decision_version: str

    # Node 8: EXECUTION
    refund_id: str
    refund_status: str
    refund_gateway_ref: str
    refund_error: str

    # Telemetry & lifecycle
    model_config: dict[str, str]
    token_usage: dict[str, int]
    requires_human_review: bool
    final_verdict: str  # ALLOW | DENY
    failed_node: str | None
    error: str | None
    completed: bool
