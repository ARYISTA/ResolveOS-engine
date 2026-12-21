"""Shared fixtures for ResolvOS Python engine tests."""

from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
from typing import Any

import grpc

from resolvos_engine.callback.client import (
    CaseContextData,
    EnforceDecisionData,
    EnforcementCheckData,
    ExecuteRefundData,
    PolicyChunkData,
    ValidateCaseData,
    ValidationCheckData,
)
from resolvos_engine.config import EngineSettings
from resolvos_engine.llm.client import MockLLMClient
from resolvos_engine.llm.schemas import DecisionOutput, IntakeOutput, RiskOutput, TokenUsage
from resolvos_engine.server.auth import TOKEN_METADATA_KEY

TEST_SERVICE_TOKEN = "test-service-token-" + "0" * 20


class _TokenInterceptor(grpc.UnaryStreamClientInterceptor):
    def intercept_unary_stream(self, continuation, client_call_details, request):
        metadata = [*(client_call_details.metadata or ()), (TOKEN_METADATA_KEY, TEST_SERVICE_TOKEN)]
        return continuation(client_call_details._replace(metadata=metadata), request)


@contextmanager
def authenticated_channel(port: int):
    """Channel that sends the service token, as Spring does."""
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        yield grpc.intercept_channel(channel, _TokenInterceptor())


class FakeBackendCallbackClient:
    """In-memory programmable BackendCallback test double."""

    def __init__(
        self,
        *,
        transaction_amount: str = "2500.00",
        validation_valid: bool = True,
        chunks: list[PolicyChunkData] | None = None,
        verdict: str = "ALLOW",
        pep_reason: str = "All policy enforcement checks passed",
        refund_status: str = "SUCCESS",
        refund_error: str = "",
        fail_get_context: bool = False,
    ) -> None:
        self.transaction_amount = Decimal(transaction_amount)
        self.validation_valid = validation_valid
        self.chunks = (
            [
                PolicyChunkData(
                    policy_id="pol-1",
                    version=1,
                    document_name="Meridian Refund Policy",
                    section="4.2 Failed UPI",
                    page_number=2,
                    chunk_id="chk-1",
                    excerpt="Failed UPI debits are refunded within T+1 working days.",
                    similarity_score=0.91,
                )
            ]
            if chunks is None
            else chunks
        )
        self.verdict = verdict
        self.pep_reason = pep_reason
        self.refund_status = refund_status
        self.refund_error = refund_error
        self.fail_get_context = fail_get_context
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.refund_executions: list[dict[str, Any]] = []

    def get_case_context(self, tenant_id: str, case_id: str, trace_id: str) -> CaseContextData:
        self.calls.append(("GetCaseContext", {"tenant_id": tenant_id, "case_id": case_id}))
        if self.fail_get_context:
            raise PermissionError("Cross-tenant access denied")
        return CaseContextData(
            customer_id="cust-1",
            customer_name="Arjun Sharma",
            customer_tier="Premium",
            customer_dispute_count=2,
            transaction_id="txn-1",
            transaction_amount=self.transaction_amount,
            transaction_status="Failed",
            merchant="ShopMart",
            occurred_at="2026-12-05T10:00:00Z",
        )

    def validate_case(
        self,
        tenant_id: str,
        case_id: str,
        requested_amount: str,
        transaction_id: str,
        customer_id: str,
        trace_id: str,
    ) -> ValidateCaseData:
        self.calls.append(("ValidateCase", {"tenant_id": tenant_id, "case_id": case_id}))
        return ValidateCaseData(
            valid=self.validation_valid,
            checks=[
                ValidationCheckData(
                    rule="CUSTOMER_EXISTS",
                    passed=True,
                    reason="Customer verified",
                ),
                ValidationCheckData(
                    rule="AMOUNT_LIMIT",
                    passed=self.validation_valid,
                    reason="Within limit" if self.validation_valid else "Exceeds transaction amount",
                ),
            ],
            message=(
                "Validation Agent: all core integrity checks passed"
                if self.validation_valid
                else "Validation Agent: 1 or more integrity checks failed"
            ),
        )

    def search_policy_chunks(
        self,
        tenant_id: str,
        query_text: str,
        top_k: int,
        trace_id: str,
    ) -> list[PolicyChunkData]:
        self.calls.append(("SearchPolicyChunks", {"tenant_id": tenant_id, "top_k": top_k}))
        return self.chunks[:top_k]

    def enforce_decision(
        self,
        tenant_id: str,
        case_id: str,
        decision: str,
        recommended_amount: str,
        confidence: float,
        risk_level: str,
        trace_id: str,
    ) -> EnforceDecisionData:
        self.calls.append(
            ("EnforceDecision", {"tenant_id": tenant_id, "case_id": case_id, "decision": decision})
        )
        return EnforceDecisionData(
            verdict=self.verdict,
            checks=[
                EnforcementCheckData(
                    rule="HITL_REQUIRED",
                    passed=self.verdict == "ALLOW",
                    reason=self.pep_reason,
                )
            ],
            reason=self.pep_reason,
        )

    def execute_refund(
        self,
        tenant_id: str,
        case_id: str,
        amount: str,
        idempotency_key: str,
        trace_id: str,
    ) -> ExecuteRefundData:
        rec = {
            "tenant_id": tenant_id,
            "case_id": case_id,
            "amount": amount,
            "idempotency_key": idempotency_key,
        }
        self.calls.append(("ExecuteRefund", rec))
        self.refund_executions.append(rec)
        return ExecuteRefundData(
            refund_id="ref-1" if self.refund_status == "SUCCESS" else "",
            status=self.refund_status,
            gateway_ref="GW-12345" if self.refund_status == "SUCCESS" else "",
            error=self.refund_error,
        )


class SpyMockLLMClient(MockLLMClient):
    """Counts LLM invocations to prove Resume does not re-run LLM calls."""

    def __init__(self, settings: EngineSettings) -> None:
        super().__init__(settings)
        self.intake_calls = 0
        self.decision_calls = 0
        self.risk_calls = 0

    def run_intake(self, ticket_text: str, requested_amount: float) -> tuple[IntakeOutput, TokenUsage]:
        self.intake_calls += 1
        return super().run_intake(ticket_text, requested_amount)

    def run_decision(self, *args, **kwargs) -> tuple[DecisionOutput, TokenUsage]:
        self.decision_calls += 1
        return super().run_decision(*args, **kwargs)

    def run_risk(self, *args, **kwargs) -> tuple[RiskOutput, TokenUsage]:
        self.risk_calls += 1
        return super().run_risk(*args, **kwargs)
