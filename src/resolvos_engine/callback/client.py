"""Typed gRPC client wrapping BackendCallback hosted by Spring Boot."""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

import grpc

from resolvos_engine.logging_setup import get_logger
from resolvos_engine.money import MoneyError, parse_money
from resolvos_engine.proto.resolvos.engine.v1 import callback_pb2, callback_pb2_grpc, engine_pb2
from resolvos_engine.server.auth import TOKEN_METADATA_KEY

logger = get_logger(__name__)

_TRANSIENT_CODES = {
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
}


# Spring writes the details of these for the caller. Others may carry addresses or SQL.
_READABLE_CODES = {
    grpc.StatusCode.NOT_FOUND,
    grpc.StatusCode.PERMISSION_DENIED,
    grpc.StatusCode.INVALID_ARGUMENT,
    grpc.StatusCode.FAILED_PRECONDITION,
}


class BackendCallbackError(RuntimeError):
    """Raised when a Spring BackendCallback RPC fails."""

    def __init__(self, operation: str, code: grpc.StatusCode | None, detail: str) -> None:
        self.operation = operation
        self.code = code
        self.detail = detail
        super().__init__(f"BackendCallback.{operation} failed ({code}): {detail}")

    @property
    def outcome_unknown(self) -> bool:
        """The call may have taken effect in Spring although no answer arrived."""
        return self.code in _TRANSIENT_CODES

    @property
    def public_message(self) -> str:
        reason = self.detail if self.code is None or self.code in _READABLE_CODES else self.code.name
        return f"Backend {self.operation} failed: {reason}"


@dataclass(frozen=True)
class CaseContextData:
    customer_id: str
    customer_name: str
    customer_tier: str
    customer_dispute_count: int
    transaction_id: str
    transaction_amount: Decimal
    transaction_status: str
    merchant: str
    occurred_at: str


@dataclass(frozen=True)
class ValidationCheckData:
    rule: str
    passed: bool
    reason: str


@dataclass(frozen=True)
class ValidateCaseData:
    valid: bool
    checks: list[ValidationCheckData]
    message: str


@dataclass(frozen=True)
class PolicyChunkData:
    policy_id: str
    version: int
    document_name: str
    section: str
    page_number: int
    chunk_id: str
    excerpt: str
    similarity_score: float

    def to_frontend_dict(self) -> dict:
        return {
            "policyId": self.policy_id,
            "version": self.version,
            "documentName": self.document_name,
            "page": self.page_number,
            "section": self.section,
            "chunkId": self.chunk_id,
            "excerpt": self.excerpt,
            "score": self.similarity_score,
        }

    def to_proto(self) -> engine_pb2.PolicyReference:
        return engine_pb2.PolicyReference(
            policy_id=self.policy_id,
            version=self.version,
            document_name=self.document_name,
            section=self.section,
            page_number=self.page_number,
            chunk_id=self.chunk_id,
            excerpt=self.excerpt,
            similarity_score=self.similarity_score,
        )


@dataclass(frozen=True)
class EnforcementCheckData:
    rule: str
    passed: bool
    reason: str


@dataclass(frozen=True)
class EnforceDecisionData:
    verdict: str  # ALLOW | DENY | ESCALATE
    checks: list[EnforcementCheckData]
    reason: str


@dataclass(frozen=True)
class ExecuteRefundData:
    refund_id: str
    status: str  # SUCCESS | FAILED
    gateway_ref: str
    error: str


class BackendCallbackClientProtocol(Protocol):
    def get_case_context(self, tenant_id: str, case_id: str, trace_id: str) -> CaseContextData: ...

    def validate_case(
        self,
        tenant_id: str,
        case_id: str,
        requested_amount: str,
        transaction_id: str,
        customer_id: str,
        trace_id: str,
    ) -> ValidateCaseData: ...

    def search_policy_chunks(
        self,
        tenant_id: str,
        query_text: str,
        top_k: int,
        trace_id: str,
    ) -> list[PolicyChunkData]: ...

    def enforce_decision(
        self,
        tenant_id: str,
        case_id: str,
        decision: str,
        recommended_amount: str,
        confidence: float,
        risk_level: str,
        trace_id: str,
    ) -> EnforceDecisionData: ...

    def execute_refund(
        self,
        tenant_id: str,
        case_id: str,
        amount: str,
        idempotency_key: str,
        trace_id: str,
    ) -> ExecuteRefundData: ...


class GrpcBackendCallbackClient:
    """gRPC client for Spring Boot's BackendCallback service."""

    def __init__(
        self,
        target: str,
        *,
        service_token: str,
        timeout_seconds: float = 10.0,
        max_retries: int = 2,
    ) -> None:
        self._target = target
        self._service_token = service_token
        self._timeout = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._channel = grpc.insecure_channel(target)
        self._stub = callback_pb2_grpc.BackendCallbackStub(self._channel)

    def close(self) -> None:
        self._channel.close()

    def _metadata(self, tenant_id: str, trace_id: str) -> list[tuple[str, str]]:
        return [
            ("tenant_id", tenant_id),
            ("trace_id", trace_id),
            (TOKEN_METADATA_KEY, self._service_token),
        ]

    def _call_with_retry(self, operation: str, fn):
        attempts = self._max_retries + 1
        last_exc: grpc.RpcError | None = None
        for attempt in range(attempts):
            try:
                return fn()
            except grpc.RpcError as exc:
                last_exc = exc
                code = exc.code()
                if code in _TRANSIENT_CODES and attempt + 1 < attempts:
                    backoff = 0.2 * (2**attempt)
                    logger.warning(
                        "backend_callback_retrying",
                        operation=operation,
                        code=str(code),
                        attempt=attempt + 1,
                        backoff_s=backoff,
                    )
                    time.sleep(backoff)
                    continue
                raise BackendCallbackError(operation, code, exc.details() or str(exc)) from exc
        assert last_exc is not None
        raise BackendCallbackError(operation, last_exc.code(), last_exc.details() or str(last_exc))

    def get_case_context(self, tenant_id: str, case_id: str, trace_id: str) -> CaseContextData:
        req = callback_pb2.GetCaseContextRequest(
            tenant_id=tenant_id,
            case_id=case_id,
            trace_id=trace_id,
        )
        resp = self._call_with_retry(
            "GetCaseContext",
            lambda: self._stub.GetCaseContext(
                req, timeout=self._timeout, metadata=self._metadata(tenant_id, trace_id)
            ),
        )
        try:
            transaction_amount = parse_money(resp.transaction_amount, "transaction_amount")
        except MoneyError as exc:
            raise BackendCallbackError("GetCaseContext", None, str(exc)) from exc
        return CaseContextData(
            customer_id=resp.customer_id,
            customer_name=resp.customer_name,
            customer_tier=resp.customer_tier,
            customer_dispute_count=resp.customer_dispute_count,
            transaction_id=resp.transaction_id,
            transaction_amount=transaction_amount,
            transaction_status=resp.transaction_status,
            merchant=resp.merchant,
            occurred_at=resp.occurred_at,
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
        req = callback_pb2.ValidateCaseRequest(
            tenant_id=tenant_id,
            case_id=case_id,
            requested_amount=requested_amount,
            transaction_id=transaction_id,
            customer_id=customer_id,
        )
        resp = self._call_with_retry(
            "ValidateCase",
            lambda: self._stub.ValidateCase(
                req, timeout=self._timeout, metadata=self._metadata(tenant_id, trace_id)
            ),
        )
        return ValidateCaseData(
            valid=resp.valid,
            checks=[
                ValidationCheckData(rule=c.rule, passed=c.passed, reason=c.reason)
                for c in resp.checks
            ],
            message=resp.message,
        )

    def search_policy_chunks(
        self,
        tenant_id: str,
        query_text: str,
        top_k: int,
        trace_id: str,
    ) -> list[PolicyChunkData]:
        req = callback_pb2.SearchPolicyChunksRequest(
            tenant_id=tenant_id,
            query_text=query_text,
            top_k=top_k,
        )
        resp = self._call_with_retry(
            "SearchPolicyChunks",
            lambda: self._stub.SearchPolicyChunks(
                req, timeout=self._timeout, metadata=self._metadata(tenant_id, trace_id)
            ),
        )
        return [
            PolicyChunkData(
                policy_id=c.policy_id,
                version=c.version,
                document_name=c.document_name,
                section=c.section,
                page_number=c.page_number,
                chunk_id=c.chunk_id,
                excerpt=c.excerpt,
                similarity_score=c.similarity_score,
            )
            for c in resp.chunks
        ]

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
        req = callback_pb2.EnforceDecisionRequest(
            tenant_id=tenant_id,
            case_id=case_id,
            decision=decision,
            recommended_amount=recommended_amount,
            confidence=confidence,
            risk_level=risk_level,
        )
        resp = self._call_with_retry(
            "EnforceDecision",
            lambda: self._stub.EnforceDecision(
                req, timeout=self._timeout, metadata=self._metadata(tenant_id, trace_id)
            ),
        )
        return EnforceDecisionData(
            verdict=resp.verdict,
            checks=[
                EnforcementCheckData(rule=c.rule, passed=c.passed, reason=c.reason)
                for c in resp.checks
            ],
            reason=resp.reason,
        )

    def execute_refund(
        self,
        tenant_id: str,
        case_id: str,
        amount: str,
        idempotency_key: str,
        trace_id: str,
    ) -> ExecuteRefundData:
        req = callback_pb2.ExecuteRefundRequest(
            tenant_id=tenant_id,
            case_id=case_id,
            amount=amount,
            idempotency_key=idempotency_key,
        )
        # After a transport failure the refund may have happened. Spring keeps one refund per ticket
        # and returns it for a repeat, so the identical request is safe to send again.
        resp = self._call_with_retry(
            "ExecuteRefund",
            lambda: self._stub.ExecuteRefund(
                req, timeout=self._timeout, metadata=self._metadata(tenant_id, trace_id)
            ),
        )
        return ExecuteRefundData(
            refund_id=resp.refund_id,
            status=resp.status,
            gateway_ref=resp.gateway_ref,
            error=resp.error,
        )
