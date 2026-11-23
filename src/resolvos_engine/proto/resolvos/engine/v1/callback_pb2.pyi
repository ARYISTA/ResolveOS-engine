from resolvos.engine.v1 import engine_pb2 as _engine_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class GetCaseContextRequest(_message.Message):
    __slots__ = ("tenant_id", "case_id", "trace_id")
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    CASE_ID_FIELD_NUMBER: _ClassVar[int]
    TRACE_ID_FIELD_NUMBER: _ClassVar[int]
    tenant_id: str
    case_id: str
    trace_id: str
    def __init__(self, tenant_id: _Optional[str] = ..., case_id: _Optional[str] = ..., trace_id: _Optional[str] = ...) -> None: ...

class GetCaseContextResponse(_message.Message):
    __slots__ = ("customer_id", "customer_name", "customer_tier", "customer_dispute_count", "transaction_id", "transaction_amount", "transaction_status", "merchant", "occurred_at")
    CUSTOMER_ID_FIELD_NUMBER: _ClassVar[int]
    CUSTOMER_NAME_FIELD_NUMBER: _ClassVar[int]
    CUSTOMER_TIER_FIELD_NUMBER: _ClassVar[int]
    CUSTOMER_DISPUTE_COUNT_FIELD_NUMBER: _ClassVar[int]
    TRANSACTION_ID_FIELD_NUMBER: _ClassVar[int]
    TRANSACTION_AMOUNT_FIELD_NUMBER: _ClassVar[int]
    TRANSACTION_STATUS_FIELD_NUMBER: _ClassVar[int]
    MERCHANT_FIELD_NUMBER: _ClassVar[int]
    OCCURRED_AT_FIELD_NUMBER: _ClassVar[int]
    customer_id: str
    customer_name: str
    customer_tier: str
    customer_dispute_count: int
    transaction_id: str
    transaction_amount: str
    transaction_status: str
    merchant: str
    occurred_at: str
    def __init__(self, customer_id: _Optional[str] = ..., customer_name: _Optional[str] = ..., customer_tier: _Optional[str] = ..., customer_dispute_count: _Optional[int] = ..., transaction_id: _Optional[str] = ..., transaction_amount: _Optional[str] = ..., transaction_status: _Optional[str] = ..., merchant: _Optional[str] = ..., occurred_at: _Optional[str] = ...) -> None: ...

class ValidateCaseRequest(_message.Message):
    __slots__ = ("tenant_id", "case_id", "requested_amount", "transaction_id", "customer_id")
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    CASE_ID_FIELD_NUMBER: _ClassVar[int]
    REQUESTED_AMOUNT_FIELD_NUMBER: _ClassVar[int]
    TRANSACTION_ID_FIELD_NUMBER: _ClassVar[int]
    CUSTOMER_ID_FIELD_NUMBER: _ClassVar[int]
    tenant_id: str
    case_id: str
    requested_amount: str
    transaction_id: str
    customer_id: str
    def __init__(self, tenant_id: _Optional[str] = ..., case_id: _Optional[str] = ..., requested_amount: _Optional[str] = ..., transaction_id: _Optional[str] = ..., customer_id: _Optional[str] = ...) -> None: ...

class ValidationCheck(_message.Message):
    __slots__ = ("rule", "passed", "reason")
    RULE_FIELD_NUMBER: _ClassVar[int]
    PASSED_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    rule: str
    passed: bool
    reason: str
    def __init__(self, rule: _Optional[str] = ..., passed: _Optional[bool] = ..., reason: _Optional[str] = ...) -> None: ...

class ValidateCaseResponse(_message.Message):
    __slots__ = ("valid", "checks", "message")
    VALID_FIELD_NUMBER: _ClassVar[int]
    CHECKS_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    valid: bool
    checks: _containers.RepeatedCompositeFieldContainer[ValidationCheck]
    message: str
    def __init__(self, valid: _Optional[bool] = ..., checks: _Optional[_Iterable[_Union[ValidationCheck, _Mapping]]] = ..., message: _Optional[str] = ...) -> None: ...

class SearchPolicyChunksRequest(_message.Message):
    __slots__ = ("tenant_id", "query_text", "top_k")
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    QUERY_TEXT_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    tenant_id: str
    query_text: str
    top_k: int
    def __init__(self, tenant_id: _Optional[str] = ..., query_text: _Optional[str] = ..., top_k: _Optional[int] = ...) -> None: ...

class SearchPolicyChunksResponse(_message.Message):
    __slots__ = ("chunks",)
    CHUNKS_FIELD_NUMBER: _ClassVar[int]
    chunks: _containers.RepeatedCompositeFieldContainer[_engine_pb2.PolicyReference]
    def __init__(self, chunks: _Optional[_Iterable[_Union[_engine_pb2.PolicyReference, _Mapping]]] = ...) -> None: ...

class EnforceDecisionRequest(_message.Message):
    __slots__ = ("tenant_id", "case_id", "decision", "recommended_amount", "confidence", "risk_level")
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    CASE_ID_FIELD_NUMBER: _ClassVar[int]
    DECISION_FIELD_NUMBER: _ClassVar[int]
    RECOMMENDED_AMOUNT_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    RISK_LEVEL_FIELD_NUMBER: _ClassVar[int]
    tenant_id: str
    case_id: str
    decision: str
    recommended_amount: str
    confidence: float
    risk_level: str
    def __init__(self, tenant_id: _Optional[str] = ..., case_id: _Optional[str] = ..., decision: _Optional[str] = ..., recommended_amount: _Optional[str] = ..., confidence: _Optional[float] = ..., risk_level: _Optional[str] = ...) -> None: ...

class EnforcementRuleCheck(_message.Message):
    __slots__ = ("rule", "passed", "reason")
    RULE_FIELD_NUMBER: _ClassVar[int]
    PASSED_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    rule: str
    passed: bool
    reason: str
    def __init__(self, rule: _Optional[str] = ..., passed: _Optional[bool] = ..., reason: _Optional[str] = ...) -> None: ...

class EnforceDecisionResponse(_message.Message):
    __slots__ = ("verdict", "checks", "reason")
    VERDICT_FIELD_NUMBER: _ClassVar[int]
    CHECKS_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    verdict: str
    checks: _containers.RepeatedCompositeFieldContainer[EnforcementRuleCheck]
    reason: str
    def __init__(self, verdict: _Optional[str] = ..., checks: _Optional[_Iterable[_Union[EnforcementRuleCheck, _Mapping]]] = ..., reason: _Optional[str] = ...) -> None: ...

class ExecuteRefundRequest(_message.Message):
    __slots__ = ("tenant_id", "case_id", "amount", "idempotency_key")
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    CASE_ID_FIELD_NUMBER: _ClassVar[int]
    AMOUNT_FIELD_NUMBER: _ClassVar[int]
    IDEMPOTENCY_KEY_FIELD_NUMBER: _ClassVar[int]
    tenant_id: str
    case_id: str
    amount: str
    idempotency_key: str
    def __init__(self, tenant_id: _Optional[str] = ..., case_id: _Optional[str] = ..., amount: _Optional[str] = ..., idempotency_key: _Optional[str] = ...) -> None: ...

class ExecuteRefundResponse(_message.Message):
    __slots__ = ("refund_id", "status", "gateway_ref", "error")
    REFUND_ID_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    GATEWAY_REF_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    refund_id: str
    status: str
    gateway_ref: str
    error: str
    def __init__(self, refund_id: _Optional[str] = ..., status: _Optional[str] = ..., gateway_ref: _Optional[str] = ..., error: _Optional[str] = ...) -> None: ...
