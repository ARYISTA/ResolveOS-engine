from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ResolveCaseRequest(_message.Message):
    __slots__ = ("tenant_id", "case_id", "customer_id", "transaction_id", "ticket_text", "requested_amount", "trace_id")
    TENANT_ID_FIELD_NUMBER: _ClassVar[int]
    CASE_ID_FIELD_NUMBER: _ClassVar[int]
    CUSTOMER_ID_FIELD_NUMBER: _ClassVar[int]
    TRANSACTION_ID_FIELD_NUMBER: _ClassVar[int]
    TICKET_TEXT_FIELD_NUMBER: _ClassVar[int]
    REQUESTED_AMOUNT_FIELD_NUMBER: _ClassVar[int]
    TRACE_ID_FIELD_NUMBER: _ClassVar[int]
    tenant_id: str
    case_id: str
    customer_id: str
    transaction_id: str
    ticket_text: str
    requested_amount: str
    trace_id: str
    def __init__(self, tenant_id: _Optional[str] = ..., case_id: _Optional[str] = ..., customer_id: _Optional[str] = ..., transaction_id: _Optional[str] = ..., ticket_text: _Optional[str] = ..., requested_amount: _Optional[str] = ..., trace_id: _Optional[str] = ...) -> None: ...

class ResumeCaseRequest(_message.Message):
    __slots__ = ("case_id", "trace_id", "reviewer", "decision", "approved_amount", "comment")
    CASE_ID_FIELD_NUMBER: _ClassVar[int]
    TRACE_ID_FIELD_NUMBER: _ClassVar[int]
    REVIEWER_FIELD_NUMBER: _ClassVar[int]
    DECISION_FIELD_NUMBER: _ClassVar[int]
    APPROVED_AMOUNT_FIELD_NUMBER: _ClassVar[int]
    COMMENT_FIELD_NUMBER: _ClassVar[int]
    case_id: str
    trace_id: str
    reviewer: str
    decision: str
    approved_amount: str
    comment: str
    def __init__(self, case_id: _Optional[str] = ..., trace_id: _Optional[str] = ..., reviewer: _Optional[str] = ..., decision: _Optional[str] = ..., approved_amount: _Optional[str] = ..., comment: _Optional[str] = ...) -> None: ...

class EngineEvent(_message.Message):
    __slots__ = ("case_id", "seq", "trace_id", "node_started", "node_completed", "node_failed", "hitl_required", "final_decision")
    CASE_ID_FIELD_NUMBER: _ClassVar[int]
    SEQ_FIELD_NUMBER: _ClassVar[int]
    TRACE_ID_FIELD_NUMBER: _ClassVar[int]
    NODE_STARTED_FIELD_NUMBER: _ClassVar[int]
    NODE_COMPLETED_FIELD_NUMBER: _ClassVar[int]
    NODE_FAILED_FIELD_NUMBER: _ClassVar[int]
    HITL_REQUIRED_FIELD_NUMBER: _ClassVar[int]
    FINAL_DECISION_FIELD_NUMBER: _ClassVar[int]
    case_id: str
    seq: int
    trace_id: str
    node_started: NodeStartedEvent
    node_completed: NodeCompletedEvent
    node_failed: NodeFailedEvent
    hitl_required: HitlRequiredEvent
    final_decision: FinalDecisionEvent
    def __init__(self, case_id: _Optional[str] = ..., seq: _Optional[int] = ..., trace_id: _Optional[str] = ..., node_started: _Optional[_Union[NodeStartedEvent, _Mapping]] = ..., node_completed: _Optional[_Union[NodeCompletedEvent, _Mapping]] = ..., node_failed: _Optional[_Union[NodeFailedEvent, _Mapping]] = ..., hitl_required: _Optional[_Union[HitlRequiredEvent, _Mapping]] = ..., final_decision: _Optional[_Union[FinalDecisionEvent, _Mapping]] = ...) -> None: ...

class NodeStartedEvent(_message.Message):
    __slots__ = ("node", "ts")
    NODE_FIELD_NUMBER: _ClassVar[int]
    TS_FIELD_NUMBER: _ClassVar[int]
    node: str
    ts: str
    def __init__(self, node: _Optional[str] = ..., ts: _Optional[str] = ...) -> None: ...

class NodeCompletedEvent(_message.Message):
    __slots__ = ("node", "duration_ms", "output_json")
    NODE_FIELD_NUMBER: _ClassVar[int]
    DURATION_MS_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_JSON_FIELD_NUMBER: _ClassVar[int]
    node: str
    duration_ms: int
    output_json: str
    def __init__(self, node: _Optional[str] = ..., duration_ms: _Optional[int] = ..., output_json: _Optional[str] = ...) -> None: ...

class NodeFailedEvent(_message.Message):
    __slots__ = ("node", "error")
    NODE_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    node: str
    error: str
    def __init__(self, node: _Optional[str] = ..., error: _Optional[str] = ...) -> None: ...

class HitlRequiredEvent(_message.Message):
    __slots__ = ("reason", "risk_level")
    REASON_FIELD_NUMBER: _ClassVar[int]
    RISK_LEVEL_FIELD_NUMBER: _ClassVar[int]
    reason: str
    risk_level: str
    def __init__(self, reason: _Optional[str] = ..., risk_level: _Optional[str] = ...) -> None: ...

class FinalDecisionEvent(_message.Message):
    __slots__ = ("decision", "recommended_action", "recommended_amount", "confidence", "risk_level", "policy_references", "requires_human_review", "reasoning_summary", "trace_id", "model_config")
    DECISION_FIELD_NUMBER: _ClassVar[int]
    RECOMMENDED_ACTION_FIELD_NUMBER: _ClassVar[int]
    RECOMMENDED_AMOUNT_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    RISK_LEVEL_FIELD_NUMBER: _ClassVar[int]
    POLICY_REFERENCES_FIELD_NUMBER: _ClassVar[int]
    REQUIRES_HUMAN_REVIEW_FIELD_NUMBER: _ClassVar[int]
    REASONING_SUMMARY_FIELD_NUMBER: _ClassVar[int]
    TRACE_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_CONFIG_FIELD_NUMBER: _ClassVar[int]
    decision: str
    recommended_action: str
    recommended_amount: str
    confidence: float
    risk_level: str
    policy_references: _containers.RepeatedCompositeFieldContainer[PolicyReference]
    requires_human_review: bool
    reasoning_summary: str
    trace_id: str
    model_config: ModelConfig
    def __init__(self, decision: _Optional[str] = ..., recommended_action: _Optional[str] = ..., recommended_amount: _Optional[str] = ..., confidence: _Optional[float] = ..., risk_level: _Optional[str] = ..., policy_references: _Optional[_Iterable[_Union[PolicyReference, _Mapping]]] = ..., requires_human_review: _Optional[bool] = ..., reasoning_summary: _Optional[str] = ..., trace_id: _Optional[str] = ..., model_config: _Optional[_Union[ModelConfig, _Mapping]] = ...) -> None: ...

class PolicyReference(_message.Message):
    __slots__ = ("policy_id", "version", "document_name", "section", "page_number", "chunk_id", "excerpt", "similarity_score")
    POLICY_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    DOCUMENT_NAME_FIELD_NUMBER: _ClassVar[int]
    SECTION_FIELD_NUMBER: _ClassVar[int]
    PAGE_NUMBER_FIELD_NUMBER: _ClassVar[int]
    CHUNK_ID_FIELD_NUMBER: _ClassVar[int]
    EXCERPT_FIELD_NUMBER: _ClassVar[int]
    SIMILARITY_SCORE_FIELD_NUMBER: _ClassVar[int]
    policy_id: str
    version: int
    document_name: str
    section: str
    page_number: int
    chunk_id: str
    excerpt: str
    similarity_score: float
    def __init__(self, policy_id: _Optional[str] = ..., version: _Optional[int] = ..., document_name: _Optional[str] = ..., section: _Optional[str] = ..., page_number: _Optional[int] = ..., chunk_id: _Optional[str] = ..., excerpt: _Optional[str] = ..., similarity_score: _Optional[float] = ...) -> None: ...

class ModelConfig(_message.Message):
    __slots__ = ("provider", "model", "version", "date")
    PROVIDER_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    DATE_FIELD_NUMBER: _ClassVar[int]
    provider: str
    model: str
    version: str
    date: str
    def __init__(self, provider: _Optional[str] = ..., model: _Optional[str] = ..., version: _Optional[str] = ..., date: _Optional[str] = ...) -> None: ...
