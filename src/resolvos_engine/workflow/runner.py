"""Workflow runner translating LangGraph streaming events into EngineEvent protos."""

from __future__ import annotations

import json
import threading
from decimal import Decimal
from typing import Any, Iterable

from langgraph.types import Command

from resolvos_engine.callback.client import PolicyChunkData
from resolvos_engine.logging_setup import get_logger
from resolvos_engine.proto.resolvos.engine.v1 import engine_pb2
from resolvos_engine.workflow.state import ResolutionState, make_thread_id

logger = get_logger(__name__)


def _wire_default(value: Any) -> Any:
    # Spring and the frontend read amounts as JSON numbers. money.py bounds them to 14 digits,
    # so this conversion at the wire boundary is lossless.
    return float(value) if isinstance(value, Decimal) else str(value)


class WorkflowRunner:
    """Executes Resolve and Resume against the compiled LangGraph StateGraph."""

    def __init__(self, graph) -> None:
        self._graph = graph
        # Per-thread lock prevents concurrent checkpoint corruption on duplicate calls
        self._thread_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    def _lock_for(self, thread_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._thread_locks.get(thread_id)
            if lock is None:
                lock = threading.Lock()
                self._thread_locks[thread_id] = lock
            return lock

    def _to_engine_event(
        self,
        case_id: str,
        seq: int,
        trace_id: str,
        payload: dict[str, Any],
    ) -> engine_pb2.EngineEvent | None:
        kind = payload.get("kind")
        if kind == "NODE_STARTED":
            return engine_pb2.EngineEvent(
                case_id=case_id,
                seq=seq,
                trace_id=trace_id,
                node_started=engine_pb2.NodeStartedEvent(
                    node=payload["node"],
                    ts=payload["ts"],
                ),
            )
        if kind == "NODE_COMPLETED":
            return engine_pb2.EngineEvent(
                case_id=case_id,
                seq=seq,
                trace_id=trace_id,
                node_completed=engine_pb2.NodeCompletedEvent(
                    node=payload["node"],
                    duration_ms=int(payload["duration_ms"]),
                    output_json=json.dumps(payload["output"], default=_wire_default),
                ),
            )
        if kind == "NODE_FAILED":
            return engine_pb2.EngineEvent(
                case_id=case_id,
                seq=seq,
                trace_id=trace_id,
                node_failed=engine_pb2.NodeFailedEvent(
                    node=payload["node"],
                    error=str(payload["error"]),
                ),
            )
        return None

    def _build_final_decision_event(
        self,
        case_id: str,
        seq: int,
        trace_id: str,
        state: ResolutionState,
    ) -> engine_pb2.EngineEvent:
        refs = []
        for c in state.get("policy_chunks", []):
            refs.append(
                PolicyChunkData(
                    policy_id=str(c.get("policyId", "")),
                    version=int(c.get("version", 1)),
                    document_name=str(c.get("documentName", "")),
                    section=str(c.get("section", "")),
                    page_number=int(c.get("page", 1)),
                    chunk_id=str(c.get("chunkId", "")),
                    excerpt=str(c.get("excerpt", "")),
                    similarity_score=float(c.get("score", 0.0)),
                ).to_proto()
            )
        mc = state.get("model_config") or {}
        final_decision = state.get("decision", "REJECT")
        if state.get("human_decision") == "REJECTED":
            final_decision = "REJECT"
        recommended_amt = state.get("human_approved_amount") or state.get("recommended_amount") or "0.00"
        verdict = state.get("final_verdict") or state.get("pep_verdict") or "DENY"

        return engine_pb2.EngineEvent(
            case_id=case_id,
            seq=seq,
            trace_id=trace_id,
            final_decision=engine_pb2.FinalDecisionEvent(
                decision=final_decision,
                recommended_action=verdict,
                recommended_amount=str(recommended_amt),
                confidence=float(state.get("confidence", 0.0)),
                risk_level=state.get("risk_level", "LOW"),
                policy_references=refs,
                requires_human_review=bool(state.get("requires_human_review", False)),
                reasoning_summary=state.get("reasoning_summary", ""),
                trace_id=trace_id,
                model_config=engine_pb2.ModelConfig(
                    provider=str(mc.get("provider", "")),
                    model=str(mc.get("model", "")),
                    version=str(mc.get("version", "")),
                    date=str(mc.get("date", "")),
                ),
            ),
        )

    def resolve(
        self,
        request: engine_pb2.ResolveCaseRequest,
        metadata: dict[str, str],
    ) -> Iterable[engine_pb2.EngineEvent]:
        thread_id = make_thread_id(request.tenant_id, request.case_id)
        config = {"configurable": {"thread_id": thread_id}}
        trace_id = request.trace_id or metadata.get("trace_id", "")

        with self._lock_for(thread_id):
            snapshot = self._graph.get_state(config)
            existing = snapshot.values if snapshot and snapshot.values else None

            # Idempotency: if case already completed cleanly, do not duplicate execution
            if existing and existing.get("completed") and not snapshot.next:
                logger.info("resolve_idempotent_replay", case_id=request.case_id, thread_id=thread_id)
                yield self._build_final_decision_event(request.case_id, 1, trace_id, existing)
                return

            initial_state: ResolutionState = {
                "tenant_id": request.tenant_id,
                "case_id": request.case_id,
                "customer_id": request.customer_id,
                "transaction_id": request.transaction_id,
                "ticket_text": request.ticket_text,
                "requested_amount": request.requested_amount,
                "trace_id": trace_id,
                "thread_id": thread_id,
                "failed_node": None,
                "error": None,
                "completed": False,
            }

            seq = 0
            interrupted = False
            interrupt_data: dict[str, Any] = {}

            for mode, chunk in self._graph.stream(
                initial_state,
                config=config,
                stream_mode=["custom", "updates"],
            ):
                if mode == "custom" and isinstance(chunk, dict):
                    seq += 1
                    ev = self._to_engine_event(request.case_id, seq, trace_id, chunk)
                    if ev is not None:
                        yield ev
                elif mode == "updates" and isinstance(chunk, dict) and "__interrupt__" in chunk:
                    interrupted = True
                    intr_tuple = chunk["__interrupt__"]
                    if intr_tuple and hasattr(intr_tuple[0], "value") and isinstance(intr_tuple[0].value, dict):
                        interrupt_data = intr_tuple[0].value

            final_snapshot = self._graph.get_state(config)
            final_state: ResolutionState = final_snapshot.values if final_snapshot and final_snapshot.values else {}

            if interrupted:
                seq += 1
                yield engine_pb2.EngineEvent(
                    case_id=request.case_id,
                    seq=seq,
                    trace_id=trace_id,
                    hitl_required=engine_pb2.HitlRequiredEvent(
                        reason=str(interrupt_data.get("reason") or final_state.get("pep_reason") or "Human review required"),
                        risk_level=str(interrupt_data.get("risk_level") or final_state.get("risk_level") or "HIGH"),
                    ),
                )
                return

            if not final_state.get("failed_node"):
                seq += 1
                yield self._build_final_decision_event(request.case_id, seq, trace_id, final_state)

    def resume(
        self,
        request: engine_pb2.ResumeCaseRequest,
        metadata: dict[str, str],
    ) -> Iterable[engine_pb2.EngineEvent]:
        tenant_id = metadata.get("tenant_id") or metadata.get("x-tenant-id", "")
        if not tenant_id:
            raise PermissionError("tenant_id metadata is required for Resume")

        thread_id = make_thread_id(tenant_id, request.case_id)
        config = {"configurable": {"thread_id": thread_id}}
        trace_id = request.trace_id or metadata.get("trace_id", "")

        with self._lock_for(thread_id):
            snapshot = self._graph.get_state(config)
            if not snapshot or not snapshot.values:
                raise KeyError(f"No workflow checkpoint found for thread {thread_id}")

            existing: ResolutionState = snapshot.values
            if existing.get("tenant_id") != tenant_id:
                raise PermissionError("Cross-tenant resume rejected")

            # Duplicate resume / already completed -> idempotent return without re-running EXECUTION
            if existing.get("completed") and not snapshot.next:
                logger.info("resume_idempotent_duplicate", case_id=request.case_id, thread_id=thread_id)
                yield self._build_final_decision_event(request.case_id, 1, trace_id, existing)
                return

            # Retry after EXECUTION failure on a previously APPROVED human review
            if not snapshot.next and existing.get("failed_node") == "EXECUTION" and existing.get("human_decision") == "APPROVED":
                logger.info("resume_retry_execution", case_id=request.case_id, thread_id=thread_id)
                self._graph.update_state(
                    config,
                    {"failed_node": None, "error": None},
                    as_node="HUMAN_REVIEW",
                )
                seq = 0
                for mode, chunk in self._graph.stream(
                    None,
                    config=config,
                    stream_mode=["custom", "updates"],
                ):
                    if mode == "custom" and isinstance(chunk, dict):
                        seq += 1
                        ev = self._to_engine_event(request.case_id, seq, trace_id, chunk)
                        if ev is not None:
                            yield ev
                final_snapshot = self._graph.get_state(config)
                final_state = final_snapshot.values if final_snapshot and final_snapshot.values else {}
                if not final_state.get("failed_node"):
                    seq += 1
                    yield self._build_final_decision_event(request.case_id, seq, trace_id, final_state)
                return

            if not snapshot.next:
                raise ValueError(f"Workflow for case {request.case_id} is not paused for HITL (failed_node={existing.get('failed_node')})")

            resume_cmd = Command(
                resume={
                    "tenant_id": tenant_id,
                    "case_id": request.case_id,
                    "decision": request.decision,
                    "reviewer": request.reviewer,
                    "approved_amount": request.approved_amount,
                    "comment": request.comment,
                    "decision_version": metadata.get("decision_version") or existing.get("decision_version", ""),
                }
            )

            seq = 0
            for mode, chunk in self._graph.stream(
                resume_cmd,
                config=config,
                stream_mode=["custom", "updates"],
            ):
                if mode == "custom" and isinstance(chunk, dict):
                    seq += 1
                    ev = self._to_engine_event(request.case_id, seq, trace_id, chunk)
                    if ev is not None:
                        yield ev

            final_snapshot = self._graph.get_state(config)
            final_state: ResolutionState = final_snapshot.values if final_snapshot and final_snapshot.values else {}
            if not final_state.get("failed_node"):
                seq += 1
                yield self._build_final_decision_event(request.case_id, seq, trace_id, final_state)
