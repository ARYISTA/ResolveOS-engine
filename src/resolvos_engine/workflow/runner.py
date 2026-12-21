"""Workflow runner translating LangGraph streaming events into EngineEvent protos."""

from __future__ import annotations

import json
import threading
from contextlib import closing, contextmanager
from decimal import Decimal
from typing import Any, Callable, Iterator

from langgraph.types import Command

from resolvos_engine.callback.client import PolicyChunkData
from resolvos_engine.logging_setup import get_logger
from resolvos_engine.proto.resolvos.engine.v1 import engine_pb2
from resolvos_engine.workflow.nodes import validate_review
from resolvos_engine.workflow.state import ResolutionState, make_thread_id

logger = get_logger(__name__)

_LOCK_POLL_SECONDS = 0.5


def _always_active() -> bool:
    return True


def _wire_default(value: Any) -> Any:
    # Spring and the frontend read amounts as JSON numbers. money.py bounds them to 14 digits,
    # so this conversion at the wire boundary is lossless.
    return float(value) if isinstance(value, Decimal) else str(value)


def _tenant_from(metadata: dict[str, str]) -> str:
    return metadata.get("tenant_id") or metadata.get("x-tenant-id", "")


def _stopped_at_execution(snapshot) -> bool:
    """EXECUTION was authorised for a known amount but did not finish: it failed, or the engine stopped."""
    state = snapshot.values
    failed = not snapshot.next and state.get("failed_node") == "EXECUTION"
    authorized = state.get("enforced_amount") or state.get("human_approved_amount")
    return bool(authorized) and (failed or snapshot.next == ("EXECUTION",))


class WorkflowRunner:
    """Executes Resolve and Resume against the compiled LangGraph StateGraph."""

    def __init__(self, graph) -> None:
        self._graph = graph
        # One lock per case serialises duplicate calls. Entry: [lock, callers holding or waiting];
        # an entry is removed when its last caller leaves, so the table does not grow.
        self._locks: dict[str, list] = {}
        self._locks_guard = threading.Lock()

    @contextmanager
    def _case_lock(self, thread_id: str, client_active: Callable[[], bool]) -> Iterator[bool]:
        """Yields True once the case lock is held, or False if the client left while waiting."""
        with self._locks_guard:
            entry = self._locks.setdefault(thread_id, [threading.Lock(), 0])
            entry[1] += 1
        lock: threading.Lock = entry[0]
        acquired = False
        try:
            while not acquired and client_active():
                acquired = lock.acquire(timeout=_LOCK_POLL_SECONDS)
            if acquired and not client_active():
                lock.release()
                acquired = False
            yield acquired
        finally:
            if acquired:
                lock.release()
            with self._locks_guard:
                entry[1] -= 1
                if entry[1] == 0:
                    del self._locks[thread_id]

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
        for c in state.get("policy_chunks") or []:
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
        final_decision = state.get("decision") or "REJECT"
        if state.get("human_decision") == "REJECTED":
            final_decision = "REJECT"
        recommended_amt = state.get("human_approved_amount") or state.get("recommended_amount") or "0.00"
        verdict = "ALLOW" if state.get("final_verdict") == "ALLOW" else "DENY"

        return engine_pb2.EngineEvent(
            case_id=case_id,
            seq=seq,
            trace_id=trace_id,
            final_decision=engine_pb2.FinalDecisionEvent(
                decision=final_decision,
                recommended_action=verdict,
                recommended_amount=str(recommended_amt),
                confidence=float(state.get("confidence") or 0.0),
                risk_level=state.get("risk_level") or "",
                policy_references=refs,
                requires_human_review=bool(state.get("requires_human_review", False)),
                reasoning_summary=state.get("reasoning_summary") or "",
                trace_id=trace_id,
                model_config=engine_pb2.ModelConfig(
                    provider=str(mc.get("provider", "")),
                    model=str(mc.get("model", "")),
                    version=str(mc.get("version", "")),
                    date=str(mc.get("date", "")),
                ),
            ),
        )

    def _build_hitl_event(
        self, case_id: str, seq: int, trace_id: str, state: ResolutionState
    ) -> engine_pb2.EngineEvent:
        return engine_pb2.EngineEvent(
            case_id=case_id,
            seq=seq,
            trace_id=trace_id,
            hitl_required=engine_pb2.HitlRequiredEvent(
                reason=state.get("pep_reason") or "Human review required",
                risk_level=state.get("risk_level") or "HIGH",
            ),
        )

    def _run(
        self, graph_input: Any, config: dict[str, Any], case_id: str, trace_id: str
    ) -> Iterator[engine_pb2.EngineEvent]:
        """Stream one graph run, then the event that says how it ended."""
        seq = 0
        # durability="sync": a decision is on disk before the next node (the refund) starts.
        with closing(
            self._graph.stream(graph_input, config=config, stream_mode="custom", durability="sync")
        ) as chunks:
            try:
                for chunk in chunks:
                    event = self._to_engine_event(case_id, seq + 1, trace_id, chunk)
                    if event is not None:
                        seq += 1
                        yield event
            except GeneratorExit:
                # The client left. Stopping between nodes would leave a checkpoint that neither
                # Resume nor Resolve can continue (for example an approval with no EXECUTION), so
                # the run goes on to its end without the client. The case lock is held until then.
                logger.warning("client_left_finishing_run", case_id=case_id)
                for _ in chunks:
                    pass
                raise

        snapshot = self._graph.get_state(config)
        state: ResolutionState = snapshot.values
        if snapshot.next == ("HUMAN_REVIEW",):
            yield self._build_hitl_event(case_id, seq + 1, trace_id, state)
        elif state.get("completed"):
            yield self._build_final_decision_event(case_id, seq + 1, trace_id, state)
        elif not state.get("failed_node"):
            raise RuntimeError(f"Workflow stopped without an outcome (next={snapshot.next})")

    def _retry_execution(
        self, state: ResolutionState, config: dict[str, Any], case_id: str, trace_id: str
    ) -> Iterator[engine_pb2.EngineEvent]:
        """Run EXECUTION again with the amount already authorised; nothing is re-decided."""
        logger.info("retry_execution", case_id=case_id)
        authorized_by = "ENFORCEMENT" if state.get("pep_verdict") == "ALLOW" else "HUMAN_REVIEW"
        self._graph.update_state(config, {"failed_node": None, "error": None}, as_node=authorized_by)
        yield from self._run(None, config, case_id, trace_id)

    def resolve(
        self,
        request: engine_pb2.ResolveCaseRequest,
        metadata: dict[str, str],
        client_active: Callable[[], bool] = _always_active,
    ) -> Iterator[engine_pb2.EngineEvent]:
        caller_tenant = _tenant_from(metadata)
        if caller_tenant and caller_tenant != request.tenant_id:
            raise PermissionError("tenant_id metadata does not match the request")

        case_id = request.case_id
        thread_id = make_thread_id(request.tenant_id, case_id)
        config = {"configurable": {"thread_id": thread_id}}
        trace_id = request.trace_id or metadata.get("trace_id", "")

        with self._case_lock(thread_id, client_active) as acquired:
            if not acquired:
                logger.info("client_left_while_waiting", case_id=case_id)
                return
            snapshot = self._graph.get_state(config)
            existing: ResolutionState = snapshot.values
            if existing and (existing.get("tenant_id"), existing.get("case_id")) != (request.tenant_id, case_id):
                raise PermissionError("Checkpoint belongs to another tenant or case")

            # Spring delivers Resolve at least once, so each repeat must be harmless.
            if existing.get("completed") and not snapshot.next:
                logger.info("resolve_idempotent_replay", case_id=case_id)
                yield self._build_final_decision_event(case_id, 1, trace_id, existing)
                return
            if snapshot.next == ("HUMAN_REVIEW",):
                # Deciding again would change what the reviewer is looking at.
                logger.info("resolve_replays_escalation", case_id=case_id)
                yield self._build_hitl_event(case_id, 1, trace_id, existing)
                return
            if _stopped_at_execution(snapshot):
                # The refund may have happened. Spring accepts only the same amount again.
                yield from self._retry_execution(existing, config, case_id, trace_id)
                return

            # Clear every channel, so nothing from an earlier failed run (such as an old
            # human approval) can authorise this one.
            initial_state = {
                **dict.fromkeys(ResolutionState.__annotations__),
                "tenant_id": request.tenant_id,
                "case_id": case_id,
                "customer_id": request.customer_id,
                "transaction_id": request.transaction_id,
                "ticket_text": request.ticket_text,
                "requested_amount": request.requested_amount,
                "trace_id": trace_id,
                "thread_id": thread_id,
                "completed": False,
            }
            yield from self._run(initial_state, config, case_id, trace_id)

    def resume(
        self,
        request: engine_pb2.ResumeCaseRequest,
        metadata: dict[str, str],
        client_active: Callable[[], bool] = _always_active,
    ) -> Iterator[engine_pb2.EngineEvent]:
        tenant_id = _tenant_from(metadata)
        if not tenant_id:
            raise PermissionError("tenant_id metadata is required for Resume")

        case_id = request.case_id
        thread_id = make_thread_id(tenant_id, case_id)
        config = {"configurable": {"thread_id": thread_id}}
        trace_id = request.trace_id or metadata.get("trace_id", "")

        with self._case_lock(thread_id, client_active) as acquired:
            if not acquired:
                logger.info("client_left_while_waiting", case_id=case_id)
                return
            snapshot = self._graph.get_state(config)
            if not snapshot.values:
                raise KeyError("No workflow checkpoint found for this case")

            existing: ResolutionState = snapshot.values
            if existing.get("tenant_id") != tenant_id:
                raise PermissionError("Cross-tenant resume rejected")

            # Duplicate resume / already completed -> idempotent return without re-running EXECUTION
            if existing.get("completed") and not snapshot.next:
                logger.info("resume_idempotent_duplicate", case_id=case_id)
                yield self._build_final_decision_event(case_id, 1, trace_id, existing)
                return

            # Validate before the graph sees the value: LangGraph stores a resume value first and
            # would replay a rejected one in place of every later review.
            payload = {
                "tenant_id": tenant_id,
                "case_id": case_id,
                "decision": request.decision,
                "reviewer": request.reviewer,
                "approved_amount": request.approved_amount,
                "comment": request.comment,
                "decision_version": metadata.get("decision_version", ""),
            }
            decision, approved = validate_review(existing, payload)

            if _stopped_at_execution(snapshot) and existing.get("human_decision") == "APPROVED":
                if decision != "APPROVED" or approved != Decimal(existing["human_approved_amount"]):
                    raise ValueError("This case was already approved with a different decision or amount")
                yield from self._retry_execution(existing, config, case_id, trace_id)
                return

            if snapshot.next != ("HUMAN_REVIEW",):
                raise ValueError(f"Workflow is not paused for human review (failed_node={existing.get('failed_node')})")

            # A new checkpoint drops any resume value left by an attempt that crashed.
            self._graph.update_state(config, {}, as_node="ENFORCEMENT")
            yield from self._run(Command(resume=payload), config, case_id, trace_id)
