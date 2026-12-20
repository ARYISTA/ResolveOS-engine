"""Tests for durable SQLite checkpointing, HITL pause/resume, and safety bindings."""

from __future__ import annotations

import pathlib

import pytest

from resolvos_engine.config import EngineSettings
from resolvos_engine.proto.resolvos.engine.v1 import engine_pb2
from resolvos_engine.workflow.checkpointer import build_checkpointer
from resolvos_engine.workflow.graph import build_resolution_graph
from resolvos_engine.workflow.nodes import WorkflowNodes
from resolvos_engine.workflow.runner import WorkflowRunner
from tests.conftest import FakeBackendCallbackClient, SpyMockLLMClient


def _make_runner(db_path: pathlib.Path, cb: FakeBackendCallbackClient, llm: SpyMockLLMClient):
    settings = EngineSettings(
        CHECKPOINT_BACKEND="sqlite",
        CHECKPOINT_SQLITE_PATH=str(db_path),
        LLM_PROVIDER="mock",
    )
    cp, conn = build_checkpointer(settings)
    nodes = WorkflowNodes(callback_client=cb, llm_client=llm, top_k=4)
    graph = build_resolution_graph(nodes=nodes, checkpointer=cp)
    return WorkflowRunner(graph=graph), graph, conn


def test_durable_checkpoint_survives_restart_and_avoids_duplicate_llm_or_refund(tmp_path: pathlib.Path):
    db_path = tmp_path / "cp.db"
    cb = FakeBackendCallbackClient(
        transaction_amount="42000.00",
        verdict="ESCALATE",
        pep_reason="Amount exceeds HITL trigger threshold",
    )
    llm1 = SpyMockLLMClient(EngineSettings(LLM_PROVIDER="mock"))
    runner1, _, conn1 = _make_runner(db_path, cb, llm1)

    req = engine_pb2.ResolveCaseRequest(
        tenant_id="tenant-a",
        case_id="case-hitl-1",
        customer_id="cust-1",
        transaction_id="txn-1",
        ticket_text="Unauthorized card debit of 42000",
        requested_amount="42000.00",
        trace_id="trc-hitl-1",
    )
    events1 = list(runner1.resolve(req, {"trace_id": "trc-hitl-1"}))
    assert events1[-1].WhichOneof("event") == "hitl_required"
    assert llm1.intake_calls == 1
    assert llm1.decision_calls == 1
    assert llm1.risk_calls == 1
    assert len(cb.refund_executions) == 0
    conn1.close()

    # Simulate process restart with a brand new graph & runner on same SQLite checkpoint DB
    llm2 = SpyMockLLMClient(EngineSettings(LLM_PROVIDER="mock"))
    runner2, _, conn2 = _make_runner(db_path, cb, llm2)
    try:
        resume_req = engine_pb2.ResumeCaseRequest(
            case_id="case-hitl-1",
            trace_id="trc-hitl-1",
            reviewer="Compliance Reviewer",
            decision="APPROVED",
            approved_amount="25000.00",
            comment="Approved up to policy cap",
        )
        events2 = list(runner2.resume(resume_req, {"tenant_id": "tenant-a", "trace_id": "trc-hitl-1"}))

        # No repeated LLM calls on resume!
        assert llm2.intake_calls == 0
        assert llm2.decision_calls == 0
        assert llm2.risk_calls == 0

        node_completed = [e.node_completed.node for e in events2 if e.WhichOneof("event") == "node_completed"]
        assert node_completed == ["HUMAN_REVIEW", "EXECUTION"]
        assert events2[-1].WhichOneof("event") == "final_decision"
        assert events2[-1].final_decision.recommended_amount == "25000.00"
        assert len(cb.refund_executions) == 1

        # Duplicate resume must NOT execute refund a second time
        dup_events = list(runner2.resume(resume_req, {"tenant_id": "tenant-a", "trace_id": "trc-hitl-1"}))
        assert len(cb.refund_executions) == 1
        assert dup_events[-1].WhichOneof("event") == "final_decision"
    finally:
        conn2.close()


def test_cross_tenant_and_stale_decision_version_rejected_on_resume(tmp_path: pathlib.Path):
    db_path = tmp_path / "cp_sec.db"
    cb = FakeBackendCallbackClient(transaction_amount="42000.00", verdict="ESCALATE")
    llm = SpyMockLLMClient(EngineSettings(LLM_PROVIDER="mock"))
    runner, graph, conn = _make_runner(db_path, cb, llm)
    try:
        list(
            runner.resolve(
                engine_pb2.ResolveCaseRequest(
                    tenant_id="tenant-a",
                    case_id="case-hitl-2",
                    customer_id="cust-1",
                    transaction_id="txn-1",
                    ticket_text="Unauthorized debit",
                    requested_amount="42000.00",
                    trace_id="trc-2",
                ),
                {},
            )
        )

        # Cross-tenant resume attempt (tenant-b tries to resume tenant-a's case)
        with pytest.raises(KeyError):
            list(
                runner.resume(
                    engine_pb2.ResumeCaseRequest(
                        case_id="case-hitl-2",
                        trace_id="trc-2",
                        reviewer="Attacker",
                        decision="APPROVED",
                        approved_amount="25000.00",
                    ),
                    {"tenant_id": "tenant-b"},
                )
            )

        # Mutate decision after interrupt (simulated tampering) -> stale approval must be rejected
        with pytest.raises(PermissionError, match="stale decision_version"):
            list(
                runner.resume(
                    engine_pb2.ResumeCaseRequest(
                        case_id="case-hitl-2",
                        trace_id="trc-2",
                        reviewer="Reviewer",
                        decision="APPROVED",
                        approved_amount="25000.00",
                    ),
                    {"tenant_id": "tenant-a", "decision_version": "tampered-version"},
                )
            )
        assert len(cb.refund_executions) == 0

        # Also test direct decision state mutation after escalation
        config = {"configurable": {"thread_id": "tenant-a:case-hitl-2"}}
        graph.update_state(config, {"recommended_amount": "99999.00"})
        with pytest.raises(PermissionError, match="Decision mutated"):
            list(
                runner.resume(
                    engine_pb2.ResumeCaseRequest(
                        case_id="case-hitl-2",
                        trace_id="trc-2",
                        reviewer="Reviewer",
                        decision="APPROVED",
                        approved_amount="25000.00",
                    ),
                    {"tenant_id": "tenant-a"},
                )
            )
        assert len(cb.refund_executions) == 0
    finally:
        conn.close()


def test_human_rejection_skips_execution_and_completes_deny(tmp_path: pathlib.Path):
    db_path = tmp_path / "cp_rej.db"
    cb = FakeBackendCallbackClient(transaction_amount="42000.00", verdict="ESCALATE")
    llm = SpyMockLLMClient(EngineSettings(LLM_PROVIDER="mock"))
    runner, _, conn = _make_runner(db_path, cb, llm)
    try:
        list(
            runner.resolve(
                engine_pb2.ResolveCaseRequest(
                    tenant_id="tenant-a",
                    case_id="case-rej-1",
                    customer_id="cust-1",
                    transaction_id="txn-1",
                    ticket_text="High risk claim",
                    requested_amount="42000.00",
                    trace_id="trc-r1",
                ),
                {},
            )
        )

        events = list(
            runner.resume(
                engine_pb2.ResumeCaseRequest(
                    case_id="case-rej-1",
                    trace_id="trc-r1",
                    reviewer="Compliance Reviewer",
                    decision="REJECTED",
                    comment="Insufficient supporting documentation provided.",
                ),
                {"tenant_id": "tenant-a"},
            )
        )
        completed_nodes = [e.node_completed.node for e in events if e.WhichOneof("event") == "node_completed"]
        assert completed_nodes == ["HUMAN_REVIEW"]
        assert events[-1].final_decision.decision == "REJECT"
        assert events[-1].final_decision.recommended_action == "DENY"
        assert len(cb.refund_executions) == 0
    finally:
        conn.close()


def test_every_checkpoint_commit_is_synced_to_disk(tmp_path: pathlib.Path):
    """In WAL mode synchronous=NORMAL can lose the last commits (a paused review) on power loss."""
    _, conn = build_checkpointer(EngineSettings(CHECKPOINT_SQLITE_PATH=str(tmp_path / "cp.db")))
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2  # FULL
    finally:
        conn.close()
