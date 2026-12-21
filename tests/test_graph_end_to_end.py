"""End-to-end Python gRPC server + GrpcBackendCallbackClient tests."""

from __future__ import annotations

from concurrent import futures

import grpc

from resolvos_engine.callback.client import GrpcBackendCallbackClient
from resolvos_engine.config import EngineSettings
from resolvos_engine.llm.client import MockLLMClient
from resolvos_engine.proto.resolvos.engine.v1 import (
    callback_pb2,
    callback_pb2_grpc,
    engine_pb2,
    engine_pb2_grpc,
)
from resolvos_engine.server.grpc_server import ResolutionEngineServicer, build_grpc_server
from resolvos_engine.workflow.checkpointer import build_checkpointer
from resolvos_engine.workflow.graph import build_resolution_graph
from resolvos_engine.workflow.nodes import WorkflowNodes
from resolvos_engine.workflow.runner import WorkflowRunner
from tests.conftest import TEST_SERVICE_TOKEN, authenticated_channel


class _TestBackendCallbackServicer(callback_pb2_grpc.BackendCallbackServicer):
    def __init__(self, *, verdict: str = "ALLOW", chunks_count: int = 1, refund_fail: bool = False) -> None:
        self.verdict = verdict
        self.chunks_count = chunks_count
        self.refund_fail = refund_fail
        self.refund_calls = 0

    def GetCaseContext(self, request, context):
        return callback_pb2.GetCaseContextResponse(
            customer_id="cust-1",
            customer_name="Arjun Sharma",
            customer_tier="Premium",
            customer_dispute_count=1,
            transaction_id="txn-1",
            transaction_amount="2500.00",
            transaction_status="Failed",
            merchant="ShopMart",
            occurred_at="2026-12-05T10:00:00Z",
        )

    def ValidateCase(self, request, context):
        return callback_pb2.ValidateCaseResponse(
            valid=True,
            checks=[callback_pb2.ValidationCheck(rule="CUSTOMER_EXISTS", passed=True, reason="OK")],
            message="Validation Agent: all 5 core integrity checks passed",
        )

    def SearchPolicyChunks(self, request, context):
        chunks = [
            engine_pb2.PolicyReference(
                policy_id="pol-1",
                version=1,
                document_name="Meridian Refund Policy",
                section="4.2",
                page_number=2,
                chunk_id="chk-1",
                excerpt="Failed UPI debits are reversed within T+1 days.",
                similarity_score=0.92,
            )
        ][: self.chunks_count]
        return callback_pb2.SearchPolicyChunksResponse(chunks=chunks)

    def EnforceDecision(self, request, context):
        return callback_pb2.EnforceDecisionResponse(
            verdict=self.verdict,
            checks=[callback_pb2.EnforcementRuleCheck(rule="SCHEMA_VALID", passed=True, reason="OK")],
            reason="Evaluated by Spring PEP",
        )

    def ExecuteRefund(self, request, context):
        self.refund_calls += 1
        if self.refund_fail:
            return callback_pb2.ExecuteRefundResponse(
                refund_id="",
                status="FAILED",
                gateway_ref="",
                error="Mock payment gateway declined transaction",
            )
        return callback_pb2.ExecuteRefundResponse(
            refund_id="ref-100",
            status="SUCCESS",
            gateway_ref="GW-OK-100",
            error="",
        )


def _start_stack(cb_servicer: _TestBackendCallbackServicer):
    cb_server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    callback_pb2_grpc.add_BackendCallbackServicer_to_server(cb_servicer, cb_server)
    cb_port = cb_server.add_insecure_port("127.0.0.1:0")
    cb_server.start()

    settings = EngineSettings(
        GRPC_HOST="127.0.0.1",
        GRPC_PORT=0,
        SERVICE_AUTH_TOKEN=TEST_SERVICE_TOKEN,
        BACKEND_CALLBACK_TARGET=f"127.0.0.1:{cb_port}",
        LLM_PROVIDER="mock",
        CHECKPOINT_BACKEND="memory",
    )
    cb_client = GrpcBackendCallbackClient(settings.backend_callback_target, service_token=TEST_SERVICE_TOKEN, timeout_seconds=5.0)
    llm_client = MockLLMClient(settings)
    cp, _ = build_checkpointer(settings)
    nodes = WorkflowNodes(callback_client=cb_client, llm_client=llm_client, top_k=4)
    graph = build_resolution_graph(nodes=nodes, checkpointer=cp)
    runner = WorkflowRunner(graph=graph)
    eng_server, eng_port = build_grpc_server(
        settings,
        ResolutionEngineServicer(resolve_handler=runner.resolve, resume_handler=runner.resume),
    )
    eng_server.start()
    return cb_server, eng_server, cb_client, eng_port


def test_grpc_end_to_end_allow_flow():
    cb_servicer = _TestBackendCallbackServicer(verdict="ALLOW")
    cb_server, eng_server, cb_client, eng_port = _start_stack(cb_servicer)
    try:
        with authenticated_channel(eng_port) as ch:
            stub = engine_pb2_grpc.ResolutionEngineStub(ch)
            events = list(
                stub.Resolve(
                    engine_pb2.ResolveCaseRequest(
                        tenant_id="tenant-1",
                        case_id="case-allow-1",
                        customer_id="cust-1",
                        transaction_id="txn-1",
                        ticket_text="Failed UPI debit of 2500",
                        requested_amount="2500.00",
                        trace_id="trc-allow",
                    )
                )
            )
            completed = [e.node_completed.node for e in events if e.WhichOneof("event") == "node_completed"]
            assert completed == [
                "INTAKE",
                "VALIDATION",
                "POLICY_RETRIEVAL",
                "DECISION",
                "RISK",
                "ENFORCEMENT",
                "EXECUTION",
            ]
            assert events[-1].WhichOneof("event") == "final_decision"
            assert events[-1].final_decision.recommended_action == "ALLOW"
            assert cb_servicer.refund_calls == 1
    finally:
        cb_client.close()
        eng_server.stop(grace=1)
        cb_server.stop(grace=1)


def test_grpc_insufficient_evidence_and_deny_flow():
    cb_servicer = _TestBackendCallbackServicer(verdict="DENY", chunks_count=0)
    cb_server, eng_server, cb_client, eng_port = _start_stack(cb_servicer)
    try:
        with authenticated_channel(eng_port) as ch:
            stub = engine_pb2_grpc.ResolutionEngineStub(ch)
            events = list(
                stub.Resolve(
                    engine_pb2.ResolveCaseRequest(
                        tenant_id="tenant-1",
                        case_id="case-deny-1",
                        customer_id="cust-1",
                        transaction_id="txn-1",
                        ticket_text="Refund please",
                        requested_amount="2500.00",
                        trace_id="trc-deny",
                    )
                )
            )
            completed = [e.node_completed.node for e in events if e.WhichOneof("event") == "node_completed"]
            assert "EXECUTION" not in completed
            assert events[-1].WhichOneof("event") == "final_decision"
            assert events[-1].final_decision.recommended_action == "DENY"
            assert cb_servicer.refund_calls == 0
    finally:
        cb_client.close()
        eng_server.stop(grace=1)
        cb_server.stop(grace=1)


def test_grpc_decision_model_failure_emits_node_failed_and_stops():
    cb_servicer = _TestBackendCallbackServicer(verdict="ALLOW")
    cb_server, eng_server, cb_client, eng_port = _start_stack(cb_servicer)
    try:
        with authenticated_channel(eng_port) as ch:
            stub = engine_pb2_grpc.ResolutionEngineStub(ch)
            events = list(
                stub.Resolve(
                    engine_pb2.ResolveCaseRequest(
                        tenant_id="tenant-1",
                        case_id="case-fail-dec",
                        customer_id="cust-1",
                        transaction_id="txn-1",
                        ticket_text="Test failNode:DECISION",
                        requested_amount="2500.00",
                        trace_id="trc-fail",
                    )
                )
            )
            failed = [e.node_failed for e in events if e.WhichOneof("event") == "node_failed"]
            assert len(failed) == 1
            assert failed[0].node == "DECISION"
            assert cb_servicer.refund_calls == 0
    finally:
        cb_client.close()
        eng_server.stop(grace=1)
        cb_server.stop(grace=1)


def test_grpc_execution_failure_emits_node_failed():
    cb_servicer = _TestBackendCallbackServicer(verdict="ALLOW", refund_fail=True)
    cb_server, eng_server, cb_client, eng_port = _start_stack(cb_servicer)
    try:
        with authenticated_channel(eng_port) as ch:
            stub = engine_pb2_grpc.ResolutionEngineStub(ch)
            events = list(
                stub.Resolve(
                    engine_pb2.ResolveCaseRequest(
                        tenant_id="tenant-1",
                        case_id="case-fail-exec",
                        customer_id="cust-1",
                        transaction_id="txn-1",
                        ticket_text="Valid dispute",
                        requested_amount="2500.00",
                        trace_id="trc-exec-fail",
                    )
                )
            )
            failed = [e.node_failed for e in events if e.WhichOneof("event") == "node_failed"]
            assert len(failed) == 1
            assert failed[0].node == "EXECUTION"
            assert "declined" in failed[0].error
    finally:
        cb_client.close()
        eng_server.stop(grace=1)
        cb_server.stop(grace=1)
