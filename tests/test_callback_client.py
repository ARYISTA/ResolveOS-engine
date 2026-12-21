"""Retry, deadline and error behaviour of the Spring callback client against a real gRPC server."""

from __future__ import annotations

from concurrent import futures

import grpc
import pytest

from resolvos_engine.callback.client import BackendCallbackError, GrpcBackendCallbackClient
from resolvos_engine.config import EngineSettings
from resolvos_engine.llm.client import MockLLMClient
from resolvos_engine.proto.resolvos.engine.v1 import callback_pb2, callback_pb2_grpc
from resolvos_engine.workflow.nodes import WorkflowNodes
from tests.conftest import TEST_SERVICE_TOKEN


class FlakySpring(callback_pb2_grpc.BackendCallbackServicer):
    def __init__(self, codes: list[grpc.StatusCode]) -> None:
        self.codes = codes
        self.requests: list = []
        self.deadlines: list[float | None] = []

    def ExecuteRefund(self, request, context):
        self.requests.append(request)
        self.deadlines.append(context.time_remaining())
        if self.codes:
            context.abort(self.codes.pop(0), "addresses 10.0.0.1")
        return callback_pb2.ExecuteRefundResponse(refund_id="r", status="SUCCESS", gateway_ref="GW")

    def GetCaseContext(self, request, context):
        return callback_pb2.GetCaseContextResponse(customer_id="c")  # no transaction_amount


@pytest.fixture
def spring(monkeypatch):
    monkeypatch.setattr("resolvos_engine.callback.client.time.sleep", lambda s: None)
    started = []

    def start(codes):
        servicer = FlakySpring(codes)
        server = grpc.server(futures.ThreadPoolExecutor(2))
        callback_pb2_grpc.add_BackendCallbackServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        client = GrpcBackendCallbackClient(f"127.0.0.1:{port}", service_token=TEST_SERVICE_TOKEN, timeout_seconds=5, max_retries=2)
        started.append((server, client))
        return servicer, client

    yield start
    for server, client in started:
        client.close()
        server.stop(0).wait()


def _refund(client):
    return client.execute_refund(
        tenant_id="t", case_id="c", amount="10.00", idempotency_key="refund:c", trace_id="x"
    )


@pytest.mark.parametrize("code", [grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED])
def test_refund_with_unknown_outcome_is_repeated_identically(spring, code):
    servicer, client = spring([code, code])
    assert _refund(client).status == "SUCCESS"
    assert len(servicer.requests) == 3
    assert len({r.SerializeToString() for r in servicer.requests}) == 1
    assert servicer.deadlines == pytest.approx([5, 5, 5], abs=1)


@pytest.mark.parametrize(
    "code",
    [
        grpc.StatusCode.UNAUTHENTICATED, grpc.StatusCode.FAILED_PRECONDITION,
        grpc.StatusCode.INVALID_ARGUMENT, grpc.StatusCode.INTERNAL,
    ],
)
def test_definite_answers_are_not_retried(spring, code):
    servicer, client = spring([code])
    with pytest.raises(BackendCallbackError) as info:
        _refund(client)
    assert info.value.code == code
    assert len(servicer.requests) == 1


def test_exhausted_refund_retries_report_an_unknown_outcome(spring):
    _, client = spring([grpc.StatusCode.UNAVAILABLE] * 3)
    nodes = WorkflowNodes(client, MockLLMClient(EngineSettings(LLM_PROVIDER="mock")))
    out = nodes.execution(
        {"tenant_id": "t", "case_id": "c", "trace_id": "x", "decision": "APPROVE_REFUND",
         "pep_verdict": "ALLOW", "enforced_amount": "10.00"}
    )
    assert out["refund_status"] == "UNKNOWN"
    assert "may have been paid" in out["error"]
    assert "10.0.0.1" not in out["error"]


def test_missing_transaction_amount_is_an_error_not_zero(spring):
    _, client = spring([])
    with pytest.raises(BackendCallbackError, match="transaction_amount"):
        client.get_case_context("t", "c", "x")
