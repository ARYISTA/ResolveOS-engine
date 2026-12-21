"""Minimal protobuf & gRPC server bootstrap tests."""

from __future__ import annotations

import grpc
import pytest
from langgraph.checkpoint.memory import MemorySaver

import resolvos_engine.server.main as engine_main
from resolvos_engine.config import EngineSettings, get_settings
from resolvos_engine.proto.resolvos.engine.v1 import engine_pb2, engine_pb2_grpc
from resolvos_engine.server.grpc_server import ResolutionEngineServicer, build_grpc_server
from tests.conftest import TEST_SERVICE_TOKEN, authenticated_channel


def test_minimal_grpc_server_streams_events_and_validates_inputs():
    def fake_resolve(req: engine_pb2.ResolveCaseRequest, meta: dict[str, str], **_):
        assert meta.get("trace_id") == req.trace_id
        yield engine_pb2.EngineEvent(
            case_id=req.case_id,
            seq=1,
            trace_id=req.trace_id,
            node_started=engine_pb2.NodeStartedEvent(node="INTAKE", ts="2026-12-07T00:00:00Z"),
        )

    settings = EngineSettings(GRPC_HOST="127.0.0.1", GRPC_PORT=0, SERVICE_AUTH_TOKEN=TEST_SERVICE_TOKEN)
    servicer = ResolutionEngineServicer(resolve_handler=fake_resolve)
    server, port = build_grpc_server(settings, servicer)
    server.start()
    try:
        with authenticated_channel(port) as channel:
            stub = engine_pb2_grpc.ResolutionEngineStub(channel)
            events = list(
                stub.Resolve(
                    engine_pb2.ResolveCaseRequest(
                        tenant_id="tenant-1",
                        case_id="case-1",
                        customer_id="cust-1",
                        transaction_id="txn-1",
                        ticket_text="Need refund",
                        requested_amount="100.00",
                        trace_id="trc-123",
                    ),
                    metadata=[("trace_id", "trc-123")],
                )
            )
            assert len(events) == 1
            assert events[0].WhichOneof("event") == "node_started"
            assert events[0].node_started.node == "INTAKE"

            with pytest.raises(grpc.RpcError) as exc_info:
                list(
                    stub.Resolve(
                        engine_pb2.ResolveCaseRequest(tenant_id="", case_id="")
                    )
                )
            assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    finally:
        server.stop(grace=1)


def test_shutdown_lets_running_cases_finish_before_closing_the_checkpoint_db(monkeypatch):
    order: list[str] = []

    class Stopped:
        def wait(self, timeout=None):
            order.append("cases finished")

    class FakeServer:
        def start(self):
            pass

        def stop(self, grace):
            return Stopped()

    class FakeConnection:
        def close(self):
            order.append("database closed")

    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("SERVICE_AUTH_TOKEN", TEST_SERVICE_TOKEN)
    monkeypatch.setattr(engine_main, "build_grpc_server", lambda settings, servicer: (FakeServer(), 1))
    monkeypatch.setattr(engine_main, "build_checkpointer", lambda settings: (MemorySaver(), FakeConnection()))
    # Deliver the stop signal as soon as the handler is registered.
    monkeypatch.setattr(engine_main.signal, "signal", lambda signum, handler: handler(signum, None))
    get_settings.cache_clear()
    try:
        assert engine_main.main() == 0
    finally:
        get_settings.cache_clear()
    assert order == ["cases finished", "database closed"]
