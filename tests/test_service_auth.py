"""Spring and the engine authenticate each other with a shared service token."""

from __future__ import annotations

from concurrent import futures

import grpc
import pytest
from pydantic import SecretStr

from resolvos_engine.callback.client import GrpcBackendCallbackClient
from resolvos_engine.config import EngineSettings, get_settings
from resolvos_engine.proto.resolvos.engine.v1 import callback_pb2, callback_pb2_grpc, engine_pb2, engine_pb2_grpc
from resolvos_engine.server.auth import TOKEN_METADATA_KEY, ServiceAuthError, require_service_token
from resolvos_engine.server.grpc_server import ResolutionEngineServicer, build_grpc_server
from resolvos_engine.server.main import main
from tests.conftest import TEST_SERVICE_TOKEN

WRONG = "w" * 40


@pytest.fixture
def engine_stub():
    handled = []

    def handler(request, meta, **_):
        handled.append(meta)
        yield engine_pb2.EngineEvent(case_id=request.case_id, seq=1)

    settings = EngineSettings(GRPC_HOST="127.0.0.1", GRPC_PORT=0, SERVICE_AUTH_TOKEN=TEST_SERVICE_TOKEN)
    server, port = build_grpc_server(settings, ResolutionEngineServicer(handler, handler))
    server.start()
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        yield engine_pb2_grpc.ResolutionEngineStub(channel), handled
    server.stop(0).wait()


REQUESTS = {
    "Resolve": engine_pb2.ResolveCaseRequest(tenant_id="t", case_id="c"),
    "Resume": engine_pb2.ResumeCaseRequest(case_id="c", decision="REJECTED"),
}


@pytest.mark.parametrize("rpc", REQUESTS)
@pytest.mark.parametrize(
    "metadata",
    [
        [],
        [(TOKEN_METADATA_KEY, "")],
        [(TOKEN_METADATA_KEY, WRONG)],
        [(TOKEN_METADATA_KEY, TEST_SERVICE_TOKEN[:-1])],
        [(TOKEN_METADATA_KEY, WRONG), (TOKEN_METADATA_KEY, TEST_SERVICE_TOKEN)],
    ],
    ids=["missing", "empty", "wrong", "prefix", "ambiguous"],
)
def test_engine_rejects_bad_tokens_before_any_work(engine_stub, rpc, metadata):
    stub, handled = engine_stub
    with pytest.raises(grpc.RpcError) as info:
        list(getattr(stub, rpc)(REQUESTS[rpc], metadata=metadata))
    assert info.value.code() == grpc.StatusCode.UNAUTHENTICATED
    assert TEST_SERVICE_TOKEN not in info.value.details()
    assert handled == []


@pytest.mark.parametrize("rpc", REQUESTS)
def test_engine_accepts_the_correct_token_and_drops_it(engine_stub, rpc):
    stub, handled = engine_stub
    assert len(list(getattr(stub, rpc)(REQUESTS[rpc], metadata=[(TOKEN_METADATA_KEY, TEST_SERVICE_TOKEN)]))) == 1
    assert TOKEN_METADATA_KEY not in handled[0]


def test_every_callback_carries_the_token():
    seen = []

    class Spring(callback_pb2_grpc.BackendCallbackServicer):
        pass

    def record(name, response):
        def method(self, request, context):
            seen.append((name, dict(context.invocation_metadata()).get(TOKEN_METADATA_KEY)))
            return response

        setattr(Spring, name, method)

    record("GetCaseContext", callback_pb2.GetCaseContextResponse(transaction_amount="1.00"))
    record("ValidateCase", callback_pb2.ValidateCaseResponse())
    record("SearchPolicyChunks", callback_pb2.SearchPolicyChunksResponse())
    record("EnforceDecision", callback_pb2.EnforceDecisionResponse())
    record("ExecuteRefund", callback_pb2.ExecuteRefundResponse())
    server = grpc.server(futures.ThreadPoolExecutor(2))
    callback_pb2_grpc.add_BackendCallbackServicer_to_server(Spring(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    client = GrpcBackendCallbackClient(f"127.0.0.1:{port}", service_token=TEST_SERVICE_TOKEN)
    try:
        client.get_case_context("t", "c", "x")
        client.validate_case("t", "c", "1.00", "txn", "cust", "x")
        client.search_policy_chunks("t", "q", 4, "x")
        client.enforce_decision("t", "c", "REJECT", "1.00", 0.5, "LOW", "x")
        client.execute_refund("t", "c", "1.00", "refund:c", "x")
    finally:
        client.close()
        server.stop(0).wait()
    rpcs = [m.name for m in callback_pb2.DESCRIPTOR.services_by_name["BackendCallback"].methods]
    assert seen == [(name, TEST_SERVICE_TOKEN) for name in rpcs]


BAD_TOKENS = ["", "   ", "x" * 31, " " * 10 + "x" * 31, "x" * 20 + " " + "x" * 20, "é" * 40]


@pytest.mark.parametrize("token", BAD_TOKENS)
def test_unusable_tokens_are_refused(token):
    with pytest.raises(ServiceAuthError):
        require_service_token(SecretStr(token))
    settings = EngineSettings(GRPC_HOST="127.0.0.1", GRPC_PORT=0, SERVICE_AUTH_TOKEN=token)
    with pytest.raises(ServiceAuthError):
        build_grpc_server(settings, ResolutionEngineServicer())


@pytest.mark.parametrize("token", ["", "too-short"])
def test_entrypoint_refuses_to_start_without_a_valid_token(token, monkeypatch, capsys):
    monkeypatch.setenv("SERVICE_AUTH_TOKEN", token)
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    get_settings.cache_clear()
    try:
        assert main() == 2
    finally:
        get_settings.cache_clear()
    out = capsys.readouterr().out
    assert "SERVICE_AUTH_TOKEN" in out
    assert not token or token not in out


def test_token_is_hidden_in_settings_and_host_defaults_to_loopback(monkeypatch):
    monkeypatch.delenv("GRPC_HOST", raising=False)
    settings = EngineSettings(SERVICE_AUTH_TOKEN=TEST_SERVICE_TOKEN)
    assert TEST_SERVICE_TOKEN not in repr(settings)
    assert settings.grpc_host == "127.0.0.1"
