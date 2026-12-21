"""Resume/Resolve must be safe to repeat, reorder, abandon or send for the wrong tenant."""

from __future__ import annotations

import threading
import time
from concurrent import futures

import grpc
import pytest

from resolvos_engine.callback.client import ExecuteRefundData
from resolvos_engine.config import EngineSettings
from resolvos_engine.proto.resolvos.engine.v1 import engine_pb2, engine_pb2_grpc
from resolvos_engine.server.grpc_server import ResolutionEngineServicer
from resolvos_engine.workflow.checkpointer import build_checkpointer
from resolvos_engine.workflow.graph import build_resolution_graph
from resolvos_engine.workflow.nodes import WorkflowNodes
from resolvos_engine.workflow.runner import WorkflowRunner
from resolvos_engine.workflow.state import make_thread_id
from tests.conftest import FakeBackendCallbackClient, SpyMockLLMClient

TENANT = {"tenant_id": "tenant-a", "trace_id": "trc"}


class Engine:
    def __init__(self, cb: FakeBackendCallbackClient, tmp_path) -> None:
        settings = EngineSettings(
            LLM_PROVIDER="mock", CHECKPOINT_BACKEND="sqlite", CHECKPOINT_SQLITE_PATH=str(tmp_path / "cp.db")
        )
        self.cb = cb
        self.llm = SpyMockLLMClient(settings)
        saver, self.conn = build_checkpointer(settings)
        self.graph = build_resolution_graph(WorkflowNodes(cb, self.llm), checkpointer=saver)
        self.runner = WorkflowRunner(self.graph)

    def resolve(self, meta=TENANT, case_id="case-1", **kw):
        return self.runner.resolve(
            engine_pb2.ResolveCaseRequest(
                tenant_id="tenant-a", case_id=case_id, customer_id="cust-1", transaction_id="txn-1",
                ticket_text="Unauthorized debit", requested_amount="2500.00", trace_id="trc",
            ),
            meta,
            **kw,
        )

    def resume(self, decision="APPROVED", amount="1000.00", meta=TENANT):
        return self.runner.resume(
            engine_pb2.ResumeCaseRequest(
                case_id="case-1", trace_id="trc", reviewer="R", decision=decision, approved_amount=amount
            ),
            meta,
        )


@pytest.fixture
def engine(tmp_path):
    eng = Engine(FakeBackendCallbackClient(verdict="ESCALATE"), tmp_path)
    yield eng
    eng.conn.close()


def kinds(events) -> list[str]:
    return [e.WhichOneof("event") for e in events]


@pytest.mark.parametrize(
    ("decision", "amount"),
    [
        ("MAYBE", "10.00"), ("APPROVED", ""), ("APPROVED", "0"), ("APPROVED", "-5"),
        ("APPROVED", "NaN"), ("APPROVED", "10.005"), ("APPROVED", "2500.01"),
    ],
)
def test_invalid_review_is_refused_and_does_not_poison_the_next_one(engine, decision, amount):
    list(engine.resolve())
    with pytest.raises(ValueError):
        list(engine.resume(decision, amount))
    assert engine.cb.refund_executions == []

    events = list(engine.resume("REJECTED", ""))
    assert events[-1].final_decision.recommended_action == "DENY"
    assert engine.cb.refund_executions == []


def test_java_scientific_notation_amount_is_executed_as_plain_string(engine):
    list(engine.resolve())
    list(engine.resume(amount="1E+3"))
    assert [r["amount"] for r in engine.cb.refund_executions] == ["1000.00"]


def test_crashed_attempt_does_not_replace_the_next_review(engine, monkeypatch):
    """A resume value stored before a crash must not be used for a later, different decision."""
    import resolvos_engine.workflow.nodes as nodes_module

    list(engine.resolve())
    with monkeypatch.context() as patch:
        patch.setattr(nodes_module, "compute_decision_version", lambda **kw: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            from langgraph.types import Command

            engine.graph.invoke(
                Command(resume={"case_id": "case-1", "decision": "APPROVED", "approved_amount": "1000.00"}),
                {"configurable": {"thread_id": "tenant-a:case-1"}},
            )
    events = list(engine.resume("REJECTED", ""))
    assert events[-1].final_decision.recommended_action == "DENY"
    assert engine.cb.refund_executions == []


def test_resume_before_escalation_is_refused(engine):
    """An approval must not be consumed by a decision the reviewer never saw."""
    # An engine restart left this run between VALIDATION and POLICY_RETRIEVAL.
    engine.graph.update_state(
        {"configurable": {"thread_id": "tenant-a:case-1"}},
        {"tenant_id": "tenant-a", "case_id": "case-1", "trace_id": "trc", "ticket_text": "x",
         "requested_amount": "2500.00", "transaction_amount": "2500.00", "validation_valid": True},
        as_node="VALIDATION",
    )
    with pytest.raises(ValueError, match="not paused"):
        list(engine.resume())
    assert engine.cb.refund_executions == []


def test_duplicate_resolve_while_paused_replays_the_escalation(engine):
    first = list(engine.resolve())
    again = list(engine.resolve())
    assert kinds(again) == ["hitl_required"]
    assert again[0].hitl_required == first[-1].hitl_required
    assert engine.llm.decision_calls == 1


def _fail_refund(engine, error="Outcome unknown"):
    engine.cb.refund_status, engine.cb.refund_error = "FAILED", error


def test_failed_execution_retries_only_the_same_approval(engine):
    list(engine.resolve())
    _fail_refund(engine)
    assert kinds(engine.resume())[-1] == "node_failed"

    for decision, amount in (("REJECTED", ""), ("APPROVED", "999.00")):
        with pytest.raises(ValueError, match="already"):
            list(engine.resume(decision, amount))
    assert len(engine.cb.refund_executions) == 1

    engine.cb.refund_status = "SUCCESS"
    assert kinds(engine.resume())[-1] == "final_decision"
    assert [r["amount"] for r in engine.cb.refund_executions] == ["1000.00", "1000.00"]


def test_resolve_after_failed_execution_retries_the_same_amount_without_the_model(tmp_path):
    eng = Engine(FakeBackendCallbackClient(verdict="ALLOW", refund_status="FAILED"), tmp_path)
    try:
        assert kinds(eng.resolve())[-1] == "node_failed"
        eng.cb.refund_status = "SUCCESS"
        events = list(eng.resolve())
        assert events[-1].final_decision.recommended_action == "ALLOW"
        assert [r["amount"] for r in eng.cb.refund_executions] == ["2500.00", "2500.00"]
        assert eng.llm.decision_calls == 1
    finally:
        eng.conn.close()


def test_fresh_resolve_forgets_the_previous_run(engine):
    config = {"configurable": {"thread_id": "tenant-a:case-1"}}
    engine.graph.update_state(
        config,
        {"tenant_id": "tenant-a", "case_id": "case-1", "failed_node": "DECISION",
         "human_decision": "APPROVED", "human_approved_amount": "9.00"},
        as_node="DECISION",
    )
    list(engine.resolve())
    state = engine.graph.get_state(config).values
    assert state.get("human_decision") is None
    assert state.get("human_approved_amount") is None


def test_concurrent_duplicate_resumes_execute_once(engine):
    list(engine.resolve())
    with futures.ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: kinds(engine.resume()), range(4)))
    assert all(r[-1] == "final_decision" for r in results)
    assert len(engine.cb.refund_executions) == 1


def test_resolve_refuses_mismatched_tenant_metadata(engine):
    with pytest.raises(PermissionError):
        list(engine.resolve(meta={"tenant_id": "tenant-b"}))
    assert engine.cb.calls == []


def test_abandoned_stream_releases_the_case_lock(engine):
    stream = engine.resolve()
    next(stream)
    assert engine.runner._locks["tenant-a:case-1"][0].locked()
    stream.close()
    assert engine.runner._locks == {}  # released and pruned
    assert kinds(engine.resolve())[-1] == "hitl_required"


def _serve(servicer: ResolutionEngineServicer):
    server = grpc.server(futures.ThreadPoolExecutor(4))
    engine_pb2_grpc.add_ResolutionEngineServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, grpc.insecure_channel(f"127.0.0.1:{port}")


def test_cancelled_grpc_client_run_finishes_once_and_releases_the_lock(tmp_path):
    """The client leaves while DECISION runs. The run still ends in a committed state, so a
    repeat replays that state instead of finding a half-finished case."""
    in_decision, go_on = threading.Event(), threading.Event()

    eng = Engine(FakeBackendCallbackClient(verdict="ALLOW"), tmp_path)
    original = eng.llm.run_decision

    def slow_decision(**kw):
        in_decision.set()
        assert go_on.wait(5)
        return original(**kw)

    eng.llm.run_decision = slow_decision
    server, channel = _serve(ResolutionEngineServicer(eng.runner.resolve, eng.runner.resume))
    try:
        call = engine_pb2_grpc.ResolutionEngineStub(channel).Resolve(
            engine_pb2.ResolveCaseRequest(
                tenant_id="tenant-a", case_id="case-1", customer_id="c", transaction_id="t",
                ticket_text="x", requested_amount="2500.00",
            )
        )
        next(call)
        assert in_decision.wait(5)
        call.cancel()
        go_on.set()
        deadline = time.monotonic() + 5
        while eng.runner._locks and time.monotonic() < deadline:
            time.sleep(0.05)
        assert eng.runner._locks == {}
        assert len(eng.cb.refund_executions) == 1
        assert kinds(eng.resolve()) == ["final_decision"]
        assert len(eng.cb.refund_executions) == 1
    finally:
        channel.close()
        server.stop(0).wait()
        eng.conn.close()


def test_resume_status_codes(engine):
    list(engine.resolve())
    server, channel = _serve(ResolutionEngineServicer(engine.runner.resolve, engine.runner.resume))
    stub = engine_pb2_grpc.ResolutionEngineStub(channel)

    def code(case_id="case-1", tenant="tenant-a", decision="APPROVED", amount="1.00", **meta):
        metadata = [(k, v) for k, v in {"tenant_id": tenant, **meta}.items() if v]
        request = engine_pb2.ResumeCaseRequest(case_id=case_id, decision=decision, approved_amount=amount)
        with pytest.raises(grpc.RpcError) as info:
            list(stub.Resume(request, metadata=metadata))
        return info.value.code()

    try:
        assert code(case_id="missing") == grpc.StatusCode.NOT_FOUND
        assert code(tenant="tenant-b") == grpc.StatusCode.NOT_FOUND
        assert code(tenant="") == grpc.StatusCode.PERMISSION_DENIED
        assert code(decision="MAYBE") == grpc.StatusCode.INVALID_ARGUMENT
        assert code(amount="") == grpc.StatusCode.INVALID_ARGUMENT
        assert code(decision_version="old") == grpc.StatusCode.PERMISSION_DENIED
        assert engine.cb.refund_executions == []
    finally:
        channel.close()
        server.stop(0).wait()


def test_internal_errors_are_not_sent_to_the_client():
    def broken(request, meta, **_):
        raise RuntimeError("secret path C:/x")
        yield

    server, channel = _serve(ResolutionEngineServicer(broken, broken))
    try:
        with pytest.raises(grpc.RpcError) as info:
            list(engine_pb2_grpc.ResolutionEngineStub(channel).Resolve(
                engine_pb2.ResolveCaseRequest(tenant_id="t", case_id="c")
            ))
        assert info.value.code() == grpc.StatusCode.INTERNAL
        assert "secret" not in info.value.details()
    finally:
        channel.close()
        server.stop(0).wait()


def test_failed_refund_then_success_reports_error_text_only_from_spring(engine):
    list(engine.resolve())
    engine.cb.execute_refund = lambda **kw: ExecuteRefundData("", "FAILED", "", "Amount was refused")
    events = list(engine.resume())
    assert events[-1].node_failed.error == "Amount was refused"


def test_tenant_and_case_ids_cannot_collide(tmp_path):
    eng = Engine(FakeBackendCallbackClient(verdict="DENY"), tmp_path)

    def resolve(tenant, case_id):
        return list(eng.runner.resolve(
            engine_pb2.ResolveCaseRequest(
                tenant_id=tenant, case_id=case_id, customer_id="c", transaction_id="t",
                ticket_text="x", requested_amount="10.00",
            ),
            {},
        ))

    try:
        assert kinds(resolve("a:b", "c"))[-1] == "final_decision"
        calls = len(eng.cb.calls)
        assert kinds(resolve("a", "b:c"))[-1] == "final_decision"
        assert len(eng.cb.calls) > calls  # its own run, not tenant a:b's decision
        assert {c[1]["tenant_id"] for c in eng.cb.calls[calls:]} == {"a"}
    finally:
        eng.conn.close()


def test_ids_without_colons_keep_their_pre_upgrade_thread(engine):
    """Spring sends UUIDs, so existing checkpoints (tenant:case) stay reachable."""
    assert make_thread_id("tenant-a", "case-1") == "tenant-a:case-1"
    list(engine.resolve())
    assert engine.graph.get_state({"configurable": {"thread_id": "tenant-a:case-1"}}).next == ("HUMAN_REVIEW",)


def test_resolve_refuses_a_checkpoint_of_another_tenant_or_case(engine):
    engine.graph.update_state(
        {"configurable": {"thread_id": "tenant-a:case-1"}},
        {"tenant_id": "tenant-x", "case_id": "case-1", "completed": True, "final_verdict": "ALLOW"},
        as_node="EXECUTION",
    )
    with pytest.raises(PermissionError):
        list(engine.resolve())


def _close_after(stream, node: str) -> None:
    """The client leaves right after it receives NodeCompleted for `node`."""
    for event in stream:
        if event.WhichOneof("event") == "node_completed" and event.node_completed.node == node:
            stream.close()
            return
    raise AssertionError(f"no NodeCompleted for {node}")


def test_client_leaving_at_escalation_still_pauses_the_case(engine):
    _close_after(engine.resolve(), "ENFORCEMENT")
    assert engine.graph.get_state({"configurable": {"thread_id": "tenant-a:case-1"}}).next == ("HUMAN_REVIEW",)
    assert kinds(engine.resume())[-1] == "final_decision"
    assert [r["amount"] for r in engine.cb.refund_executions] == ["1000.00"]


def test_client_leaving_after_the_review_keeps_the_approval(engine):
    list(engine.resolve())
    _close_after(engine.resume(), "HUMAN_REVIEW")
    assert len(engine.cb.refund_executions) == 1  # the run finished without its client

    for repeat in (engine.resume, engine.resolve):
        assert kinds(repeat()) == ["final_decision"]  # replays, never re-runs
    assert len(engine.cb.refund_executions) == 1
    assert engine.llm.decision_calls == 1


def test_waiter_whose_client_left_does_no_work(engine):
    first = engine.resolve()
    next(first)  # holds the case lock
    calls = len(engine.cb.calls)
    waiter_done = []
    waiter = threading.Thread(
        target=lambda: waiter_done.append(kinds(engine.resolve(client_active=lambda: False)))
    )
    waiter.start()
    waiter.join(5)
    assert waiter_done == [[]]  # gave up while waiting, without running anything
    first.close()
    assert len(engine.cb.calls) > calls
    assert all(name != "GetCaseContext" for name, _ in engine.cb.calls[calls:])
    assert engine.runner._locks == {}


def test_case_locks_do_not_accumulate(engine):
    for case_id in ("case-1", "case-2", "case-3"):
        list(engine.resolve(case_id=case_id))
    assert engine.runner._locks == {}
