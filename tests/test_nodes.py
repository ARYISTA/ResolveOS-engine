"""Unit tests for all 8 workflow nodes and conditional routing."""

from __future__ import annotations

from resolvos_engine.config import EngineSettings
from resolvos_engine.workflow.graph import (
    route_after_enforcement,
    route_after_fail_check,
    route_after_human_review,
)
from resolvos_engine.workflow.nodes import WorkflowNodes
from resolvos_engine.workflow.state import make_thread_id
from tests.conftest import FakeBackendCallbackClient, SpyMockLLMClient


def _base_state(requested_amount: str = "2500.00", ticket_text: str = "UPI payment failed") -> dict:
    return {
        "tenant_id": "t-1",
        "case_id": "c-1",
        "customer_id": "cust-1",
        "transaction_id": "txn-1",
        "trace_id": "trc-1",
        "thread_id": make_thread_id("t-1", "c-1"),
        "ticket_text": ticket_text,
        "requested_amount": requested_amount,
    }


def test_individual_nodes_mutate_state_cleanly():
    cb = FakeBackendCallbackClient()
    llm = SpyMockLLMClient(EngineSettings(LLM_PROVIDER="mock"))
    nodes = WorkflowNodes(callback_client=cb, llm_client=llm, top_k=4)

    state = _base_state()
    state.update(nodes.intake(state))
    assert state["customer_name"] == "Arjun Sharma"
    assert state["transaction_amount"] == "2500.00"
    assert state["intake_result"]["intent"] == "refund_request"

    state.update(nodes.validation(state))
    assert state["validation_valid"] is True

    state.update(nodes.policy_retrieval(state))
    assert len(state["policy_chunks"]) == 1
    assert state["policy_chunks"][0]["documentName"] == "Meridian Refund Policy"

    state.update(nodes.decision(state))
    assert state["decision"] == "APPROVE_REFUND"
    assert state["recommended_amount"] == "2500.00"
    assert state["decision_version"]

    state.update(nodes.risk(state))
    assert state["risk_level"] == "LOW"

    state.update(nodes.enforcement(state))
    assert state["pep_verdict"] == "ALLOW"
    assert route_after_enforcement(state) == "execution"

    state.update(nodes.execution(state))
    assert state["refund_status"] == "SUCCESS"
    assert state["final_verdict"] == "ALLOW"
    assert state["completed"] is True


def test_execution_refuses_without_allow_or_human_approval():
    cb = FakeBackendCallbackClient(verdict="DENY")
    llm = SpyMockLLMClient(EngineSettings(LLM_PROVIDER="mock"))
    nodes = WorkflowNodes(callback_client=cb, llm_client=llm)

    state = _base_state()
    state["pep_verdict"] = "DENY"
    res = nodes.execution(state)
    assert res["failed_node"] == "EXECUTION"
    assert res["completed"] is False
    assert len(cb.refund_executions) == 0


def test_conditional_routing_functions():
    assert route_after_fail_check({"failed_node": "DECISION"}) == "fail"
    assert route_after_fail_check({"failed_node": None}) == "continue"

    assert route_after_enforcement({"pep_verdict": "ALLOW"}) == "execution"
    assert route_after_enforcement({"pep_verdict": "ESCALATE"}) == "human_review"
    assert route_after_enforcement({"pep_verdict": "DENY"}) == "deny"

    assert route_after_human_review({"human_decision": "APPROVED"}) == "execution"
    assert route_after_human_review({"human_decision": "REJECTED"}) == "reject"
