"""Money must stay exact: the executed amount is the enforced or the human-approved one."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from resolvos_engine.config import EngineSettings
from resolvos_engine.llm.client import MockLLMClient
from resolvos_engine.llm.schemas import DecisionOutput
from resolvos_engine.workflow.nodes import WorkflowNodes
from resolvos_engine.workflow.runner import WorkflowRunner
from tests.conftest import FakeBackendCallbackClient


def _nodes(cb: FakeBackendCallbackClient, llm=None) -> WorkflowNodes:
    return WorkflowNodes(cb, llm or MockLLMClient(EngineSettings(LLM_PROVIDER="mock")))


def _execution_state(**extra) -> dict:
    return {"tenant_id": "t", "case_id": "c", "trace_id": "x", "requested_amount": "900.00", **extra}


def test_llm_receives_exact_decimal_amounts():
    seen: dict = {}

    class Spy(MockLLMClient):
        def run_decision(self, **kw):
            seen.update(kw)
            return super().run_decision(**kw)

    cb = FakeBackendCallbackClient(transaction_amount="999999999999.99")
    state = {
        "tenant_id": "t", "case_id": "c", "trace_id": "x", "ticket_text": "UPI failed",
        "requested_amount": "100000.10", "transaction_amount": "999999999999.99",
        "validation_valid": True, "policy_chunks": [{"chunkId": "chk-1", "excerpt": "e"}],
    }
    out = _nodes(cb, Spy(EngineSettings(LLM_PROVIDER="mock"))).decision(state)
    assert isinstance(seen["requested_amount"], Decimal)
    assert seen["transaction_amount"] == Decimal("999999999999.99")
    assert out["recommended_amount"] == "100000.10"


def test_schema_parses_money_as_decimal_and_rejects_booleans():
    base = {"decision": "APPROVE_REFUND", "confidence": 0.9, "reasoning_summary": "ok"}
    out = DecisionOutput.model_validate({**base, "recommended_amount": 100000.1})
    assert out.recommended_amount == Decimal("100000.10")
    assert isinstance(out.recommended_amount, Decimal)
    for bad in (True, "NaN", float("inf"), -1, None, 10**12):
        with pytest.raises(ValueError):
            DecisionOutput.model_validate({**base, "recommended_amount": bad})


def test_execution_uses_only_the_enforced_amount():
    cb = FakeBackendCallbackClient()
    state = _execution_state(
        decision="PARTIAL_REFUND", pep_verdict="ALLOW", enforced_amount="750.25", recommended_amount="800.00"
    )
    assert _nodes(cb).execution(state)["refund_status"] == "SUCCESS"
    assert cb.refund_executions[0]["amount"] == "750.25"


def test_execution_never_falls_back_to_the_requested_amount():
    cb = FakeBackendCallbackClient()
    res = _nodes(cb).execution(_execution_state(pep_verdict="ALLOW"))
    assert res["failed_node"] == "EXECUTION"
    assert cb.refund_executions == []


def test_stale_human_amount_cannot_replace_the_enforced_amount():
    cb = FakeBackendCallbackClient()
    state = _execution_state(
        decision="PARTIAL_REFUND", pep_verdict="ALLOW", enforced_amount="750.25",
        human_decision="APPROVED", human_approved_amount="5000.00",
    )
    _nodes(cb).execution(state)
    assert cb.refund_executions[0]["amount"] == "750.25"


def test_human_approval_cannot_override_a_deny_verdict():
    cb = FakeBackendCallbackClient()
    state = _execution_state(pep_verdict="DENY", human_decision="APPROVED", human_approved_amount="10.00")
    assert _nodes(cb).execution(state)["failed_node"] == "EXECUTION"
    assert cb.refund_executions == []


def test_enforcement_records_the_amount_spring_enforced():
    cb = FakeBackendCallbackClient()
    state = _execution_state(
        decision="APPROVE_REFUND", recommended_amount="750.25", confidence=0.9, risk_level="LOW"
    )
    assert _nodes(cb).enforcement(state)["enforced_amount"] == "750.25"


def test_wire_json_keeps_money_as_numbers():
    """Spring and the frontend read recommendedAmount/approvedAmount/amount as JSON numbers."""
    ev = WorkflowRunner(graph=None)._to_engine_event(
        "c", 1, "x",
        {"kind": "NODE_COMPLETED", "node": "DECISION", "duration_ms": 1,
         "output": {"recommendedAmount": Decimal("999999999999.99")}},
    )
    assert json.loads(ev.node_completed.output_json)["recommendedAmount"] == 999999999999.99


def test_negative_zero_from_the_model_is_plain_zero():
    out = DecisionOutput.model_validate(
        {"decision": "REJECT", "recommended_amount": -0.0, "confidence": 0.9, "reasoning_summary": "r"}
    )
    assert str(out.recommended_amount) == "0.00"
    state = _execution_state(
        decision="REJECT", recommended_amount=str(out.recommended_amount), confidence=0.9, risk_level="LOW"
    )
    assert _nodes(FakeBackendCallbackClient(verdict="DENY")).enforcement(state).get("failed_node") is None
