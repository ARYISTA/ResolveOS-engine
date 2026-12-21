"""Missing evidence, invented citations and unknown enum values must never become approval."""

from __future__ import annotations

import grpc
import pytest

from resolvos_engine.callback.client import BackendCallbackError, PolicyChunkData
from resolvos_engine.config import EngineSettings
from resolvos_engine.llm.client import MockLLMClient
from resolvos_engine.llm.schemas import DecisionOutput, TokenUsage
from resolvos_engine.workflow.nodes import WorkflowNodes
from tests.conftest import FakeBackendCallbackClient, SpyMockLLMClient


SETTINGS = EngineSettings(LLM_PROVIDER="mock")


class CitingLLM(MockLLMClient):
    def __init__(self, decision: str, cited: list[str]) -> None:
        super().__init__(SETTINGS)
        self._decision, self._cited = decision, cited

    def run_decision(self, **kw):
        return (
            DecisionOutput(
                decision=self._decision, recommended_amount=100, confidence=0.99,
                reasoning_summary="because", cited_chunk_ids=self._cited,
            ),
            TokenUsage(),
        )


def _state(**extra) -> dict:
    return {
        "tenant_id": "t", "case_id": "c", "trace_id": "x", "ticket_text": "UPI failed",
        "requested_amount": "100.00", "transaction_amount": "100.00", "validation_valid": True,
        "policy_chunks": [{"chunkId": "chk-1", "excerpt": "e"}, {"chunkId": "chk-2", "excerpt": "f"}],
        **extra,
    }


def test_no_evidence_abstains_without_asking_the_model():
    llm = SpyMockLLMClient(SETTINGS)
    out = WorkflowNodes(FakeBackendCallbackClient(), llm).decision(_state(policy_chunks=[]))
    assert out["decision"] == "NEEDS_INFO"
    assert out["confidence"] == 0.0
    assert llm.decision_calls == 0


@pytest.mark.parametrize(
    ("decision", "cited"),
    [
        ("APPROVE_REFUND", ["chk-1", "invented"]),
        ("REJECT", ["invented"]),
        ("APPROVE_REFUND", []),
        ("PARTIAL_REFUND", []),
    ],
)
def test_ungrounded_decision_is_escalated(decision: str, cited: list[str]):
    out = WorkflowNodes(FakeBackendCallbackClient(), CitingLLM(decision, cited)).decision(_state())
    assert out["decision"] == "NEEDS_INFO"
    assert out["confidence"] == 0.0
    assert set(out["cited_chunk_ids"]) <= {"chk-1", "chk-2"}


def test_grounded_decision_keeps_its_citations():
    out = WorkflowNodes(FakeBackendCallbackClient(), CitingLLM("APPROVE_REFUND", ["chk-2"])).decision(_state())
    assert (out["decision"], out["confidence"], out["cited_chunk_ids"]) == ("APPROVE_REFUND", 0.99, ["chk-2"])


def test_chunks_without_id_or_text_are_not_evidence():
    def chunk(chunk_id: str, excerpt: str) -> PolicyChunkData:
        return PolicyChunkData("p", 1, "d", "s", 1, chunk_id, excerpt, 0.9)

    cb = FakeBackendCallbackClient(chunks=[chunk("", "text"), chunk("chk-9", "  ")])
    out = WorkflowNodes(cb, MockLLMClient(SETTINGS)).policy_retrieval(_state())
    assert out["policy_chunks"] == []


@pytest.mark.parametrize("verdict", ["", "allow", "MAYBE"])
def test_unknown_verdict_fails_the_node(verdict: str):
    nodes = WorkflowNodes(FakeBackendCallbackClient(verdict=verdict), MockLLMClient(SETTINGS))
    out = nodes.enforcement(
        _state(decision="APPROVE_REFUND", recommended_amount="100.00", confidence=0.9, risk_level="LOW")
    )
    assert out["failed_node"] == "ENFORCEMENT"


def test_node_error_hides_internal_details():
    class Broken(FakeBackendCallbackClient):
        error: Exception = RuntimeError("secret sk-123 at C:/internal")

        def validate_case(self, **kw):
            raise self.error

    cb = Broken()
    nodes = WorkflowNodes(cb, MockLLMClient(SETTINGS))
    state = _state(customer_id="c", transaction_id="t")
    assert "sk-123" not in nodes.validation(state)["error"]

    cb.error = BackendCallbackError("ValidateCase", grpc.StatusCode.INTERNAL, "ERROR: relation tickets")
    assert "relation" not in nodes.validation(state)["error"]

    cb.error = BackendCallbackError("ValidateCase", grpc.StatusCode.NOT_FOUND, "Case not found in tenant")
    assert "Case not found in tenant" in nodes.validation(state)["error"]


def test_abstention_recommends_no_amount():
    out = WorkflowNodes(FakeBackendCallbackClient(), MockLLMClient(SETTINGS)).decision(_state(policy_chunks=[]))
    assert out["recommended_amount"] == "0.00"


@pytest.mark.parametrize("decision", ["NEEDS_INFO", "REJECT", "", None])
def test_allow_verdict_cannot_pay_out_a_non_refund_decision(decision):
    cb = FakeBackendCallbackClient()
    state = _state(decision=decision, pep_verdict="ALLOW", enforced_amount="100.00")
    assert WorkflowNodes(cb, MockLLMClient(SETTINGS)).execution(state)["failed_node"] == "EXECUTION"
    assert cb.refund_executions == []
