"""LangGraph StateGraph assembly with conditional routing."""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from resolvos_engine.workflow.nodes import WorkflowNodes
from resolvos_engine.workflow.state import ResolutionState


def route_after_fail_check(state: ResolutionState) -> str:
    if state.get("failed_node"):
        return "fail"
    return "continue"


def route_after_enforcement(state: ResolutionState) -> str:
    if state.get("failed_node"):
        return "fail"
    verdict = state.get("pep_verdict")
    if verdict == "ALLOW":
        return "execution"
    if verdict == "ESCALATE":
        return "human_review"
    return "deny"


def route_after_human_review(state: ResolutionState) -> str:
    if state.get("human_decision") == "APPROVED":
        return "execution"
    return "reject"


def build_resolution_graph(
    nodes: WorkflowNodes,
    checkpointer: BaseCheckpointSaver | None = None,
):
    builder = StateGraph(ResolutionState)

    builder.add_node("INTAKE", nodes.intake)
    builder.add_node("VALIDATION", nodes.validation)
    builder.add_node("POLICY_RETRIEVAL", nodes.policy_retrieval)
    builder.add_node("DECISION", nodes.decision)
    builder.add_node("RISK", nodes.risk)
    builder.add_node("ENFORCEMENT", nodes.enforcement)
    builder.add_node("HUMAN_REVIEW", nodes.human_review)
    builder.add_node("EXECUTION", nodes.execution)

    builder.add_edge(START, "INTAKE")
    builder.add_conditional_edges(
        "INTAKE", route_after_fail_check, {"continue": "VALIDATION", "fail": END}
    )
    builder.add_conditional_edges(
        "VALIDATION", route_after_fail_check, {"continue": "POLICY_RETRIEVAL", "fail": END}
    )
    builder.add_conditional_edges(
        "POLICY_RETRIEVAL", route_after_fail_check, {"continue": "DECISION", "fail": END}
    )
    builder.add_conditional_edges(
        "DECISION", route_after_fail_check, {"continue": "RISK", "fail": END}
    )
    builder.add_conditional_edges(
        "RISK", route_after_fail_check, {"continue": "ENFORCEMENT", "fail": END}
    )
    builder.add_conditional_edges(
        "ENFORCEMENT",
        route_after_enforcement,
        {
            "execution": "EXECUTION",
            "human_review": "HUMAN_REVIEW",
            "deny": END,
            "fail": END,
        },
    )
    builder.add_conditional_edges(
        "HUMAN_REVIEW",
        route_after_human_review,
        {
            "execution": "EXECUTION",
            "reject": END,
        },
    )
    builder.add_edge("EXECUTION", END)

    return builder.compile(checkpointer=checkpointer)
