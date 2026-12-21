"""Implementation of the 8 explicit LangGraph workflow nodes."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from langgraph.config import get_stream_writer
from langgraph.types import interrupt

from resolvos_engine.callback.client import BackendCallbackClientProtocol, BackendCallbackError
from resolvos_engine.llm.client import UNSPECIFIED_VERSION, LLMClientProtocol, LLMInferenceError
from resolvos_engine.llm.schemas import DecisionOutput, TokenUsage
from resolvos_engine.logging_setup import get_logger
from resolvos_engine.money import MoneyError, money_str, parse_money
from resolvos_engine.workflow.state import ResolutionState, compute_decision_version

logger = get_logger(__name__)

PEP_VERDICTS = frozenset({"ALLOW", "DENY", "ESCALATE"})
REFUND_DECISIONS = frozenset({"APPROVE_REFUND", "PARTIAL_REFUND"})


class InvalidReviewError(ValueError):
    """The reviewer decision itself is malformed or not allowed for this case."""


class WorkflowDataError(ValueError):
    """Spring answered with a value outside the contract."""


def _emit(payload: dict[str, Any]) -> None:
    try:
        writer = get_stream_writer()
        writer(payload)
    except Exception:
        # Outside streaming execution (e.g. direct node unit test)
        pass


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _merge_usage(existing: dict[str, int] | None, add_prompt: int, add_completion: int, add_total: int) -> dict[str, int]:
    base = dict(existing or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    base["prompt_tokens"] += add_prompt
    base["completion_tokens"] += add_completion
    base["total_tokens"] += add_total
    return base


def _public_error(exc: Exception) -> str:
    """Error text for the UI: only messages this engine or Spring wrote for a reader."""
    if isinstance(exc, BackendCallbackError):
        text = exc.public_message
    elif isinstance(exc, (LLMInferenceError, MoneyError, WorkflowDataError)):
        text = str(exc)
    else:
        text = f"Unexpected engine error ({type(exc).__name__})"
    return " ".join(text.split())[:300]


def _fail(node: str, case_id: str, exc: Exception) -> dict[str, Any]:
    logger.error("node_failed", node=node, case_id=case_id, error_type=type(exc).__name__, error=str(exc))
    public = _public_error(exc)
    _emit({"kind": "NODE_FAILED", "node": node, "error": public})
    return {"failed_node": node, "error": public, "completed": False}


def _abstain(reason: str) -> DecisionOutput:
    """No grounded recommendation exists: ask for human input, recommend nothing, claim no confidence."""
    return DecisionOutput(
        decision="NEEDS_INFO",
        recommended_amount=Decimal("0.00"),
        confidence=0.0,
        reasoning_summary=reason,
    )


def _ground(decision: DecisionOutput, chunks: list[dict[str, Any]]) -> DecisionOutput:
    """Accept a decision only if its citations were retrieved for this case."""
    retrieved = {c["chunkId"] for c in chunks}
    if not set(decision.cited_chunk_ids) <= retrieved:
        return _abstain("The model cited policy clauses that were not retrieved for this case.")
    if decision.decision in REFUND_DECISIONS and not decision.cited_chunk_ids:
        return _abstain("The model recommended a refund without citing a policy clause.")
    return decision


def validate_review(state: ResolutionState, payload: dict[str, Any]) -> tuple[str, Decimal | None]:
    """Check a reviewer decision against the paused case. Returns (decision, approved amount)."""
    if payload.get("tenant_id") and payload["tenant_id"] != state["tenant_id"]:
        raise PermissionError("Tenant mismatch during HITL resume")
    if payload.get("case_id") != state["case_id"]:
        raise PermissionError("Case ID mismatch during HITL resume")

    decision = payload.get("decision")
    if decision not in ("APPROVED", "REJECTED"):
        raise InvalidReviewError("decision must be APPROVED or REJECTED")
    approved: Decimal | None = None
    if decision == "APPROVED":
        try:
            approved = parse_money(payload.get("approved_amount"), "approved_amount", positive=True)
        except MoneyError as exc:
            raise InvalidReviewError(str(exc)) from exc

    if not state.get("decision_version"):
        return decision, approved  # no decision yet, so the caller refuses: not paused

    # The decision must not have changed since it was escalated.
    current_version = compute_decision_version(
        tenant_id=state["tenant_id"],
        case_id=state["case_id"],
        decision=state["decision"],
        recommended_amount=state["recommended_amount"],
        confidence=float(state["confidence"]),
    )
    if current_version != state["decision_version"]:
        raise PermissionError("Decision mutated after escalation; prior human approval cannot authorize changed decision")
    # Optional: Spring does not send a decision_version today.
    if payload.get("decision_version") and payload["decision_version"] != current_version:
        raise PermissionError("Human approval bound to stale decision_version")

    if approved is not None and approved > parse_money(state.get("transaction_amount"), "transaction_amount"):
        raise InvalidReviewError("approved_amount exceeds the verified transaction amount")
    return decision, approved


class WorkflowNodes:
    """Encapsulates all 8 workflow nodes with explicit inputs, outputs, and error handling."""

    def __init__(
        self,
        callback_client: BackendCallbackClientProtocol,
        llm_client: LLMClientProtocol,
        top_k: int = 4,
    ) -> None:
        self._cb = callback_client
        self._llm = llm_client
        self._top_k = top_k

    # 1. INTAKE
    def intake(self, state: ResolutionState) -> dict[str, Any]:
        node = "INTAKE"
        t0 = time.perf_counter()
        _emit({"kind": "NODE_STARTED", "node": node, "ts": _now_iso()})
        tenant_id = state["tenant_id"]
        case_id = state["case_id"]
        trace_id = state["trace_id"]

        try:
            ctx = self._cb.get_case_context(tenant_id=tenant_id, case_id=case_id, trace_id=trace_id)
            req_amt = parse_money(state["requested_amount"], "requested_amount")
            intake_out, usage = self._llm.run_intake(state.get("ticket_text", ""), req_amt)
        except Exception as exc:
            return _fail(node, case_id, exc)

        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
        entities = intake_out.entities.model_dump()
        output = {
            "intent": intake_out.intent,
            "entities": entities,
            "confidence": intake_out.confidence,
            "summary": intake_out.summary,
            "message": f"Intake Agent: classified intent '{intake_out.intent}'",
        }
        _emit({"kind": "NODE_COMPLETED", "node": node, "duration_ms": duration_ms, "output": output})
        logger.info("node_completed", node=node, duration_ms=duration_ms, intent=intake_out.intent)

        return {
            "customer_name": ctx.customer_name,
            "customer_tier": ctx.customer_tier,
            "customer_dispute_count": ctx.customer_dispute_count,
            "transaction_amount": money_str(ctx.transaction_amount),
            "transaction_status": ctx.transaction_status,
            "merchant": ctx.merchant,
            "occurred_at": ctx.occurred_at,
            "intake_result": output,
            "model_config": self._llm.model_config_dict,
            "token_usage": _merge_usage(
                state.get("token_usage"),
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
            ),
            "failed_node": None,
            "error": None,
        }

    # 2. VALIDATION (delegated to Spring CaseValidationService)
    def validation(self, state: ResolutionState) -> dict[str, Any]:
        node = "VALIDATION"
        t0 = time.perf_counter()
        _emit({"kind": "NODE_STARTED", "node": node, "ts": _now_iso()})
        tenant_id = state["tenant_id"]
        case_id = state["case_id"]
        trace_id = state["trace_id"]

        try:
            res = self._cb.validate_case(
                tenant_id=tenant_id,
                case_id=case_id,
                requested_amount=state["requested_amount"],
                transaction_id=state["transaction_id"],
                customer_id=state["customer_id"],
                trace_id=trace_id,
            )
        except Exception as exc:
            return _fail(node, case_id, exc)

        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
        checks = [{"rule": c.rule, "passed": c.passed, "reason": c.reason} for c in res.checks]
        output = {
            "checks": checks,
            "summary": res.message,
            "message": res.message,
        }
        _emit({"kind": "NODE_COMPLETED", "node": node, "duration_ms": duration_ms, "output": output})
        logger.info("node_completed", node=node, duration_ms=duration_ms, valid=res.valid)

        return {
            "validation_valid": res.valid,
            "validation_checks": checks,
            "validation_message": res.message,
        }

    # 3. POLICY_RETRIEVAL (delegated to Spring pgvector retrieval)
    def policy_retrieval(self, state: ResolutionState) -> dict[str, Any]:
        node = "POLICY_RETRIEVAL"
        t0 = time.perf_counter()
        _emit({"kind": "NODE_STARTED", "node": node, "ts": _now_iso()})
        tenant_id = state["tenant_id"]
        case_id = state["case_id"]
        trace_id = state["trace_id"]

        try:
            chunks = self._cb.search_policy_chunks(
                tenant_id=tenant_id,
                query_text=state.get("ticket_text", ""),
                top_k=self._top_k,
                trace_id=trace_id,
            )
        except Exception as exc:
            return _fail(node, case_id, exc)

        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
        # A chunk that cannot be cited or read is not evidence.
        chunks = [c for c in chunks if c.chunk_id.strip() and c.excerpt.strip()]
        citations = [c.to_frontend_dict() for c in chunks]
        top_score = chunks[0].similarity_score if chunks else 0.0
        output = {
            "citations": citations,
            "chunks": citations,
            "chunksRetrieved": len(citations),
            "topScore": top_score,
            "summary": f"Retrieved {len(citations)} policy clauses from indexed policies.",
            "message": f"Retrieval Agent: found {len(citations)} relevant clauses in active policies",
        }
        _emit({"kind": "NODE_COMPLETED", "node": node, "duration_ms": duration_ms, "output": output})
        logger.info("node_completed", node=node, duration_ms=duration_ms, chunks=len(citations))

        return {"policy_chunks": citations}

    # 4. DECISION (LLM recommendation only)
    def decision(self, state: ResolutionState) -> dict[str, Any]:
        node = "DECISION"
        t0 = time.perf_counter()
        _emit({"kind": "NODE_STARTED", "node": node, "ts": _now_iso()})
        tenant_id = state["tenant_id"]
        case_id = state["case_id"]

        try:
            req_amt = parse_money(state["requested_amount"], "requested_amount")
            txn_amt = parse_money(state.get("transaction_amount"), "transaction_amount")
            chunks = state.get("policy_chunks") or []
            if chunks:
                dec_out, usage = self._llm.run_decision(
                    ticket_text=state.get("ticket_text", ""),
                    requested_amount=req_amt,
                    transaction_amount=txn_amt,
                    customer_tier=state.get("customer_tier", "Standard"),
                    validation_passed=bool(state.get("validation_valid", False)),
                    validation_summary=state.get("validation_message", ""),
                    policy_excerpts=chunks,
                )
                dec_out = _ground(dec_out, chunks)
            else:
                dec_out = _abstain("No active policy clauses were retrieved for this case.")
                usage = TokenUsage()
        except Exception as exc:
            return _fail(node, case_id, exc)

        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
        rec_amount_str = money_str(dec_out.recommended_amount)
        dec_version = compute_decision_version(
            tenant_id=tenant_id,
            case_id=case_id,
            decision=dec_out.decision,
            recommended_amount=rec_amount_str,
            confidence=dec_out.confidence,
        )
        output = {
            "decision": dec_out.decision,
            "recommendation": dec_out.decision,
            "recommendedAmount": dec_out.recommended_amount,
            "confidence": dec_out.confidence,
            "reasoningSummary": dec_out.reasoning_summary,
            "citedChunkIds": dec_out.cited_chunk_ids,
            "decisionVersion": dec_version,
            "summary": f"Recommendation: {dec_out.decision} ({int(dec_out.confidence * 100)}% confidence).",
            "message": f"Decision Agent: recommended {dec_out.decision} for ₹{rec_amount_str}",
        }
        _emit({"kind": "NODE_COMPLETED", "node": node, "duration_ms": duration_ms, "output": output})
        logger.info(
            "node_completed",
            node=node,
            duration_ms=duration_ms,
            decision=dec_out.decision,
            recommended_amount=rec_amount_str,
            decision_version=dec_version,
        )

        model_config = dict(state.get("model_config") or {})
        if usage.served_model and model_config.get("version") == UNSPECIFIED_VERSION:
            model_config["version"] = usage.served_model

        return {
            "model_config": model_config,
            "decision": dec_out.decision,
            "recommended_amount": rec_amount_str,
            "confidence": dec_out.confidence,
            "reasoning_summary": dec_out.reasoning_summary,
            "cited_chunk_ids": dec_out.cited_chunk_ids,
            "decision_version": dec_version,
            "token_usage": _merge_usage(
                state.get("token_usage"),
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
            ),
        }

    # 5. RISK
    def risk(self, state: ResolutionState) -> dict[str, Any]:
        node = "RISK"
        t0 = time.perf_counter()
        _emit({"kind": "NODE_STARTED", "node": node, "ts": _now_iso()})
        case_id = state["case_id"]

        try:
            req_amt = parse_money(state["requested_amount"], "requested_amount")
            txn_amt = parse_money(state.get("transaction_amount"), "transaction_amount")
            dec_obj = DecisionOutput(
                decision=state["decision"],  # type: ignore[arg-type]
                recommended_amount=Decimal(state["recommended_amount"]),
                confidence=float(state["confidence"]),
                reasoning_summary=state.get("reasoning_summary", "N/A") or "N/A",
            )
            risk_out, usage = self._llm.run_risk(
                ticket_text=state.get("ticket_text", ""),
                requested_amount=req_amt,
                transaction_amount=txn_amt,
                customer_dispute_count=int(state.get("customer_dispute_count", 0)),
                validation_passed=bool(state.get("validation_valid", False)),
                decision=dec_obj,
            )
        except Exception as exc:
            return _fail(node, case_id, exc)

        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
        output = {
            "level": risk_out.risk_level,
            "riskLevel": risk_out.risk_level,
            "score": risk_out.risk_score,
            "factors": risk_out.risk_factors,
            "riskFactors": risk_out.risk_factors,
            "summary": risk_out.summary,
            "message": f"Risk Agent: risk assessed as {risk_out.risk_level}",
        }
        _emit({"kind": "NODE_COMPLETED", "node": node, "duration_ms": duration_ms, "output": output})
        logger.info("node_completed", node=node, duration_ms=duration_ms, risk_level=risk_out.risk_level)

        return {
            "risk_level": risk_out.risk_level,
            "risk_score": risk_out.risk_score,
            "risk_factors": risk_out.risk_factors,
            "token_usage": _merge_usage(
                state.get("token_usage"),
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
            ),
        }

    # 6. ENFORCEMENT (authoritative Spring PolicyEnforcementPoint)
    def enforcement(self, state: ResolutionState) -> dict[str, Any]:
        node = "ENFORCEMENT"
        t0 = time.perf_counter()
        _emit({"kind": "NODE_STARTED", "node": node, "ts": _now_iso()})
        tenant_id = state["tenant_id"]
        case_id = state["case_id"]
        trace_id = state["trace_id"]

        try:
            # Recorded with the verdict: ALLOW authorises this amount and no other.
            enforced_amount = money_str(parse_money(state["recommended_amount"], "recommended_amount"))
            pep_res = self._cb.enforce_decision(
                tenant_id=tenant_id,
                case_id=case_id,
                decision=state["decision"],
                recommended_amount=enforced_amount,
                confidence=float(state["confidence"]),
                risk_level=state["risk_level"],
                trace_id=trace_id,
            )
            if pep_res.verdict not in PEP_VERDICTS:
                raise WorkflowDataError("Policy enforcement returned an unknown verdict")
        except Exception as exc:
            return _fail(node, case_id, exc)

        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
        checks = [{"rule": c.rule, "passed": c.passed, "reason": c.reason} for c in pep_res.checks]
        output = {
            "checks": checks,
            "verdict": pep_res.verdict,
            "reason": pep_res.reason,
            "summary": f"Deterministic guardrails evaluated {len(checks)}/{len(checks)} checks. Verdict: {pep_res.verdict}",
            "message": f"PEP: {pep_res.verdict} ({pep_res.reason})",
        }
        _emit({"kind": "NODE_COMPLETED", "node": node, "duration_ms": duration_ms, "output": output})
        logger.info("node_completed", node=node, duration_ms=duration_ms, verdict=pep_res.verdict)

        requires_hitl = pep_res.verdict == "ESCALATE"
        updates: dict[str, Any] = {
            "pep_verdict": pep_res.verdict,
            "enforced_amount": enforced_amount,
            "pep_checks": checks,
            "pep_reason": pep_res.reason,
            "requires_human_review": requires_hitl,
        }
        if pep_res.verdict == "DENY":
            updates["final_verdict"] = "DENY"
            updates["completed"] = True
        return updates

    # 7. HUMAN_REVIEW (interrupts for durable HITL pause, validates approval binding on resume)
    def human_review(self, state: ResolutionState) -> dict[str, Any]:
        node = "HUMAN_REVIEW"
        expected_version = state.get("decision_version", "")

        # Pause workflow until Resume supplies human decision bound to this exact case/tenant/decision version
        resume_payload = interrupt(
            {
                "tenant_id": state["tenant_id"],
                "case_id": state["case_id"],
                "decision_version": expected_version,
                "proposed_amount": state.get("recommended_amount"),
                "reason": state.get("pep_reason", "Human review required"),
                "risk_level": state.get("risk_level", "HIGH"),
            }
        )

        t0 = time.perf_counter()
        # The runner checks this before resuming; the node repeats it because it is the gate.
        decision, approved_dec = validate_review(state, resume_payload)
        _emit({"kind": "NODE_STARTED", "node": node, "ts": _now_iso()})

        reviewer = str(resume_payload.get("reviewer") or "Compliance Reviewer")
        comment = resume_payload.get("comment") or ""

        if decision == "APPROVED":
            output: dict[str, Any] = {
                "reviewer": reviewer,
                "decision": "APPROVED",
                "approvedAmount": approved_dec,
                "summary": f"Human review approved by {reviewer} for ₹{approved_dec:.2f}.",
                "message": f"Human Reviewer: approved refund of ₹{approved_dec:.2f}",
            }
            if comment:
                output["comment"] = comment
            duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
            _emit({"kind": "NODE_COMPLETED", "node": node, "duration_ms": duration_ms, "output": output})
            return {
                "human_decision": "APPROVED",
                "human_reviewer": reviewer,
                "human_approved_amount": money_str(approved_dec),
                "human_comment": comment,
                "human_decision_version": expected_version,
            }

        # REJECTED
        output = {
            "reviewer": reviewer,
            "decision": "REJECTED",
            "summary": f"Human review rejected by {reviewer}: {comment}",
            "message": "Human Reviewer: rejected dispute",
        }
        if comment:
            output["comment"] = comment
        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
        _emit({"kind": "NODE_COMPLETED", "node": node, "duration_ms": duration_ms, "output": output})
        return {
            "human_decision": "REJECTED",
            "human_reviewer": reviewer,
            "human_comment": comment,
            "human_decision_version": expected_version,
            "final_verdict": "DENY",
            "completed": True,
        }

    # 8. EXECUTION (delegated to Spring idempotent RefundService)
    def execution(self, state: ResolutionState) -> dict[str, Any]:
        node = "EXECUTION"
        t0 = time.perf_counter()
        _emit({"kind": "NODE_STARTED", "node": node, "ts": _now_iso()})
        tenant_id = state["tenant_id"]
        case_id = state["case_id"]
        trace_id = state["trace_id"]

        # Guard: only execute if PEP returned ALLOW or human explicitly APPROVED
        pep_verdict = state.get("pep_verdict")
        human_decision = state.get("human_decision")
        # ALLOW pays only a refund decision; the engine does not rely on Spring escalating the rest.
        if pep_verdict == "ALLOW" and state.get("decision") in REFUND_DECISIONS:
            authorized_amount = state.get("enforced_amount")
        elif pep_verdict == "ESCALATE" and human_decision == "APPROVED":
            authorized_amount = state.get("human_approved_amount")
        else:
            err = f"Execution refused: unauthorized state (pep_verdict={pep_verdict}, human_decision={human_decision})"
            _emit({"kind": "NODE_FAILED", "node": node, "error": err})
            return {"failed_node": node, "error": err, "completed": False}

        # Guard: never duplicate committed refund execution
        if state.get("refund_status") == "SUCCESS" and state.get("completed"):
            return {"final_verdict": "ALLOW", "completed": True}

        idempotency_key = f"refund:{case_id}"
        try:
            payout = parse_money(authorized_amount, "authorized refund amount", positive=True)
            ref_res = self._cb.execute_refund(
                tenant_id=tenant_id,
                case_id=case_id,
                amount=money_str(payout),
                idempotency_key=idempotency_key,
                trace_id=trace_id,
            )
        except BackendCallbackError as exc:
            if not exc.outcome_unknown:
                return {**_fail(node, case_id, exc), "refund_status": "FAILED"}
            logger.error("refund_outcome_unknown", case_id=case_id, error=str(exc))
            err = "No answer from the backend: the refund may have been paid. Retrying is safe."
            _emit({"kind": "NODE_FAILED", "node": node, "error": err})
            return {"failed_node": node, "error": err, "refund_status": "UNKNOWN", "completed": False}
        except Exception as exc:
            return {**_fail(node, case_id, exc), "refund_status": "FAILED"}

        if ref_res.status != "SUCCESS":
            err = ref_res.error or "Payment gateway execution failed"
            logger.error("node_failed", node=node, case_id=case_id, error=err)
            _emit({"kind": "NODE_FAILED", "node": node, "error": err})
            return {
                "refund_id": ref_res.refund_id,
                "refund_status": "FAILED",
                "refund_error": err,
                "failed_node": node,
                "error": err,
                "completed": False,
            }

        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
        output = {
            "refundRef": ref_res.gateway_ref or ref_res.refund_id,
            "gatewayStatus": "SUCCESS",
            "amount": payout,
            "summary": "Payment gateway transaction reversed. Credit notification dispatched.",
            "message": "Execution Agent: refund executed via payment gateway",
        }
        _emit({"kind": "NODE_COMPLETED", "node": node, "duration_ms": duration_ms, "output": output})
        logger.info("node_completed", node=node, duration_ms=duration_ms, gateway_ref=ref_res.gateway_ref)

        return {
            "refund_id": ref_res.refund_id,
            "refund_status": "SUCCESS",
            "refund_gateway_ref": ref_res.gateway_ref,
            "refund_error": "",
            "final_verdict": "ALLOW",
            "failed_node": None,
            "error": None,
            "completed": True,
        }
