"""Implementation of the 8 explicit LangGraph workflow nodes."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from langgraph.config import get_stream_writer
from langgraph.types import interrupt

from resolvos_engine.callback.client import BackendCallbackClientProtocol, BackendCallbackError
from resolvos_engine.llm.client import LLMClientProtocol, LLMInferenceError
from resolvos_engine.llm.schemas import DecisionOutput
from resolvos_engine.logging_setup import get_logger
from resolvos_engine.workflow.state import ResolutionState, compute_decision_version

logger = get_logger(__name__)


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
            req_amt = float(Decimal(state["requested_amount"]))
            intake_out, usage = self._llm.run_intake(state.get("ticket_text", ""), req_amt)
        except (BackendCallbackError, LLMInferenceError, InvalidOperation, Exception) as exc:
            logger.error("node_failed", node=node, case_id=case_id, error=str(exc))
            _emit({"kind": "NODE_FAILED", "node": node, "error": str(exc)})
            return {"failed_node": node, "error": str(exc), "completed": False}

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
            "transaction_amount": str(ctx.transaction_amount),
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
            logger.error("node_failed", node=node, case_id=case_id, error=str(exc))
            _emit({"kind": "NODE_FAILED", "node": node, "error": str(exc)})
            return {"failed_node": node, "error": str(exc), "completed": False}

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
            logger.error("node_failed", node=node, case_id=case_id, error=str(exc))
            _emit({"kind": "NODE_FAILED", "node": node, "error": str(exc)})
            return {"failed_node": node, "error": str(exc), "completed": False}

        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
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
            req_amt = float(Decimal(state["requested_amount"]))
            txn_amt = float(Decimal(state.get("transaction_amount") or "0"))
            dec_out, usage = self._llm.run_decision(
                ticket_text=state.get("ticket_text", ""),
                requested_amount=req_amt,
                transaction_amount=txn_amt,
                customer_tier=state.get("customer_tier", "Standard"),
                validation_passed=bool(state.get("validation_valid", False)),
                validation_summary=state.get("validation_message", ""),
                policy_excerpts=state.get("policy_chunks", []),
            )
        except Exception as exc:
            logger.error("node_failed", node=node, case_id=case_id, error=str(exc))
            _emit({"kind": "NODE_FAILED", "node": node, "error": str(exc)})
            return {"failed_node": node, "error": str(exc), "completed": False}

        duration_ms = max(1, int((time.perf_counter() - t0) * 1000))
        rec_amount_str = f"{dec_out.recommended_amount:.2f}"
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

        return {
            "decision": dec_out.decision,
            "recommended_amount": rec_amount_str,
            "confidence": dec_out.confidence,
            "reasoning_summary": dec_out.reasoning_summary,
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
            req_amt = float(Decimal(state["requested_amount"]))
            txn_amt = float(Decimal(state.get("transaction_amount") or "0"))
            dec_obj = DecisionOutput(
                decision=state["decision"],  # type: ignore[arg-type]
                recommended_amount=float(Decimal(state["recommended_amount"])),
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
            logger.error("node_failed", node=node, case_id=case_id, error=str(exc))
            _emit({"kind": "NODE_FAILED", "node": node, "error": str(exc)})
            return {"failed_node": node, "error": str(exc), "completed": False}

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
            pep_res = self._cb.enforce_decision(
                tenant_id=tenant_id,
                case_id=case_id,
                decision=state["decision"],
                recommended_amount=state["recommended_amount"],
                confidence=float(state["confidence"]),
                risk_level=state["risk_level"],
                trace_id=trace_id,
            )
        except Exception as exc:
            logger.error("node_failed", node=node, case_id=case_id, error=str(exc))
            _emit({"kind": "NODE_FAILED", "node": node, "error": str(exc)})
            return {"failed_node": node, "error": str(exc), "completed": False}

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
        _emit({"kind": "NODE_STARTED", "node": node, "ts": _now_iso()})

        if not isinstance(resume_payload, dict):
            raise ValueError("Invalid HITL resume payload")

        # Enforce tenant, case, and decision-version binding
        resume_tenant = resume_payload.get("tenant_id")
        if resume_tenant and resume_tenant != state["tenant_id"]:
            raise PermissionError("Tenant mismatch during HITL resume")
        if resume_payload.get("case_id") != state["case_id"]:
            raise PermissionError("Case ID mismatch during HITL resume")

        # Verify decision has not changed since HITL was requested
        current_version = compute_decision_version(
            tenant_id=state["tenant_id"],
            case_id=state["case_id"],
            decision=state.get("decision", ""),
            recommended_amount=state.get("recommended_amount", "0"),
            confidence=float(state.get("confidence", 0.0)),
        )
        if current_version != expected_version:
            raise PermissionError("Decision mutated after escalation; prior human approval cannot authorize changed decision")

        bound_version = resume_payload.get("decision_version")
        if bound_version and bound_version != expected_version:
            raise PermissionError("Human approval bound to stale decision_version")

        decision = str(resume_payload.get("decision", "")).upper()
        reviewer = str(resume_payload.get("reviewer") or "Compliance Reviewer")
        comment = resume_payload.get("comment") or ""
        approved_amount_str = str(resume_payload.get("approved_amount") or state.get("recommended_amount") or "0")

        if decision == "APPROVED":
            try:
                approved_dec = Decimal(approved_amount_str)
                txn_dec = Decimal(state.get("transaction_amount") or "0")
            except InvalidOperation as exc:
                raise ValueError(f"Invalid approved_amount: {approved_amount_str}") from exc
            if approved_dec <= 0:
                raise ValueError("Approved amount must be strictly positive")
            if txn_dec > 0 and approved_dec > txn_dec:
                raise ValueError(
                    f"Approved amount {approved_dec} exceeds verified transaction amount {txn_dec}"
                )

            output: dict[str, Any] = {
                "reviewer": reviewer,
                "decision": "APPROVED",
                "approvedAmount": float(approved_dec),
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
                "human_approved_amount": f"{approved_dec:.2f}",
                "human_comment": comment,
                "human_decision_version": expected_version,
            }

        # REJECTED (fail-closed for anything other than explicit APPROVED)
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
        if pep_verdict != "ALLOW" and human_decision != "APPROVED":
            err = f"Execution refused: unauthorized state (pep_verdict={pep_verdict}, human_decision={human_decision})"
            _emit({"kind": "NODE_FAILED", "node": node, "error": err})
            return {"failed_node": node, "error": err, "completed": False}

        # Guard: never duplicate committed refund execution
        if state.get("refund_status") == "SUCCESS" and state.get("completed"):
            return {"final_verdict": "ALLOW", "completed": True}

        if human_decision == "APPROVED":
            payout_str = state.get("human_approved_amount") or state.get("recommended_amount") or "0"
        else:
            payout_str = state.get("recommended_amount") or state.get("requested_amount") or "0"

        idempotency_key = f"refund:{case_id}"
        try:
            ref_res = self._cb.execute_refund(
                tenant_id=tenant_id,
                case_id=case_id,
                amount=payout_str,
                idempotency_key=idempotency_key,
                trace_id=trace_id,
            )
        except Exception as exc:
            logger.error("node_failed", node=node, case_id=case_id, error=str(exc))
            _emit({"kind": "NODE_FAILED", "node": node, "error": str(exc)})
            return {"failed_node": node, "error": str(exc), "refund_status": "FAILED", "completed": False}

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
        payout_float = float(Decimal(payout_str))
        output = {
            "refundRef": ref_res.gateway_ref or "SUCCESS",
            "gatewayStatus": "SUCCESS",
            "amount": payout_float,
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
