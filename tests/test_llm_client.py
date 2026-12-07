"""Tests for centralized LLM client: structured validation, retries, and zero Ollama fallback."""

from __future__ import annotations

import json

import httpx
import pytest

from resolvos_engine.config import EngineSettings
from resolvos_engine.llm.client import LLMInferenceError, OpenAICompatibleLLMClient


def test_requires_api_key_when_hosted_provider_configured():
    settings = EngineSettings(LLM_PROVIDER="openai", LLM_API_KEY="")
    with pytest.raises(LLMInferenceError, match="Refusing to fall back"):
        OpenAICompatibleLLMClient(settings)


def test_retries_transient_429_and_validates_structured_json():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "rate_limited"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "decision": "APPROVE_REFUND",
                                    "recommended_amount": 2500.0,
                                    "confidence": 0.92,
                                    "reasoning_summary": "Supported by clause 4.2.",
                                    "cited_chunk_ids": ["chk-1"],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
            },
        )

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(base_url="https://api.openai.com/v1", transport=transport)
    settings = EngineSettings(
        LLM_PROVIDER="openai",
        LLM_API_KEY="sk-test",
        LLM_MAX_RETRIES=2,
    )
    client = OpenAICompatibleLLMClient(settings, http_client=http_client)

    out, usage = client.run_decision(
        ticket_text="Failed UPI",
        requested_amount=2500.0,
        transaction_amount=2500.0,
        customer_tier="Premium",
        validation_passed=True,
        validation_summary="OK",
        policy_excerpts=[{"chunkId": "chk-1", "excerpt": "UPI reversal"}],
    )
    assert calls["n"] == 2
    assert out.decision == "APPROVE_REFUND"
    assert out.recommended_amount == 2500.0
    assert usage.total_tokens == 130


def test_malformed_llm_output_retries_and_raises_without_fallback():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            # Invalid enum & negative amount
                            "content": json.dumps(
                                {
                                    "decision": "FREE_MONEY",
                                    "recommended_amount": -100,
                                    "confidence": 2.5,
                                    "reasoning_summary": "",
                                }
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(base_url="https://api.openai.com/v1", transport=transport)
    settings = EngineSettings(
        LLM_PROVIDER="openai",
        LLM_API_KEY="sk-test",
        LLM_MAX_RETRIES=1,
    )
    client = OpenAICompatibleLLMClient(settings, http_client=http_client)

    with pytest.raises(LLMInferenceError, match="failed after 2 attempts"):
        client.run_decision(
            ticket_text="test",
            requested_amount=100.0,
            transaction_amount=100.0,
            customer_tier="Standard",
            validation_passed=True,
            validation_summary="OK",
            policy_excerpts=[],
        )
    assert calls["n"] == 2


def test_ollama_provider_routes_per_agent_models():
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        if body["model"] == "qwen2.5:3b":
            payload = {"intent": "refund_request", "entities": {"amount": 2500.0, "reason": "failed"}, "confidence": 0.9, "summary": "ok"}
        elif body["model"] == "qwen2.5:7b":
            payload = {"decision": "APPROVE_REFUND", "recommended_amount": 2500.0, "confidence": 0.9, "reasoning_summary": "ok", "cited_chunk_ids": []}
        else:
            payload = {"risk_level": "LOW", "risk_score": 0.1, "risk_factors": ["ok"], "summary": "low"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    client = OpenAICompatibleLLMClient(
        EngineSettings(
            LLM_PROVIDER="ollama",
            LLM_INTAKE_MODEL="qwen2.5:3b",
            LLM_DECISION_MODEL="qwen2.5:7b",
            LLM_RISK_MODEL="mistral:7b",
        ),
        http_client=httpx.Client(base_url="http://localhost:11434/v1", transport=httpx.MockTransport(handler)),
    )
    _, _ = client.run_intake("failed", 2500.0)
    dec, _ = client.run_decision("failed", 2500.0, 2500.0, "Premium", True, "OK", [])
    _, _ = client.run_risk("failed", 2500.0, 2500.0, 1, True, dec)
    assert seen_models == ["qwen2.5:3b", "qwen2.5:7b", "mistral:7b"]
    assert client.model_config_dict["model"] == "intake=qwen2.5:3b,decision=qwen2.5:7b,risk=mistral:7b"
