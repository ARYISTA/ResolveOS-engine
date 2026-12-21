"""Tests for centralized LLM client: structured validation, retries, and zero Ollama fallback."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal

import httpx
import pytest

from resolvos_engine.config import EngineSettings
from resolvos_engine.llm.client import (
    LLMConfigurationError,
    LLMInferenceError,
    LLMOutputError,
    LLMProviderError,
    MockLLMClient,
    OpenAICompatibleLLMClient,
    build_llm_client,
)
from resolvos_engine.workflow.nodes import WorkflowNodes
from tests.conftest import FakeBackendCallbackClient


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


def _hosted(handler, **settings) -> OpenAICompatibleLLMClient:
    return OpenAICompatibleLLMClient(
        EngineSettings(LLM_PROVIDER="openai", LLM_API_KEY="sk-secret", **{"LLM_MAX_RETRIES": 0, **settings}),
        http_client=httpx.Client(base_url="https://api.openai.com/v1", transport=httpx.MockTransport(handler)),
    )


def _raises(exc: Exception):
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    return handler


_BODY = "upstream said: invalid key sk-secret"


@pytest.mark.parametrize(
    ("handler", "kind"),
    [
        (_raises(httpx.ReadTimeout("slow sk-secret")), "timeout"),
        (_raises(httpx.ConnectError("refused sk-secret")), "connection"),
        (lambda r: httpx.Response(429, text=_BODY), "rate_limited"),
        (lambda r: httpx.Response(503, text=_BODY), "http_503"),
        (lambda r: httpx.Response(401, text=_BODY), "http_401"),
        (lambda r: httpx.Response(302, text=_BODY), "http_302"),
        (lambda r: httpx.Response(200, text=_BODY), "bad_response"),
        (lambda r: httpx.Response(200, json={"error": _BODY}), "bad_response"),
    ],
)
def test_infrastructure_failures_are_typed_and_leak_nothing(handler, kind: str):
    with pytest.raises(LLMProviderError) as info:
        _hosted(handler).run_intake("t", Decimal("1.00"))
    assert info.value.kind == kind
    assert "sk-secret" not in str(info.value)
    assert "upstream" not in str(info.value)


@pytest.mark.parametrize("content", [None, "not json", "[]", '{"intent": "customer wrote sk-secret"}'])
def test_bad_model_output_is_not_an_infrastructure_failure(content):
    handler = lambda r: httpx.Response(200, json={"choices": [{"message": {"content": content}}]})  # noqa: E731
    with pytest.raises(LLMOutputError) as info:
        _hosted(handler).run_intake("t", Decimal("1.00"))
    assert "sk-secret" not in str(info.value)


def test_non_transient_http_error_is_not_retried():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401)

    with pytest.raises(LLMProviderError):
        _hosted(handler, LLM_MAX_RETRIES=2).run_intake("t", Decimal("1.00"))
    assert len(calls) == 1


@pytest.mark.parametrize(
    "settings",
    [
        {"LLM_PROVIDER": "openai", "LLM_API_KEY": "  "},
        {"LLM_PROVIDER": "openai", "LLM_API_KEY": "k", "LLM_BASE_URL": ""},
        {"LLM_PROVIDER": "openai", "LLM_API_KEY": "k", "LLM_BASE_URL": "api.example.com/v1"},
        {"LLM_PROVIDER": "openai", "LLM_API_KEY": "k", "LLM_MODEL": " "},
        # Would otherwise send another provider's key to api.openai.com.
        {"LLM_PROVIDER": "openai_compatible", "LLM_API_KEY": "k"},
    ],
)
def test_incomplete_hosted_configuration_is_refused_at_startup(settings, monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    with pytest.raises(LLMConfigurationError):
        build_llm_client(EngineSettings(**settings))


def test_recorded_model_metadata_is_not_invented():
    body = {
        "model": "gpt-4o-mini-2024-07-18",
        "choices": [{"message": {"content": json.dumps({"intent": "i", "confidence": 0.5, "summary": "s"})}}],
        "usage": None,
    }
    client = _hosted(lambda r: httpx.Response(200, json=body), LLM_MODEL_VERSION="")
    config = client.model_config_dict
    assert (config["provider"], config["model"], config["version"]) == ("openai", "gpt-4o-mini", "unspecified")
    assert config["date"] == datetime.now(timezone.utc).date().isoformat()

    _, usage = client.run_intake("t", Decimal("1.00"))
    assert usage.served_model == "gpt-4o-mini-2024-07-18"


def test_default_model_version_is_not_claimed_for_other_models(monkeypatch):
    monkeypatch.delenv("LLM_MODEL_VERSION", raising=False)
    assert EngineSettings(LLM_PROVIDER="ollama", LLM_MODEL="qwen2.5:7b").llm_model_version == ""


def test_decision_records_the_model_the_provider_served():
    class Served(MockLLMClient):
        def run_decision(self, **kw):
            out, usage = super().run_decision(**kw)
            return out, usage.model_copy(update={"served_model": "gpt-4o-mini-2024-07-18"})

    nodes = WorkflowNodes(FakeBackendCallbackClient(), Served(EngineSettings(LLM_PROVIDER="mock")))
    state = {
        "tenant_id": "t", "case_id": "c", "requested_amount": "1.00", "transaction_amount": "1.00",
        "policy_chunks": [{"chunkId": "chk-1", "excerpt": "e"}],
        "model_config": {"provider": "openai", "model": "gpt-4o-mini", "version": "unspecified", "date": "d"},
    }
    assert nodes.decision(state)["model_config"]["version"] == "gpt-4o-mini-2024-07-18"


def test_provider_must_be_chosen_explicitly(monkeypatch):
    """A deployment that forgets LLM_PROVIDER must not quietly run the fixed-rule mock."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    with pytest.raises(LLMConfigurationError, match="LLM_PROVIDER"):
        build_llm_client(EngineSettings())
    assert isinstance(build_llm_client(EngineSettings(LLM_PROVIDER="mock")), MockLLMClient)


def test_non_ascii_api_key_is_refused_without_echoing_it():
    with pytest.raises(LLMConfigurationError) as info:
        build_llm_client(EngineSettings(LLM_PROVIDER="openai", LLM_API_KEY="sk-é-secret"))
    assert "secret" not in str(info.value)
