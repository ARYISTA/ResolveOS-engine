"""Centralized configuration for the ResolvOS Python LangGraph engine."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


OPENAI_BASE_URL = "https://api.openai.com/v1"


class EngineSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # gRPC Server & Backend Callback Client
    # Loopback by default. A container must set GRPC_HOST=0.0.0.0 to be reachable.
    grpc_host: str = Field(default="127.0.0.1", alias="GRPC_HOST")
    grpc_port: int = Field(default=50051, alias="GRPC_PORT")
    grpc_max_workers: int = Field(default=16, alias="GRPC_MAX_WORKERS")
    # Same value in Spring; checked by server/auth.py at startup.
    service_auth_token: SecretStr = Field(default=SecretStr(""), alias="SERVICE_AUTH_TOKEN")
    backend_callback_target: str = Field(default="localhost:9090", alias="BACKEND_CALLBACK_TARGET")
    callback_timeout_seconds: float = Field(default=10.0, alias="CALLBACK_TIMEOUT_SECONDS")
    callback_max_retries: int = Field(default=2, alias="CALLBACK_MAX_RETRIES")

    # LLM Configuration (no silent fallback to Ollama or another provider)
    # No default: forgetting it must not quietly run the fixed-rule mock (checked at startup).
    llm_provider: Literal["openai", "openai_compatible", "ollama", "mock"] | None = Field(
        default=None, alias="LLM_PROVIDER"
    )
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    llm_intake_model: str = Field(default="", alias="LLM_INTAKE_MODEL")
    llm_decision_model: str = Field(default="", alias="LLM_DECISION_MODEL")
    llm_risk_model: str = Field(default="", alias="LLM_RISK_MODEL")
    llm_base_url: str = Field(default=OPENAI_BASE_URL, alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_timeout_seconds: float = Field(default=30.0, alias="LLM_TIMEOUT_SECONDS")
    llm_max_retries: int = Field(default=2, alias="LLM_MAX_RETRIES")
    # Blank: the model name reported by the provider is recorded instead.
    llm_model_version: str = Field(default="", alias="LLM_MODEL_VERSION")

    def intake_model(self) -> str:
        return self.llm_intake_model.strip() or self.llm_model

    def decision_model(self) -> str:
        return self.llm_decision_model.strip() or self.llm_model

    def risk_model(self) -> str:
        return self.llm_risk_model.strip() or self.llm_model

    # Durable LangGraph Checkpointing
    checkpoint_backend: Literal["sqlite", "memory"] = Field(
        default="sqlite", alias="CHECKPOINT_BACKEND"
    )
    checkpoint_sqlite_path: str = Field(
        default=".data/checkpoints.db", alias="CHECKPOINT_SQLITE_PATH"
    )

    # Retrieval
    retrieval_top_k: int = Field(default=4, alias="RETRIEVAL_TOP_K")

    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")


@lru_cache
def get_settings() -> EngineSettings:
    return EngineSettings()
