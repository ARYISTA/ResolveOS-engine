"""Shared service token with which Spring and the engine identify themselves to each other.

Without it, anyone who can reach the engine port could resume a case. The token is sent as is:
across hosts, gRPC also needs TLS.
"""

from __future__ import annotations

import hmac
from typing import Callable

import grpc
from pydantic import SecretStr

TOKEN_METADATA_KEY = "x-resolvos-service-token"
MIN_TOKEN_LENGTH = 32
_HEALTH_PREFIX = "/grpc.health.v1.Health/"


class ServiceAuthError(RuntimeError):
    """SERVICE_AUTH_TOKEN is missing or cannot be used. The message never contains the token."""


def require_service_token(token: SecretStr) -> str:
    value = token.get_secret_value()
    # gRPC metadata carries printable ASCII only, and may trim spaces.
    usable = value.isascii() and value.isprintable() and " " not in value
    if len(value) < MIN_TOKEN_LENGTH or not usable:
        raise ServiceAuthError(
            f"SERVICE_AUTH_TOKEN must be set to at least {MIN_TOKEN_LENGTH} printable ASCII characters "
            "without spaces, the same value as in Spring."
        )
    return value


class ServiceTokenInterceptor(grpc.ServerInterceptor):
    """Answers UNAUTHENTICATED before a handler runs. Only the standard health service is open."""

    def __init__(self, token: str) -> None:
        self._token = token.encode("ascii")

        def reject(request, context: grpc.ServicerContext):
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "Missing or invalid service token")

        self._reject_unary = grpc.unary_unary_rpc_method_handler(reject)
        self._reject_stream = grpc.unary_stream_rpc_method_handler(reject)

    def intercept_service(
        self,
        continuation: Callable[[grpc.HandlerCallDetails], grpc.RpcMethodHandler | None],
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler | None:
        if handler_call_details.method.startswith(_HEALTH_PREFIX) or self._authenticated(handler_call_details):
            return continuation(handler_call_details)
        handler = continuation(handler_call_details)
        return self._reject_stream if handler is not None and handler.response_streaming else self._reject_unary

    def _authenticated(self, details: grpc.HandlerCallDetails) -> bool:
        given = [value for key, value in details.invocation_metadata or () if key == TOKEN_METADATA_KEY]
        return len(given) == 1 and hmac.compare_digest(str(given[0]).encode("utf-8"), self._token)
