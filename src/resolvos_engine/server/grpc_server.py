"""gRPC server implementing resolvos.engine.v1.ResolutionEngine."""

from __future__ import annotations

from concurrent import futures
from typing import Callable, Iterable

import grpc
import structlog

from resolvos_engine.config import EngineSettings
from resolvos_engine.logging_setup import get_logger
from resolvos_engine.proto.resolvos.engine.v1 import engine_pb2, engine_pb2_grpc

logger = get_logger(__name__)


def _extract_metadata(context: grpc.ServicerContext | None) -> dict[str, str]:
    if context is None:
        return {}
    meta: dict[str, str] = {}
    for key, value in context.invocation_metadata() or ():
        meta[key.lower()] = str(value)
    return meta


class ResolutionEngineServicer(engine_pb2_grpc.ResolutionEngineServicer):
    """Streams EngineEvent frames for Resolve and Resume RPCs."""

    def __init__(
        self,
        resolve_handler: Callable[
            [engine_pb2.ResolveCaseRequest, dict[str, str]], Iterable[engine_pb2.EngineEvent]
        ]
        | None = None,
        resume_handler: Callable[
            [engine_pb2.ResumeCaseRequest, dict[str, str]], Iterable[engine_pb2.EngineEvent]
        ]
        | None = None,
    ) -> None:
        self._resolve_handler = resolve_handler
        self._resume_handler = resume_handler

    def Resolve(
        self,
        request: engine_pb2.ResolveCaseRequest,
        context: grpc.ServicerContext,
    ) -> Iterable[engine_pb2.EngineEvent]:
        meta = _extract_metadata(context)
        trace_id = request.trace_id or meta.get("trace_id") or meta.get("x-trace-id", "")
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            rpc="Resolve",
            tenant_id=request.tenant_id,
            case_id=request.case_id,
            trace_id=trace_id,
        )

        if not request.tenant_id or not request.case_id:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "tenant_id and case_id are required",
            )

        if self._resolve_handler is None:
            context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "Resolve workflow handler not configured",
            )

        try:
            for event in self._resolve_handler(request, meta):
                if context.is_active():
                    yield event
                else:
                    logger.warning("grpc_client_cancelled_resolve")
                    break
        except grpc.RpcError:
            raise
        except ValueError as exc:
            logger.warning("resolve_invalid_argument", error=str(exc))
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except PermissionError as exc:
            logger.warning("resolve_permission_denied", error=str(exc))
            context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))
        except Exception as exc:
            logger.exception("resolve_internal_error", error=str(exc))
            context.abort(grpc.StatusCode.INTERNAL, f"Engine resolve error: {exc}")
        finally:
            structlog.contextvars.clear_contextvars()

    def Resume(
        self,
        request: engine_pb2.ResumeCaseRequest,
        context: grpc.ServicerContext,
    ) -> Iterable[engine_pb2.EngineEvent]:
        meta = _extract_metadata(context)
        trace_id = request.trace_id or meta.get("trace_id") or meta.get("x-trace-id", "")
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            rpc="Resume",
            case_id=request.case_id,
            trace_id=trace_id,
            tenant_id=meta.get("tenant_id") or meta.get("x-tenant-id", ""),
        )

        if not request.case_id or not request.decision:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "case_id and decision are required",
            )

        if self._resume_handler is None:
            context.abort(
                grpc.StatusCode.UNIMPLEMENTED,
                "Resume workflow handler not configured",
            )

        try:
            for event in self._resume_handler(request, meta):
                if context.is_active():
                    yield event
                else:
                    logger.warning("grpc_client_cancelled_resume")
                    break
        except grpc.RpcError:
            raise
        except KeyError as exc:
            logger.warning("resume_not_found", error=str(exc))
            context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except ValueError as exc:
            logger.warning("resume_invalid_state", error=str(exc))
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except PermissionError as exc:
            logger.warning("resume_permission_denied", error=str(exc))
            context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))
        except Exception as exc:
            logger.exception("resume_internal_error", error=str(exc))
            context.abort(grpc.StatusCode.INTERNAL, f"Engine resume error: {exc}")
        finally:
            structlog.contextvars.clear_contextvars()


def build_grpc_server(
    settings: EngineSettings,
    servicer: ResolutionEngineServicer,
) -> tuple[grpc.Server, int]:
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=settings.grpc_max_workers),
    )
    engine_pb2_grpc.add_ResolutionEngineServicer_to_server(servicer, server)
    bound_port = server.add_insecure_port(f"{settings.grpc_host}:{settings.grpc_port}")
    if bound_port == 0:
        raise RuntimeError(f"Failed to bind gRPC server on {settings.grpc_host}:{settings.grpc_port}")
    return server, bound_port
