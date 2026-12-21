"""Main entrypoint for the ResolvOS Python LangGraph gRPC server."""

from __future__ import annotations

import signal
import sys
import threading

from resolvos_engine.callback.client import GrpcBackendCallbackClient
from resolvos_engine.config import get_settings
from resolvos_engine.llm.client import LLMConfigurationError, build_llm_client
from resolvos_engine.logging_setup import configure_logging, get_logger
from resolvos_engine.server.auth import ServiceAuthError, require_service_token
from resolvos_engine.server.grpc_server import ResolutionEngineServicer, build_grpc_server
from resolvos_engine.workflow.checkpointer import build_checkpointer
from resolvos_engine.workflow.graph import build_resolution_graph
from resolvos_engine.workflow.nodes import WorkflowNodes
from resolvos_engine.workflow.runner import WorkflowRunner


def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = get_logger(__name__)

    try:
        service_token = require_service_token(settings.service_auth_token)
        llm_client = build_llm_client(settings)
    except (ServiceAuthError, LLMConfigurationError) as exc:
        logger.error("invalid_configuration", error=str(exc))
        return 2

    callback_client = GrpcBackendCallbackClient(
        target=settings.backend_callback_target,
        service_token=service_token,
        timeout_seconds=settings.callback_timeout_seconds,
        max_retries=settings.callback_max_retries,
    )
    checkpointer, sqlite_conn = build_checkpointer(settings)

    nodes = WorkflowNodes(
        callback_client=callback_client,
        llm_client=llm_client,
        top_k=settings.retrieval_top_k,
    )
    graph = build_resolution_graph(nodes=nodes, checkpointer=checkpointer)
    runner = WorkflowRunner(graph=graph)

    servicer = ResolutionEngineServicer(
        resolve_handler=runner.resolve,
        resume_handler=runner.resume,
    )
    server, port = build_grpc_server(settings, servicer)
    server.start()

    logger.info(
        "resolvos_engine_started",
        host=settings.grpc_host,
        port=port,
        backend_callback_target=settings.backend_callback_target,
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        checkpoint_backend=settings.checkpoint_backend,
    )

    stop_event = threading.Event()

    def _shutdown(signum, frame):  # noqa: ARG001
        logger.info("resolvos_engine_stopping", signal=signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        stop_event.wait()
    finally:
        server.stop(grace=5).wait()  # running cases still need the clients below
        callback_client.close()
        if sqlite_conn is not None:
            sqlite_conn.close()
        logger.info("resolvos_engine_stopped")

    return 0


if __name__ == "__main__":
    sys.exit(main())
