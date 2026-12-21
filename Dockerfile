FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv==0.13.1

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# --frozen: install exactly what uv.lock pins, never re-resolve.
RUN uv sync --frozen --no-dev --no-editable --no-cache \
    && useradd --system --uid 10001 --no-create-home resolvos \
    && install -d -o resolvos /app/.data

# GRPC_HOST: the code default is loopback, which is unreachable from outside a container.
# SERVICE_AUTH_TOKEN and LLM_* are supplied at run time, never baked into the image.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    GRPC_HOST=0.0.0.0 \
    GRPC_PORT=50051 \
    CHECKPOINT_BACKEND=sqlite \
    CHECKPOINT_SQLITE_PATH=/app/.data/checkpoints.db

USER resolvos

# Cases paused for human review live here; mount a named volume to keep them.
VOLUME ["/app/.data"]

EXPOSE 50051

CMD ["resolvos-engine"]
