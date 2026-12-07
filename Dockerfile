FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src

RUN uv venv /app/.venv \
    && . /app/.venv/bin/activate \
    && uv pip install --no-cache .

ENV PATH="/app/.venv/bin:$PATH" \
    GRPC_HOST=0.0.0.0 \
    GRPC_PORT=50051 \
    CHECKPOINT_BACKEND=sqlite \
    CHECKPOINT_SQLITE_PATH=/app/.data/checkpoints.db

EXPOSE 50051

CMD ["resolvos-engine"]
