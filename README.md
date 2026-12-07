# ResolvOS Engine (`resolvos-engine`)

Python **LangGraph** orchestration engine for ResolvOS. It executes the 8-stage dispute resolution workflow (`INTAKE` → `VALIDATION` → `POLICY_RETRIEVAL` → `DECISION` → `RISK` → `ENFORCEMENT` → `HUMAN_REVIEW` → `EXECUTION`), persists durable HITL checkpoints, calls configured LLM providers with strict Pydantic output validation, and delegates all authoritative database, policy enforcement, and refund execution operations back to Spring Boot over gRPC (`BackendCallback`).

---

## Trust & Safety Model

- **Python LangGraph (`resolvos-engine`)**: Workflow orchestration, structured LLM inference (`INTAKE`, `DECISION`, `RISK`), durable HITL pause/resume (`interrupt()` / `Command(resume=...)`). Never connects directly to ResolvOS PostgreSQL financial tables.
- **Spring Boot (`ResolveOS-be`)**: Sole authority for authentication, PostgreSQL Row-Level Security (RLS), case/transaction validation, `pgvector` policy retrieval, deterministic 7-rule `PolicyEnforcementPoint`, idempotent `RefundService`, and append-only `audit_logs`.

---

## Prerequisites

- Python `3.12+`
- [`uv`](https://docs.astral.sh/uv/) (`0.13+`)
- Running PostgreSQL 16 + `pgvector` and `ResolveOS-be` with `--spring.profiles.active=dev,grpc,demo` (for full gRPC mode)

---

## Setup & Stub Generation

```powershell
cd ResolveOS-engine
uv venv --python 3.12
uv pip install -e ".[dev]"

# Regenerate Python protobuf/gRPC stubs from ../ResolveOS-be/proto
uv run python scripts/gen_protos.py
```

---

## Environment Variables

Copy `.env.example` to `.env`:

| Variable | Default | Description |
| --- | --- | --- |
| `GRPC_HOST` | `0.0.0.0` | Bind address for `ResolutionEngine` gRPC server |
| `GRPC_PORT` | `50051` | Port for `ResolutionEngine` gRPC server |
| `GRPC_MAX_WORKERS` | `16` | Thread pool size for gRPC server |
| `BACKEND_CALLBACK_TARGET` | `localhost:9090` | Spring Boot `BackendCallback` gRPC target (`host:port`) |
| `CALLBACK_TIMEOUT_SECONDS` | `10.0` | Per-callback gRPC deadline |
| `CALLBACK_MAX_RETRIES` | `2` | Bounded retries for transient `UNAVAILABLE`/`DEADLINE_EXCEEDED` on read callbacks |
| `LLM_PROVIDER` | `mock` | `openai`, `openai_compatible`, `ollama`, or `mock` (hosted providers never fall back to Ollama on failure) |
| `LLM_MODEL` | `gpt-4o-mini` | Default model identifier |
| `LLM_INTAKE_MODEL` | *(empty)* | Optional model override for `INTAKE` agent (defaults to `LLM_MODEL`) |
| `LLM_DECISION_MODEL` | *(empty)* | Optional model override for `DECISION` agent (defaults to `LLM_MODEL`) |
| `LLM_RISK_MODEL` | *(empty)* | Optional model override for `RISK` agent (defaults to `LLM_MODEL`) |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible base URL (auto-defaults to `http://localhost:11434/v1` when `LLM_PROVIDER=ollama`) |
| `LLM_API_KEY` | *(empty)* | Required when `LLM_PROVIDER` is `openai` or `openai_compatible` |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `LLM_TIMEOUT_SECONDS` | `30.0` | Per-LLM HTTP request timeout |
| `LLM_MAX_RETRIES` | `2` | Bounded retries for 429/5xx/malformed structured JSON |
| `LLM_MODEL_VERSION` | `2024-07-18` | Recorded in `FinalDecisionEvent.model_config` and `ai_runs` |
| `CHECKPOINT_BACKEND` | `sqlite` | `sqlite` (durable across restarts) or `memory` (ephemeral tests) |
| `CHECKPOINT_SQLITE_PATH` | `.data/checkpoints.db` | SQLite checkpoint database file (WAL enabled) |
| `RETRIEVAL_TOP_K` | `4` | Default `top_k` passed to `BackendCallback.SearchPolicyChunks` |
| `LOG_LEVEL` | `INFO` | Structured JSON log level |

---

## Running Locally

1. Start PostgreSQL (`ResolveOS-be/docker-compose.yml`):
   ```powershell
   cd ResolveOS-be
   docker compose up -d postgres
   ```
2. Start the Python LangGraph engine:
   ```powershell
   cd ResolveOS-engine
   uv run resolvos-engine
   ```
3. Start Spring Boot with the `grpc` profile (load `ResolveOS-be/.env` first):
   ```powershell
   cd ResolveOS-be
   mvn spring-boot:run "-Dspring-boot.run.profiles=dev,grpc,demo"
   ```
   *(To run without the Python engine, omit `grpc` and use `-Dspring-boot.run.profiles=dev,sim,demo`.)*
4. Start Next.js (`ResolveOS`):
   ```powershell
   cd ResolveOS
   npm run dev
   ```
   Open `http://localhost:3000/settings` and switch mode to **Live**.

---

## Running Tests

```powershell
cd ResolveOS-engine
uv run pytest -v
```
