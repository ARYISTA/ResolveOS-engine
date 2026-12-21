# ResolvOS Engine (`resolvos-engine`)

Python **LangGraph** orchestration engine for ResolvOS. It executes the 8-stage dispute resolution workflow (`INTAKE` → `VALIDATION` → `POLICY_RETRIEVAL` → `DECISION` → `RISK` → `ENFORCEMENT` → `HUMAN_REVIEW` → `EXECUTION`), persists durable HITL checkpoints, calls configured LLM providers with strict Pydantic output validation, and delegates all authoritative database, policy enforcement, and refund execution operations back to Spring Boot over gRPC (`BackendCallback`).

---

## Trust & Safety Model

- **Python LangGraph (`resolvos-engine`)**: Workflow orchestration, structured LLM inference (`INTAKE`, `DECISION`, `RISK`), durable HITL pause/resume (`interrupt()` / `Command(resume=...)`). Never connects directly to ResolvOS PostgreSQL financial tables.
- **Spring Boot (`ResolveOS-be`)**: Sole authority for authentication, PostgreSQL Row-Level Security (RLS), case/transaction validation, `pgvector` policy retrieval, deterministic 7-rule `PolicyEnforcementPoint`, idempotent `RefundService`, and append-only `audit_logs`.

### Guarantees

- **Amounts**: Decimals and plain strings. `ExecuteRefund` receives the exact amount sent to `EnforceDecision`, or the exact human-approved amount after `ESCALATE`. Node output JSON keeps amounts as numbers for Spring and the frontend.
- **Evidence**: with no retrieved clause the model is not called. With no clause, a cited clause that was not retrieved, or a refund without a citation, `DECISION` returns `NEEDS_INFO` with amount `0.00` and confidence `0`. On `ALLOW`, `EXECUTION` pays only `APPROVE_REFUND` or `PARTIAL_REFUND`.
- **Failures**: invalid model output and unknown verdicts fail the node. `NodeFailed` errors never contain provider responses, keys or stack details; provider failures (timeout, connection, HTTP status) read differently from invalid model output.
- **Repeats**: `Resolve` on a paused case repeats `HitlRequired` without calling the model. `Resolve` or `Resume` after a failed `EXECUTION` sends the same authorised amount again. A completed case returns its final decision.
- **Service token**: both directions send `x-resolvos-service-token`. `Resolve`/`Resume` answer `UNAUTHENTICATED` without it. The token is sent in clear text, so use TLS or a private network between hosts.

`Resume` status codes: `NOT_FOUND` (no checkpoint for this tenant and case), `INVALID_ARGUMENT` (decision is not `APPROVED`/`REJECTED`, or the approved amount is missing, not positive, has more than 2 decimals, or exceeds the transaction), `FAILED_PRECONDITION` (not paused, or already approved with another decision or amount), `PERMISSION_DENIED` (no tenant, or the decision changed after escalation).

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
| `GRPC_HOST` | `127.0.0.1` | Bind address for `ResolutionEngine` gRPC server. A container must set `0.0.0.0` (the Dockerfile does) |
| `GRPC_PORT` | `50051` | Port for `ResolutionEngine` gRPC server |
| `GRPC_MAX_WORKERS` | `16` | Thread pool size for gRPC server |
| `BACKEND_CALLBACK_TARGET` | `localhost:9090` | Spring Boot `BackendCallback` gRPC target (`host:port`) |
| `SERVICE_AUTH_TOKEN` | *(empty)* | **Required.** At least 32 printable ASCII characters without spaces, the same value as in Spring. The engine refuses to start without it |
| `CALLBACK_TIMEOUT_SECONDS` | `10.0` | Per-callback gRPC deadline |
| `CALLBACK_MAX_RETRIES` | `2` | Bounded retries of every callback on `UNAVAILABLE`/`DEADLINE_EXCEEDED` (`ExecuteRefund` too: Spring is idempotent per ticket) |
| `LLM_PROVIDER` | *(none)* | **Required.** `openai`, `openai_compatible`, `ollama`, or `mock` (fixed rules, for tests and demos). The engine refuses to start when it is unset. Hosted providers never fall back to Ollama |
| `LLM_MODEL` | `gpt-4o-mini` | Default model identifier |
| `LLM_INTAKE_MODEL` | *(empty)* | Optional model override for `INTAKE` agent (defaults to `LLM_MODEL`) |
| `LLM_DECISION_MODEL` | *(empty)* | Optional model override for `DECISION` agent (defaults to `LLM_MODEL`) |
| `LLM_RISK_MODEL` | *(empty)* | Optional model override for `RISK` agent (defaults to `LLM_MODEL`) |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible base URL. Must be set for `openai_compatible` (auto-defaults to `http://localhost:11434/v1` when `LLM_PROVIDER=ollama`) |
| `LLM_API_KEY` | *(empty)* | Required when `LLM_PROVIDER` is `openai` or `openai_compatible` |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `LLM_TIMEOUT_SECONDS` | `30.0` | Per-LLM HTTP request timeout |
| `LLM_MAX_RETRIES` | `2` | Bounded retries for 429/5xx/malformed structured JSON |
| `LLM_MODEL_VERSION` | *(empty)* | Recorded in `FinalDecisionEvent.model_config` and `ai_runs`. When empty, the model name reported by the provider is recorded, or `unspecified` |
| `CHECKPOINT_BACKEND` | `sqlite` | `sqlite` (durable across restarts) or `memory` (ephemeral tests) |
| `CHECKPOINT_SQLITE_PATH` | `.data/checkpoints.db` | SQLite checkpoint database file (WAL, `synchronous=FULL`) |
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

## Docker

```powershell
docker build -t resolvos-engine .
docker run --env-file .env -e GRPC_HOST=0.0.0.0 -v resolvos-checkpoints:/app/.data -p 127.0.0.1:50051:50051 resolvos-engine
```

`-e GRPC_HOST=0.0.0.0` overrides the loopback value from `.env`. Set `BACKEND_CALLBACK_TARGET` to an address the container can reach. The image runs as a non-root user and installs the versions pinned in `uv.lock`. Keep the volume: it holds the cases paused for review.

---

## Running Tests

```powershell
cd ResolveOS-engine
uv run pytest -v
```
