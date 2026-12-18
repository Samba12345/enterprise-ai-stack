# Enterprise AI Stack

Reference architecture and modular runtime (`L1`–`L10`) for production LLM applications. Application layers isolate behind an OpenAI-compatible HTTP gateway boundary, persist operational state in PostgreSQL + `pgvector`, and support deterministic offline verification via a local mock server (`infra/mock_llm`).

---

## 1. Architecture Principles & Non-Goals

- **Strict Gateway Boundary:** Application code (`stack/`, `app/`) never imports provider SDKs (`openai`, `anthropic`, `litellm`). All completions and embeddings traverse `GATEWAY_URL` over standard OpenAI HTTP so model providers and gateways remain swappable without application changes.
- **Fail-Closed Data Access & Tenant Isolation:**
  - Document ACLs (`allowed_roles`) are pre-filtered in SQL (`hybrid_rrf_search`) *before* vector/FTS ranking so unauthorized records never enter reranking or model context.
  - Semantic cache entries (`SemanticCache`) are partitioned by `(tenant_id, tier)` with TTL expiration.
  - Telemetry spans redact prompt/completion content (`sha256` + length only) unless `OTEL_CAPTURE_CONTENT=true`.
- **Bounded Execution & Idempotent Mutations:** Orchestrator loops enforce `max_steps`. Mutating tools require RBAC authorization, human-in-the-loop (HITL) approval checkpoints, and SHA-256 request-digest-checked `idempotency_key` enforcement (`409` conflict on parameter mismatch).
- **Consolidated Data Plane:** PostgreSQL 16 + `pgvector` stores vector indexes (HNSW), full-text search (`tsvector`), row-level ACLs, bi-temporal memory, audit logs, LangGraph checkpoints, and gateway budgets; Redis handles response caching.
- **Explicit Non-Goals:**
  - In-memory fallback stores inside `stack/` exist solely for hermetic unit tests when Postgres/Redis are absent; production deployments must run PostgreSQL + Redis.
  - Does not ship multi-region active-active replication or external IdP/OIDC SSO wiring out of the box (control plane ships optional Bearer auth via `CONTROL_PLANE_API_KEY`).

---

## 2. Layer Matrix (`L1`–`L10`)

| Layer | Module | Failure Mode Addressed | Implementation Scope | Standalone Verification |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `stack/l1_inference` | App code coupled to vendor SDKs | OpenAI-compatible HTTP client for vLLM, SGLang, Ollama, Cloud APIs, or Mock LLM; tracks TTFT & TPOT | `python3 -m stack.l1_inference` |
| **L2** | `stack/l2_gateway` | Unbounded spend, cache misses, single-provider outages | Tenant-isolated semantic cache, tier router (`fast` vs `reasoning`), USD budget caps (`429`), circuit breaker failover | `python3 -m stack.l2_gateway` |
| **L3** | `stack/l3_guardrails` | PII exfiltration, prompt injection, malformed JSON | Input Presidio PII scrubbing + injection detection, retrieval/tool quarantine rails, Pydantic JSON repair | `python3 -m stack.l3_guardrails` |
| **L4** | `stack/l4_rag` | Stale retrieval, exact-ID misses, ACL leaks | Docling/Markdown chunking, pre-ACL SQL `pgvector` HNSW + `tsvector` RRF fusion, FlashRank reranker | `python3 -m stack.l4_rag` |
| **L5** | `stack/l5_memory` | Temporal fact overwrites, lossy entity IDs | Bi-temporal facts (`valid_from`, `valid_to`, `superseded_by`) + `tsvector` append-only audit log | `python3 -m stack.l5_memory` |
| **L6** | `stack/l6_tools_mcp` | Unauthorized mutations, duplicate side effects | FastMCP read tools, RBAC + digest-verified idempotent write tool (`execute_action`), A2A delegation stub | `python3 -m stack.l6_tools_mcp` |
| **L7** | `stack/l7_orchestrator` | Unbounded agent loops, unreviewed writes | 7-step LangGraph state machine, `max_steps` cap, Postgres checkpoints, HITL `interrupt()` / `resume()` | `python3 -m stack.l7_orchestrator` |
| **L8** | `stack/l8_evals` | Silent regressions on prompt/model changes | DeepEval regression suite + Promptfoo red-team configuration gating CI | `make eval` |
| **L9** | `stack/l9_telemetry` | Unattributed latency spikes and token spend | OpenTelemetry GenAI + OpenInference spans, Prometheus metrics, JSON logs -> Tempo / Loki / Grafana | `python3 -m stack.l9_telemetry --demo` |
| **L10** | `app/` | Lack of operational control plane and E2E harness | FastAPI API (`/healthz`, `/readyz`, `/api/*`), 10-scenario simulator (`S1`–`S10`), trace waterfall UI | `make ui` / `make simulate` |

---

## 3. Architecture Diagram

![Enterprise AI Stack Architecture](docs/architecture.svg)

---

## 4. Quickstart & Verification

### Offline Verification (Python 3.11+ stdlib; no Docker or API keys required)
```bash
# Unit and integration tests across infra, stack, and app
make test

# End-to-end 10-scenario validation suite (S1-S10)
make simulate

# L8 CI quality gate
make eval
```

### Full Stack Runtime (Docker Compose)
```bash
# 1. Install runtime + dev dependencies
pip install -e ".[dev]"

# 2. Boot Postgres+pgvector, Redis, Mock-LLM, LiteLLM, OTel Collector, Tempo, Prometheus, Loki, Grafana
make up

# 3. Seed sample RAG corpus, ACLs, and temporal memory
make seed

# 4. Start L10 Control Plane (http://localhost:8080)
make ui
```

Optional runtime profiles:
- Go Bifrost gateway: `make up-bifrost` with `GATEWAY_URL=http://localhost:4001/v1`
- Self-hosted GPU serving (vLLM): `make up-vllm` (swap image/command in `docker-compose.yml` for SGLang)

---

## 5. Production Hardening Checklist

Before promoting beyond local development:
1. **Authentication & Secrets:** Set `CONTROL_PLANE_API_KEY` (enforces constant-time Bearer auth on `/api/*`), rotate `POSTGRES_PASSWORD` and `GATEWAY_MASTER_KEY` via a secret manager, and set `GRAFANA_ANONYMOUS_ENABLED=false`.
2. **Telemetry Privacy:** Keep `OTEL_CAPTURE_CONTENT=false` so prompt and completion strings are not persisted to tracing storage.
3. **Database & Cache:** Enforce TLS (`?sslmode=require`) on `DATABASE_URL`, mount persistent encrypted volumes for `pgdata`/`redisdata`, and configure scheduled `pg_dump` backups.
4. **Domain Integration:**
   - Configure production models and rate limits in `infra/litellm/config.yaml`.
   - Replace seed documents in `stack/l4_rag/seed.py` with domain corpora and organization role ACLs.
   - Register domain tools in `stack/l6_tools_mcp/tools.py` backed by transactional database/API calls and `is_mutating()` HITL gating.
5. **Release Gating:** Keep `.github/workflows/ci.yml` (`make lint`, `make test`, `make simulate`, `make eval`) required on protected branches.

---

## 6. Sizing & Cost Model

> Baseline assumptions: **50k–250k requests/month**, ~1,500 input + 400 output tokens/request, single-region deployment. Token spend varies linearly with cache hit ratio and fast/reasoning tier split; benchmark on production traffic before committing capacity.

| Deployment Mode | Compute & RAM | GPU | Est. Monthly Cost (Breakdown) | Operational Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **1. Local CI / Mock Mode** | 2 vCPU, 2–4 GB RAM | None | **$0 / mo**<br>• Compute: $0 (local)<br>• Model inference: $0 (`mock-llm`) | Deterministic CI/dev verification only; non-semantic answers |
| **2. Cloud API + Self-Hosted Stack** *(Recommended baseline)* | 1 VM: 4 vCPU, 8–16 GB RAM (Postgres, Redis, LiteLLM, FastAPI, Grafana stack) | None | **$45 – $120 / mo** + tokens<br>• App/Data VM: $40–$90<br>• Disk & backups: $5–$30<br>• Cloud API tokens: ~$25–$150 | Lowest ops overhead; egress to external model APIs |
| **3. Dedicated 24 GB GPU (`vLLM` / `SGLang`)** | Data/Obs VM (4 vCPU, 16 GB RAM) + 1 GPU node (24 GB VRAM, 7B–14B quantized) | 1x L4 / A10G | **$550 – $900 / mo**<br>• Data/Obs VM: $60–$100<br>• 24 GB GPU node: $470–$750<br>• Disk & egress: $20–$50<br>• API tokens: $0 | Full data residency; requires GPU capacity planning and autoscaling |
| **4. High-Scale 80 GB GPU (70B models)** | Data/Obs VM (8 vCPU, 32 GB RAM) + 1 GPU node (80 GB VRAM) | 1x A100 / H100 | **$1,600 – $3,000 / mo**<br>• Data/Obs VM: $120–$200<br>• 80 GB GPU node: $1,400–$2,650<br>• Disk & egress: $80–$150<br>• API tokens: $0 | High throughput for large open-weights models; add PG read replicas and horizontal gateway instances as QPS grows |
