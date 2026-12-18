# Enterprise AI Stack

A clean, modular, **domain-agnostic AI backend starter kit** built in 10 independent layers.
It works **100% offline on day one with zero API keys or GPUs**, and switches to real cloud models or self-hosted GPUs with a single config change.

---

## 1. What Is This?

When teams build their first AI feature, they usually write a quick script that calls an LLM API directly. That works for a demo—and breaks in production.

**Enterprise AI Stack** gives you the missing production foundation in one readable codebase:
- Every capability (guardrails, search, memory, tools, budgets, tracing, evals) lives in its own small folder (`stack/l1_*` through `stack/l9_*`).
- You can run **one layer by itself** or run **all 10 layers together** behind a single web console (`app/`).
- A built-in **Mock LLM server** (`infra/mock_llm`) simulates chat, streaming, tool calls, embeddings, and 503 outages so every test and simulation runs locally for **$0**.

---

## 2. Why Do You Need This? (The 10 Layers at a Glance)

Every production problem maps directly to one modular folder you can run on its own or together:

| Layer | Folder | Problem Solved (What breaks in raw LLM demos) | What It Does | Run It Alone |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `stack/l1_inference` | Switching from OpenAI to vLLM/Ollama rewrites your app | Standard OpenAI HTTP client for Mock/vLLM/SGLang/Ollama/Cloud tracking TTFT & TPOT | `python3 -m stack.l1_inference` |
| **L2** | `stack/l2_gateway` | Runaway loops or repeated queries drain monthly API bills | Routes fast vs. reasoning tiers, caches repeats (Redis), enforces USD caps (`429`) & `503` failover | `python3 -m stack.l2_gateway` |
| **L3** | `stack/l3_guardrails` | Users leak PII/keys, inject prompts, or get malformed JSON | Masks PII (Presidio), blocks injections, quarantines poisoned docs/tools, repairs JSON | `python3 -m stack.l3_guardrails` |
| **L4** | `stack/l4_rag` | Bot hallucinates, misses exact IDs, or leaks restricted docs | Parses docs, runs vector + keyword RRF search, enforces SQL role ACLs | `python3 -m stack.l4_rag` |
| **L5** | `stack/l5_memory` | Bot forgets recent updates or exact revision IDs | Tracks bi-temporal facts (`valid_from`/`valid_to`) + lossless `tsvector` audit logs | `python3 -m stack.l5_memory` |
| **L6** | `stack/l6_tools_mcp` | Unchecked writes mutate production data twice or without RBAC | Exposes FastMCP read tools, RBAC + idempotent mutating tools, and A2A stub | `python3 -m stack.l6_tools_mcp` |
| **L7** | `stack/l7_orchestrator` | Raw agent loops run forever or mutate data without review | Runs the 7-step LangGraph workflow with bounded steps and HITL pause/resume | `python3 -m stack.l7_orchestrator` |
| **L8** | `stack/l8_evals` | Prompt or model changes silently break accuracy before release | Runs DeepEval golden test cases & Promptfoo red-teaming as a CI quality gate | `make eval` |
| **L9** | `stack/l9_telemetry` | No visibility into why a request was slow or what it cost | Sends OpenTelemetry traces, metrics, and JSON logs to Tempo/Prometheus/Loki/Grafana | `python3 -m stack.l9_telemetry --demo` |
| **L10** | `app/` | No single place to test, approve, and inspect requests | FastAPI control plane, 10-scenario simulator, and interactive trace waterfall UI | `make ui` / `make simulate` |

---

## 3. Architecture Diagram

Here is what happens when a user sends **one message** through the stack:

![Enterprise AI Stack Architecture](docs/architecture.svg)

**One Database (`PostgreSQL + pgvector`):** Stores RAG vectors, full-text search indexes, document permissions, agent memory, and paused HITL checkpoints—so you don't have to manage 4 separate databases.

---

## 4. How to Run It (Quick Start)

### Option A: Zero-Docker Quick Check (Runs anywhere with Python 3.11+)
```bash
# 1. Run all unit tests across every layer
make test

# 2. Run all 10 end-to-end production scenarios (S1-S10) offline
make simulate

# 3. Run the L8 CI quality gate
make eval
```

### Option B: Full Stack with Docker (Postgres + Redis + LiteLLM + Grafana)
```bash
# 1. Install Python dependencies (optional virtual env recommended)
pip install -e ".[dev]"

# 2. Boot Postgres+pgvector, Redis, Mock-LLM, LiteLLM, OTel, Tempo, Prometheus, Loki, Grafana
make up

# 3. Seed the sample knowledge base & ACLs
make seed

# 4. Launch the Control Plane & Web UI
make ui
```
Then open:
- **Control Plane & Playground UI:** `http://localhost:8080`
- **Grafana GenAI & FinOps Dashboard:** `http://localhost:3000`

---

## 5. How to Adapt This for Your Company

1. **Swap in your real LLM (zero app code edits):**
   - Edit `infra/litellm/config.yaml` to point `fast-tier` / `reasoning-tier` at OpenAI, Anthropic, Gemini, Ollama, or `make up-vllm` (GPU).
   - Or swap LiteLLM for Go-based Bifrost using `make up-bifrost` and `GATEWAY_URL=http://localhost:4001/v1`.
2. **Add your own company documents:**
   - Replace the sample docs in `stack/l4_rag/seed.py` with your own files/policies and define your own `allowed_roles`.
3. **Add your own business tools:**
   - Register your company APIs inside `stack/l6_tools_mcp/tools.py` (keep `is_mutating()` true for writes so L7 pauses for human approval!).

---

## 6. Resource & Cost Estimates

> Estimates below assume typical startup/SME traffic (~50k–250k requests/month).

| Deployment Mode | Compute & RAM Needed | GPU Needed | Est. Monthly Cost (Breakdown) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **1. Local Dev / Mock Mode** | Laptop (2 vCPU, 2–4 GB RAM) | None | **$0 / mo**<br>• Compute: $0 (local)<br>• LLM API: $0 (`mock-llm`) | Full stack + all 10 simulations run offline |
| **2. Cloud API + Self-Hosted Stack** *(Recommended to start)* | 1 VM: 4 vCPU, 8–16 GB RAM (Postgres, Redis, LiteLLM, FastAPI, Grafana) | None | **$45 – $120 / mo** + tokens<br>• App/Data VM: $40–$90<br>• Disk & backups: $5–$30<br>• Cloud API tokens: ~$25–$150 | Semantic caching + fast-tier routing cuts API spend by **30–60%** |
| **3. Private GPU Self-Hosted (`vLLM` / `SGLang`)** | Data/Obs VM (4 vCPU, 16 GB RAM) + 1 GPU node (24 GB VRAM e.g. L4/A10G for 7B–14B) | 1x 24 GB GPU | **$550 – $900 / mo**<br>• Data/Obs VM: $60–$100<br>• 24 GB GPU node: $470–$750<br>• Disk & egress: $20–$50<br>• API tokens: $0 | Zero per-token API fees; full data residency |
| **4. High-Scale GPU (70B models)** | Data/Obs VM (8 vCPU, 32 GB RAM) + 1x 80 GB GPU (`A100`/`H100`) | 1x 80 GB GPU | **$1,600 – $3,000 / mo**<br>• Data/Obs VM: $120–$200<br>• 80 GB GPU node: $1,400–$2,650<br>• Disk & egress: $80–$150<br>• API tokens: $0 | Add read replicas & horizontal gateway pods as QPS grows |
