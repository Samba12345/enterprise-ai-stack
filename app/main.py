"""L10 Control Plane: FastAPI API exposing standalone layer endpoints, chat, HITL, traces, and SSE simulator."""

from __future__ import annotations

import hmac
import json
import os
import threading
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.simulator import StackSimulator
from infra.mock_llm.server import create_stdlib_server, engine as mock_engine
from stack.l1_inference.client import InferenceConfig, InferenceProvider, OpenAICompatibleClient
from stack.l2_gateway.gateway import GatewayClient, GatewayConfig
from stack.l3_guardrails.guardrails import GuardrailsEngine
from stack.l4_rag.rag import HybridRAGStore
from stack.l4_rag.seed import seed_corpus
from stack.l5_memory.memory import AgentMemoryStore
from stack.l6_tools_mcp.a2a import A2AClientStub
from stack.l6_tools_mcp.tools import ToolRegistry
from stack.l7_orchestrator.orchestrator import AgentOrchestrator
from stack.l8_evals.evaluator import EvalRunner
from stack.l9_telemetry.telemetry import TelemetryManager, get_telemetry

WEB_INDEX_PATH = Path(__file__).parent / "web" / "index.html"


def _gateway_reachable(url: str) -> bool:
    root = url.rstrip("/").removesuffix("/v1")
    for suffix in ("/health/liveliness", "/health"):
        try:
            with urllib.request.urlopen(f"{root}{suffix}", timeout=0.8) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            continue
    return False


class StackRuntime:
    """Holds initialized modular L1-L9 components for the L10 control plane."""

    def __init__(self, *, auto_embedded_mock: bool = True) -> None:
        self.telemetry: TelemetryManager = get_telemetry()
        self._embedded_server: Any = None
        env_cfg = GatewayConfig.from_env()

        if auto_embedded_mock and not _gateway_reachable(env_cfg.gateway_url):
            mock_engine.reset_faults()
            self._embedded_server = create_stdlib_server(host="127.0.0.1", port=0)
            port = self._embedded_server.server_address[1]
            t = threading.Thread(target=self._embedded_server.serve_forever, daemon=True)
            t.start()
            self.gateway_config = GatewayConfig(
                gateway_url=f"http://127.0.0.1:{port}/v1",
                fast_model="mock-fast",
                reasoning_model="mock-reasoning",
                fallback_model="mock-fallback",
                embedding_model="mock-embed",
            )
            self.mode = "embedded_mock"
        else:
            self.gateway_config = env_cfg
            self.mode = "gateway_http"

        self.l1 = OpenAICompatibleClient(
            config=InferenceConfig(
                provider=InferenceProvider.GATEWAY,
                base_url=self.gateway_config.gateway_url,
                api_key=self.gateway_config.virtual_key,
                default_model=self.gateway_config.fast_model,
                embedding_model=self.gateway_config.embedding_model,
            ),
            telemetry=self.telemetry,
        )
        self.gateway = GatewayClient(config=self.gateway_config, telemetry=self.telemetry)
        self.guardrails = GuardrailsEngine(
            gateway=self.gateway,
            telemetry=self.telemetry,
            use_presidio=True,
            use_nemo=False,
        )
        self.rag = HybridRAGStore(
            gateway=self.gateway,
            guardrails=self.guardrails,
            telemetry=self.telemetry,
            use_postgres=True,
        )
        seed_corpus(self.rag)
        self.memory = AgentMemoryStore(telemetry=self.telemetry, use_postgres=True)
        self.tools = ToolRegistry(rag_store=self.rag, telemetry=self.telemetry)
        self.a2a = A2AClientStub(telemetry=self.telemetry)
        self.orchestrator = AgentOrchestrator(
            gateway=self.gateway,
            guardrails=self.guardrails,
            rag_store=self.rag,
            memory_store=self.memory,
            tool_registry=self.tools,
            telemetry=self.telemetry,
            use_langgraph=True,
            use_postgres_checkpoints=True,
        )
        self.eval_runner = EvalRunner(telemetry=self.telemetry)

    def shutdown(self) -> None:
        if self._embedded_server is not None:
            self._embedded_server.shutdown()
            self._embedded_server.server_close()
            self._embedded_server = None


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    thread_id: str | None = Field(default=None, max_length=128)
    user_role: str = Field(default="member", max_length=32)
    tenant_id: str = Field(default="default", max_length=64)
    max_steps: int = Field(default=6, ge=1, le=20)
    require_json: bool = False
    inject_503: bool = False
    enabled_layers: dict[str, bool] = Field(
        default_factory=lambda: {
            "l3_input": True,
            "l3_retrieval": True,
            "l3_tool": True,
            "l3_output": True,
            "l4_rag": True,
            "l5_memory": True,
            "l6_tools": True,
        }
    )


class HITLResumeRequest(BaseModel):
    approved: bool
    reason: str = Field(default="", max_length=500)


class LayerProbeRequest(BaseModel):
    prompt: str = Field(default="How do I configure retry timeout CODE-504?", min_length=1, max_length=8000)
    user_role: str = Field(default="member", max_length=32)
    inject_503: bool = False
    record_id: str = Field(default="REC-1001", min_length=1, max_length=64)


def create_app(*, auto_embedded_mock: bool = True) -> FastAPI:
    runtime_holder: dict[str, StackRuntime] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> Any:
        runtime_holder["rt"] = StackRuntime(auto_embedded_mock=auto_embedded_mock)
        try:
            yield
        finally:
            rt = runtime_holder.pop("rt", None)
            if rt is not None:
                rt.shutdown()

    api = FastAPI(
        title="Enterprise AI Stack — Control Plane",
        version="0.1.0",
        lifespan=lifespan,
    )
    fault_lock = threading.Lock()

    @api.middleware("http")
    async def security_and_correlation_middleware(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        required_key = os.getenv("CONTROL_PLANE_API_KEY", "").strip()
        if required_key and request.url.path.startswith("/api/"):
            auth_header = request.headers.get("authorization", "")
            token = auth_header.removeprefix("Bearer ").strip() if auth_header.startswith("Bearer ") else ""
            if not token or not hmac.compare_digest(token, required_key):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized", "request_id": request_id},
                    headers={"X-Request-ID": request_id},
                )

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def _rt() -> StackRuntime:
        if "rt" not in runtime_holder:
            runtime_holder["rt"] = StackRuntime(auto_embedded_mock=auto_embedded_mock)
        return runtime_holder["rt"]

    @api.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        if not WEB_INDEX_PATH.exists():
            return HTMLResponse("<h1>Web UI not found</h1>", status_code=404)
        return HTMLResponse(WEB_INDEX_PATH.read_text(encoding="utf-8"))

    @api.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "alive"}

    @api.get("/readyz")
    def readyz() -> JSONResponse:
        rt = _rt()
        ready = _gateway_reachable(rt.gateway_config.gateway_url)
        status_code = 200 if ready else 503
        return JSONResponse(
            status_code=status_code,
            content={"status": "ready" if ready else "not_ready", "mode": rt.mode},
        )

    @api.get("/health")
    def health() -> dict[str, Any]:
        rt = _rt()
        return {
            "status": "ok",
            "mode": rt.mode,
            "gateway_url": rt.gateway_config.gateway_url,
            "grafana_url": os.getenv("GRAFANA_URL", "http://localhost:3000"),
        }

    @api.post("/api/layers/{layer}")
    def probe_layer(layer: str, req: LayerProbeRequest) -> dict[str, Any]:
        rt = _rt()
        tid = rt.telemetry.start_trace()
        norm = layer.lower()

        if norm == "l1":
            extra = {"X-Mock-Fail": "503"} if req.inject_503 else None
            res = rt.l1.chat([{"role": "user", "content": req.prompt}], extra_headers=extra)
            return {"layer": "L1", "trace_id": tid, "model": res.model, "content": res.content, "ttft_ms": res.ttft_ms, "tpot_ms": res.tpot_ms}

        if norm == "l2":
            extra = {"X-Mock-Fail": "503"} if req.inject_503 else None
            res = rt.gateway.complete([{"role": "user", "content": req.prompt}], extra_headers=extra)
            return {"layer": "L2", "trace_id": tid, "model": res.model, "cache_hit": res.cache_hit, "cost_usd": res.cost_usd, "content": res.content}

        if norm == "l3":
            inp = rt.guardrails.run_input_rail(req.prompt)
            out = rt.guardrails.run_output_rail('{"answer": "Verified output",', require_json=True)
            return {
                "layer": "L3",
                "trace_id": tid,
                "input_allowed": inp.allowed,
                "sanitized_text": inp.sanitized_text,
                "pii_entities": inp.pii_entities,
                "blocked_reason": inp.blocked_reason,
                "output_repaired_sample": out.content,
            }

        if norm == "l4":
            hits = rt.rag.search(req.prompt, user_role=req.user_role, top_k=4)
            return {
                "layer": "L4",
                "trace_id": tid,
                "user_role": req.user_role,
                "results": [
                    {
                        "doc_id": h.doc_id,
                        "rrf_score": h.rrf_score,
                        "rerank_score": h.rerank_score,
                        "quarantined": h.quarantined,
                        "content": h.content,
                    }
                    for h in hits
                ],
            }

        if norm == "l5":
            f1 = rt.memory.upsert_fact(subject="entity:primary", predicate="assigned_owner", value="owner_alpha", session_id="l5-probe-1")
            f2 = rt.memory.upsert_fact(subject="entity:primary", predicate="assigned_owner", value="owner_beta", session_id="l5-probe-2")
            rt.memory.append_audit_log(session_id="l5-probe-2", actor="probe", event_type="state_revision", payload="Applied revision 9f3a8c1d4e7b2a09")
            audit = rt.memory.search_audit_logs("9f3a8c1d4e7b2a09")
            return {
                "layer": "L5",
                "trace_id": tid,
                "superseded_previous": f1.superseded_by == f2.fact_id,
                "active_value": f2.object_value,
                "audit_recall": [a.payload for a in audit],
            }

        if norm == "l6":
            read = rt.tools.execute("get_record", {"record_id": req.record_id}, user_role=req.user_role)
            a2a = rt.a2a.delegate(target_agent="peer-agent", task="health_probe")
            return {
                "layer": "L6",
                "trace_id": tid,
                "tool_result": read.result,
                "a2a_task": {"task_id": a2a.task_id, "status": a2a.status},
            }

        if norm == "l7":
            run = rt.orchestrator.run(req.prompt, user_role=req.user_role)
            return {"layer": "L7", **run.to_dict()}

        if norm == "l8":
            scorecard = rt.eval_runner.evaluate_suite(rt.orchestrator)
            return {"layer": "L8", "trace_id": tid, **scorecard.to_dict()}

        raise HTTPException(status_code=404, detail=f"Unknown layer '{layer}'. Expected l1..l8.")

    @api.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        rt = _rt()
        extra_headers = {"X-Mock-Fail": "503"} if req.inject_503 else None
        if req.inject_503 and rt.mode == "embedded_mock":
            with fault_lock:
                mock_engine.set_fault("mock-reasoning", status_code=503, enabled=True)
                try:
                    res = rt.orchestrator.run(
                        req.prompt,
                        thread_id=req.thread_id,
                        user_role=req.user_role,
                        tenant_id=req.tenant_id,
                        max_steps=req.max_steps,
                        require_json=req.require_json,
                        enabled_layers=req.enabled_layers,
                        extra_headers=extra_headers,
                    )
                    return res.to_dict()
                finally:
                    mock_engine.reset_faults()
        res = rt.orchestrator.run(
            req.prompt,
            thread_id=req.thread_id,
            user_role=req.user_role,
            tenant_id=req.tenant_id,
            max_steps=req.max_steps,
            require_json=req.require_json,
            enabled_layers=req.enabled_layers,
            extra_headers=extra_headers,
        )
        return res.to_dict()

    @api.post("/api/hitl/{thread_id}/resume")
    def resume_hitl(thread_id: str, req: HITLResumeRequest) -> dict[str, Any]:
        rt = _rt()
        try:
            res = rt.orchestrator.resume(thread_id, approved=req.approved, reason=req.reason)
            return res.to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/api/traces")
    def get_traces(limit: int = 60, trace_id: str | None = None) -> dict[str, Any]:
        rt = _rt()
        grafana_base = os.getenv("GRAFANA_URL", "http://localhost:3000").rstrip("/")
        return {
            "metrics": rt.telemetry.get_metrics_summary(),
            "spans": rt.telemetry.get_traces(limit=limit, trace_id=trace_id),
            "links": {
                "grafana_dashboard": f"{grafana_base}/d/enterprise-ai-stack-genai",
                "prometheus": os.getenv("PROMETHEUS_URL", "http://localhost:9090"),
                "tempo": os.getenv("TEMPO_URL", "http://localhost:3200"),
                "loki": os.getenv("LOKI_URL", "http://localhost:3100"),
            },
        }

    @api.post("/api/traces/clear")
    def clear_traces() -> dict[str, str]:
        _rt().telemetry.clear()
        return {"status": "cleared"}

    def _sse_simulation_stream() -> Any:
        rt = _rt()
        sim = StackSimulator(
            gateway_url=rt.gateway_config.gateway_url,
            telemetry=rt.telemetry,
            auto_embedded_mock=False,
        )
        passed = 0
        total = 0
        try:
            for outcome in sim.iter_scenarios():
                total += 1
                if outcome.passed:
                    passed += 1
                yield f"event: scenario\ndata: {json.dumps(outcome.to_dict())}\n\n"
            summary = {"total": total, "passed": passed, "failed": total - passed, "all_passed": passed == total}
            yield f"event: complete\ndata: {json.dumps(summary)}\n\n"
        finally:
            sim.close()

    @api.get("/api/simulate")
    def simulate_get() -> StreamingResponse:
        return StreamingResponse(_sse_simulation_stream(), media_type="text/event-stream")

    @api.post("/api/simulate")
    def simulate_post() -> StreamingResponse:
        return StreamingResponse(_sse_simulation_stream(), media_type="text/event-stream")

    return api


app = create_app()
