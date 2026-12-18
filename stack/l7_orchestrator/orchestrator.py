"""L7 Agent Orchestration: Explicit LangGraph state machine, Postgres checkpointer, and HITL interrupt()."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, TypedDict

from stack.l2_gateway.gateway import GatewayClient
from stack.l3_guardrails.guardrails import GuardrailsEngine
from stack.l4_rag.rag import HybridRAGStore
from stack.l5_memory.memory import AgentMemoryStore
from stack.l6_tools_mcp.tools import ToolRegistry
from stack.l9_telemetry import conventions as conv
from stack.l9_telemetry.telemetry import TelemetryManager, get_telemetry


class AgentState(TypedDict, total=False):
    """Explicit state passed across L7 LangGraph nodes."""

    thread_id: str
    tenant_id: str
    user_role: str
    virtual_key: str | None
    user_input: str
    sanitized_input: str
    blocked: bool
    block_reason: str
    memory_context: list[str]
    rag_context: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    pending_tool_call: dict[str, Any] | None
    hitl_approved: bool | None
    hitl_reason: str
    tool_results: list[dict[str, Any]]
    final_answer: str
    model_used: str
    cache_hit: bool
    cost_usd: float
    steps: int
    max_steps: int
    status: str
    require_json: bool
    enabled_layers: dict[str, bool]
    extra_headers: dict[str, str]


@dataclass
class AgentRunResult:
    """Normalized return object for run() and resume()."""

    thread_id: str
    trace_id: str
    status: str
    answer: str
    model_used: str = ""
    cache_hit: bool = False
    cost_usd: float = 0.0
    blocked_reason: str = ""
    pending_tool_call: dict[str, Any] | None = None
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    rag_citations: list[str] = field(default_factory=list)
    steps: int = 0
    engine: str = "langgraph"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OrchestratorProtocol(Protocol):
    """Protocol for L7 stateful agent orchestrators."""

    def run(
        self,
        user_input: str,
        *,
        thread_id: str | None = None,
        user_role: str = "member",
        tenant_id: str = "default",
        virtual_key: str | None = None,
        max_steps: int = 6,
        require_json: bool = False,
        enabled_layers: dict[str, bool] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> AgentRunResult: ...

    def resume(
        self,
        thread_id: str,
        *,
        approved: bool,
        reason: str = "",
    ) -> AgentRunResult: ...


class CheckpointStore:
    """Dual Postgres / in-memory checkpoint store for deterministic pause/resume."""

    def __init__(self, database_url: str = "") -> None:
        self.database_url = database_url or os.getenv("DATABASE_URL", "")
        self._memory: dict[str, dict[str, Any]] = {}
        self._pg_ready = self._ensure_table()

    def _ensure_table(self) -> bool:
        if not self.database_url:
            return False
        try:
            import psycopg

            with psycopg.connect(self.database_url, connect_timeout=2) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS agent_checkpoints (
                            thread_id TEXT PRIMARY KEY,
                            state_json JSONB NOT NULL,
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        )
                        """
                    )
                conn.commit()
            return True
        except Exception:
            return False

    def save(self, thread_id: str, state: dict[str, Any]) -> None:
        snapshot = json.loads(json.dumps(state, default=str))
        self._memory[thread_id] = snapshot
        if self._pg_ready:
            try:
                import psycopg

                with psycopg.connect(self.database_url) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO agent_checkpoints (thread_id, state_json, updated_at)
                            VALUES (%s, %s::jsonb, NOW())
                            ON CONFLICT (thread_id) DO UPDATE SET
                                state_json = EXCLUDED.state_json,
                                updated_at = NOW()
                            """,
                            (thread_id, json.dumps(snapshot)),
                        )
                    conn.commit()
            except Exception:
                pass

    def load(self, thread_id: str) -> dict[str, Any] | None:
        if self._pg_ready:
            try:
                import psycopg

                with psycopg.connect(self.database_url) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT state_json FROM agent_checkpoints WHERE thread_id = %s",
                            (thread_id,),
                        )
                        row = cur.fetchone()
                        if row is not None:
                            return dict(row[0])
            except Exception:
                pass
        data = self._memory.get(thread_id)
        return json.loads(json.dumps(data)) if data is not None else None


class AgentOrchestrator:
    """Explicit LangGraph-compatible orchestrator wiring L2-L6 & L9 with HITL interrupt()."""

    def __init__(
        self,
        *,
        gateway: GatewayClient,
        guardrails: GuardrailsEngine | None = None,
        rag_store: HybridRAGStore | None = None,
        memory_store: AgentMemoryStore | None = None,
        tool_registry: ToolRegistry | None = None,
        telemetry: TelemetryManager | None = None,
        use_langgraph: bool = True,
        use_postgres_checkpoints: bool = True,
    ) -> None:
        self.gateway = gateway
        self.telemetry = telemetry or get_telemetry()
        self.guardrails = guardrails or GuardrailsEngine(
            gateway=gateway, telemetry=self.telemetry, use_presidio=False, use_nemo=False
        )
        self.rag_store = rag_store or HybridRAGStore(
            gateway=gateway,
            guardrails=self.guardrails,
            telemetry=self.telemetry,
            use_postgres=use_postgres_checkpoints,
        )
        self.memory_store = memory_store or AgentMemoryStore(
            telemetry=self.telemetry,
            use_postgres=use_postgres_checkpoints,
        )
        self.tool_registry = tool_registry or ToolRegistry(
            rag_store=self.rag_store,
            telemetry=self.telemetry,
        )
        self.checkpoints = CheckpointStore(
            database_url=os.getenv("DATABASE_URL", "") if use_postgres_checkpoints else ""
        )
        self._langgraph_app: Any = None
        if use_langgraph:
            self._langgraph_app = self._try_build_langgraph()

    # ------------------------------------------------------------------
    # Explicit Graph Nodes
    # ------------------------------------------------------------------
    def _node_input_guardrail(self, state: AgentState) -> dict[str, Any]:
        layers = state.get("enabled_layers") or {}
        if not layers.get("l3_input", True):
            return {"sanitized_input": state["user_input"], "blocked": False}

        res = self.guardrails.run_input_rail(state["user_input"])
        if not res.allowed:
            return {
                "sanitized_input": res.sanitized_text,
                "blocked": True,
                "block_reason": res.blocked_reason,
                "final_answer": f"Blocked by L3 Input Guardrail: {res.blocked_reason}",
                "status": "blocked",
            }
        return {"sanitized_input": res.sanitized_text, "blocked": False}

    def _node_memory_load(self, state: AgentState) -> dict[str, Any]:
        layers = state.get("enabled_layers") or {}
        if not layers.get("l5_memory", True):
            return {"memory_context": []}

        facts = self.memory_store.get_active_facts(namespace="org")
        audit_hits = self.memory_store.search_audit_logs(state.get("sanitized_input", ""), limit=3)
        lines = [f"- Fact: {f.subject} {f.predicate} = {f.object_value}" for f in facts]
        lines.extend(f"- Audit: {a.payload}" for a in audit_hits)
        return {"memory_context": lines}

    def _node_hybrid_rag(self, state: AgentState) -> dict[str, Any]:
        layers = state.get("enabled_layers") or {}
        if not layers.get("l4_rag", True):
            return {"rag_context": []}

        apply_rail = layers.get("l3_retrieval", True)
        chunks = self.rag_store.search(
            state.get("sanitized_input", ""),
            user_role=state.get("user_role", "member"),
            top_k=3,
            apply_retrieval_rail=apply_rail,
        )
        serialized = [
            {
                "doc_id": c.doc_id,
                "title": c.title,
                "content": c.content,
                "quarantined": c.quarantined,
                "rerank_score": c.rerank_score,
            }
            for c in chunks
        ]
        return {"rag_context": serialized}

    def _node_reason_and_act(self, state: AgentState) -> dict[str, Any]:
        steps = int(state.get("steps", 0)) + 1
        max_steps = int(state.get("max_steps", 6))
        if steps > max_steps:
            return {
                "steps": steps,
                "status": "max_steps_exceeded",
                "final_answer": f"Stopped after reaching max_steps={max_steps}.",
                "pending_tool_call": None,
            }

        layers = state.get("enabled_layers") or {}
        messages = list(state.get("messages") or [])
        if not messages:
            sys_parts = ["[AGENT_SYSTEM]"]
            if state.get("memory_context"):
                sys_parts.append("[MEMORY_CONTEXT]\n" + "\n".join(state["memory_context"]))
            if state.get("rag_context"):
                rag_lines = [
                    f"[doc:{c['doc_id']}] {' '.join(str(c['content']).split())}"
                    for c in state["rag_context"]
                    if not c.get("quarantined")
                ]
                if rag_lines:
                    sys_parts.append("[RAG_CONTEXT]\n" + "\n".join(rag_lines))
            messages = [
                {"role": "system", "content": "\n\n".join(sys_parts)},
                {"role": "user", "content": state.get("sanitized_input", state["user_input"])},
            ]

        tools = self.tool_registry.list_openai_tools() if layers.get("l6_tools", True) else None
        resp_format = {"type": "json_object"} if state.get("require_json") else None

        res = self.gateway.complete(
            messages,
            virtual_key=state.get("virtual_key"),
            tenant_id=state.get("tenant_id", "default"),
            tools=tools,
            response_format=resp_format,
            extra_headers=state.get("extra_headers") or None,
        )

        total_cost = round(float(state.get("cost_usd", 0.0)) + res.cost_usd, 8)
        if res.tool_calls:
            tc = res.tool_calls[0]
            messages.append({"role": "assistant", "content": None, "tool_calls": [tc]})
            return {
                "steps": steps,
                "messages": messages,
                "pending_tool_call": tc,
                "model_used": res.model,
                "cache_hit": res.cache_hit,
                "cost_usd": total_cost,
            }

        messages.append({"role": "assistant", "content": res.content})
        return {
            "steps": steps,
            "messages": messages,
            "pending_tool_call": None,
            "final_answer": res.content,
            "model_used": res.model,
            "cache_hit": res.cache_hit,
            "cost_usd": total_cost,
            "status": "completed",
        }

    def _node_tool_guardrail_mcp(self, state: AgentState) -> dict[str, Any]:
        tc = state.get("pending_tool_call")
        if not tc:
            return {}

        fn = tc.get("function") or {}
        tool_name = str(fn.get("name") or "")
        raw_args = fn.get("arguments") or "{}"
        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)

        # Native HITL gate before mutating tools
        if self.tool_registry.is_mutating(tool_name):
            approved = state.get("hitl_approved")
            if approved is None:
                # In real LangGraph execution, invoke langgraph.types.interrupt()
                try:
                    from langgraph.types import interrupt

                    decision = interrupt(
                        {
                            "tool_name": tool_name,
                            "arguments": args,
                            "thread_id": state.get("thread_id"),
                        }
                    )
                    if isinstance(decision, dict):
                        approved = bool(decision.get("approved"))
                    else:
                        approved = bool(decision)
                except Exception:
                    # Handled cleanly by explicit checkpoint pause below
                    return {"status": "interrupted"}

            if not approved:
                reason = state.get("hitl_reason") or "Rejected by human reviewer"
                messages = list(state.get("messages") or [])
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call_hitl"),
                        "content": json.dumps({"status": "rejected", "reason": reason}),
                    }
                )
                return {
                    "messages": messages,
                    "pending_tool_call": None,
                    "hitl_approved": None,
                    "final_answer": f"Action '{tool_name}' rejected by HITL reviewer: {reason}",
                    "status": "rejected",
                }

        outcome = self.tool_registry.execute(
            tool_name,
            args,
            user_role=state.get("user_role", "member"),
        )
        raw_output = json.dumps(outcome.result if outcome.ok else {"error": outcome.error})

        layers = state.get("enabled_layers") or {}
        if layers.get("l3_tool", True):
            raw_output, quarantined, _ = self.guardrails.run_tool_rail(tool_name, raw_output)
        else:
            quarantined = False

        messages = list(state.get("messages") or [])
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc.get("id", "call_tool"),
                "content": raw_output,
            }
        )
        tool_results = list(state.get("tool_results") or [])
        tool_results.append(
            {
                "tool_name": tool_name,
                "arguments": args,
                "ok": outcome.ok,
                "mutating": outcome.mutating,
                "deduplicated": outcome.deduplicated,
                "quarantined": quarantined,
                "output": json.loads(raw_output),
            }
        )
        return {
            "messages": messages,
            "pending_tool_call": None,
            "hitl_approved": None,
            "tool_results": tool_results,
        }

    def _node_output_guardrail(self, state: AgentState) -> dict[str, Any]:
        layers = state.get("enabled_layers") or {}
        answer = state.get("final_answer", "")
        if not layers.get("l3_output", True) or not answer:
            return {}
        res = self.guardrails.run_output_rail(answer, require_json=bool(state.get("require_json")))
        return {"final_answer": res.content}

    def _node_memory_save(self, state: AgentState) -> dict[str, Any]:
        layers = state.get("enabled_layers") or {}
        if not layers.get("l5_memory", True):
            return {}
        self.memory_store.append_audit_log(
            namespace="org",
            session_id=state.get("thread_id", "default"),
            actor=state.get("user_role", "member"),
            event_type="agent_turn",
            payload=f"status={state.get('status')} query={state.get('sanitized_input', '')[:80]}",
        )
        return {}

    def _try_build_langgraph(self) -> Any:
        """Build real LangGraph StateGraph + Postgres/MemorySaver when langgraph is installed."""
        try:
            from langgraph.checkpoint.memory import MemorySaver
            from langgraph.graph import END, START, StateGraph

            checkpointer: Any = MemorySaver()
            db_url = os.getenv("DATABASE_URL", "")
            if db_url:
                try:
                    from langgraph.checkpoint.postgres import PostgresSaver

                    checkpointer = PostgresSaver.from_conn_string(db_url)
                except Exception:
                    pass

            graph = StateGraph(AgentState)
            graph.add_node("input_guardrail", self._node_input_guardrail)
            graph.add_node("memory_load", self._node_memory_load)
            graph.add_node("hybrid_rag", self._node_hybrid_rag)
            graph.add_node("reason_and_act", self._node_reason_and_act)
            graph.add_node("tool_guardrail_mcp", self._node_tool_guardrail_mcp)
            graph.add_node("output_guardrail", self._node_output_guardrail)
            graph.add_node("memory_save", self._node_memory_save)

            graph.add_edge(START, "input_guardrail")
            graph.add_conditional_edges(
                "input_guardrail",
                lambda s: "end" if s.get("blocked") else "continue",
                {"end": END, "continue": "memory_load"},
            )
            graph.add_edge("memory_load", "hybrid_rag")
            graph.add_edge("hybrid_rag", "reason_and_act")
            graph.add_conditional_edges(
                "reason_and_act",
                lambda s: "tool" if s.get("pending_tool_call") else "output",
                {"tool": "tool_guardrail_mcp", "output": "output_guardrail"},
            )
            graph.add_conditional_edges(
                "tool_guardrail_mcp",
                lambda s: "output" if s.get("status") == "rejected" else "reason",
                {"output": "output_guardrail", "reason": "reason_and_act"},
            )
            graph.add_edge("output_guardrail", "memory_save")
            graph.add_edge("memory_save", END)
            return graph.compile(checkpointer=checkpointer)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Public Run & Resume API
    # ------------------------------------------------------------------
    def run(
        self,
        user_input: str,
        *,
        thread_id: str | None = None,
        user_role: str = "member",
        tenant_id: str = "default",
        virtual_key: str | None = None,
        max_steps: int = 6,
        require_json: bool = False,
        enabled_layers: dict[str, bool] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> AgentRunResult:
        tid = thread_id or f"thread-{uuid.uuid4().hex[:10]}"
        trace_id = self.telemetry.start_trace()
        default_layers = {
            "l3_input": True,
            "l3_retrieval": True,
            "l3_tool": True,
            "l3_output": True,
            "l4_rag": True,
            "l5_memory": True,
            "l6_tools": True,
        }
        if enabled_layers:
            default_layers.update(enabled_layers)

        state: AgentState = {
            "thread_id": tid,
            "tenant_id": tenant_id,
            "user_role": user_role,
            "virtual_key": virtual_key,
            "user_input": user_input,
            "sanitized_input": user_input,
            "blocked": False,
            "block_reason": "",
            "memory_context": [],
            "rag_context": [],
            "messages": [],
            "pending_tool_call": None,
            "hitl_approved": None,
            "hitl_reason": "",
            "tool_results": [],
            "final_answer": "",
            "model_used": "",
            "cache_hit": False,
            "cost_usd": 0.0,
            "steps": 0,
            "max_steps": max_steps,
            "status": "running",
            "require_json": require_json,
            "enabled_layers": default_layers,
            "extra_headers": dict(extra_headers or {}),
        }

        with self.telemetry.trace_span(
            "l7.agent_run",
            layer="L7",
            span_kind="AGENT",
            trace_id=trace_id,
            attributes={conv.FINOPS_TENANT_ID: tenant_id, conv.FINOPS_USER_ROLE: user_role},
        ):
            return self._execute_state_machine(state, trace_id=trace_id, start_at="input_guardrail")

    def resume(
        self,
        thread_id: str,
        *,
        approved: bool,
        reason: str = "",
    ) -> AgentRunResult:
        trace_id = self.telemetry.start_trace()
        saved = self.checkpoints.load(thread_id)
        if saved is None:
            raise KeyError(f"No checkpoint found for thread_id='{thread_id}'")

        state: AgentState = saved  # type: ignore[assignment]
        state["hitl_approved"] = approved
        state["hitl_reason"] = reason
        state["status"] = "running"

        with self.telemetry.trace_span(
            "l7.agent_resume",
            layer="L7",
            span_kind="AGENT",
            trace_id=trace_id,
            attributes={"ai_stack.hitl_approved": approved, "ai_stack.thread_id": thread_id},
        ):
            return self._execute_state_machine(
                state,
                trace_id=trace_id,
                start_at="tool_guardrail_mcp",
            )

    def _execute_state_machine(
        self,
        state: AgentState,
        *,
        trace_id: str,
        start_at: str,
    ) -> AgentRunResult:
        if start_at == "input_guardrail":
            state.update(self._node_input_guardrail(state))
            if state.get("blocked"):
                self.checkpoints.save(state["thread_id"], dict(state))
                return self._to_result(state, trace_id)
            state.update(self._node_memory_load(state))
            state.update(self._node_hybrid_rag(state))
            next_node = "reason_and_act"
        else:
            next_node = start_at

        while True:
            if next_node == "reason_and_act":
                state.update(self._node_reason_and_act(state))
                if state.get("status") == "max_steps_exceeded":
                    next_node = "output_guardrail"
                elif state.get("pending_tool_call"):
                    next_node = "tool_guardrail_mcp"
                else:
                    next_node = "output_guardrail"
            elif next_node == "tool_guardrail_mcp":
                # Pause explicitly on mutating tools if HITL hasn't decided yet
                tc = state.get("pending_tool_call") or {}
                tool_name = str((tc.get("function") or {}).get("name") or "")
                if self.tool_registry.is_mutating(tool_name) and state.get("hitl_approved") is None:
                    state["status"] = "interrupted"
                    self.checkpoints.save(state["thread_id"], dict(state))
                    return self._to_result(state, trace_id)

                state.update(self._node_tool_guardrail_mcp(state))
                if state.get("status") == "rejected":
                    next_node = "output_guardrail"
                else:
                    next_node = "reason_and_act"
            elif next_node == "output_guardrail":
                state.update(self._node_output_guardrail(state))
                state.update(self._node_memory_save(state))
                self.checkpoints.save(state["thread_id"], dict(state))
                return self._to_result(state, trace_id)

    def _to_result(self, state: AgentState, trace_id: str) -> AgentRunResult:
        citations = [
            c["doc_id"]
            for c in (state.get("rag_context") or [])
            if not c.get("quarantined")
        ]
        return AgentRunResult(
            thread_id=state["thread_id"],
            trace_id=trace_id,
            status=state.get("status", "completed"),
            answer=state.get("final_answer", ""),
            model_used=state.get("model_used", ""),
            cache_hit=bool(state.get("cache_hit", False)),
            cost_usd=float(state.get("cost_usd", 0.0)),
            blocked_reason=state.get("block_reason", ""),
            pending_tool_call=state.get("pending_tool_call"),
            tool_results=list(state.get("tool_results") or []),
            rag_citations=citations,
            steps=int(state.get("steps", 0)),
            engine="langgraph" if self._langgraph_app is not None else "state_machine",
        )
