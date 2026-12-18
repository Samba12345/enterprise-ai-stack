"""Minimal Agent-to-Agent (A2A) protocol discovery card and delegation endpoint stub."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from stack.l9_telemetry.telemetry import TelemetryManager, get_telemetry


@dataclass(frozen=True)
class AgentCard:
    """Standard A2A Agent Card advertising capabilities and skills."""

    name: str
    version: str
    description: str
    endpoint: str
    capabilities: list[str] = field(default_factory=lambda: ["rag", "tools", "hitl"])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class A2ATaskResult:
    """Result returned by an A2A peer agent delegation call."""

    task_id: str
    target_agent: str
    status: str
    output: dict[str, Any]


class A2ADelegateProtocol(Protocol):
    """Protocol for delegating tasks to peer agents via A2A."""

    def get_agent_card(self) -> AgentCard: ...
    def delegate(self, *, target_agent: str, task: str, payload: dict[str, Any] | None = None) -> A2ATaskResult: ...


class A2AClientStub:
    """Minimal deterministic A2A delegation stub with L9 OTel tracing."""

    def __init__(self, telemetry: TelemetryManager | None = None) -> None:
        self.telemetry = telemetry or get_telemetry()

    @staticmethod
    def get_agent_card() -> AgentCard:
        return AgentCard(
            name="enterprise-ai-stack-orchestrator",
            version="0.1.0",
            description="Modular 10-layer enterprise AI orchestrator supporting A2A task delegation.",
            endpoint="/a2a/tasks",
        )

    def delegate(
        self,
        *,
        target_agent: str,
        task: str,
        payload: dict[str, Any] | None = None,
    ) -> A2ATaskResult:
        task_id = f"a2a-{uuid.uuid4().hex[:10]}"
        with self.telemetry.trace_span(
            "l6.a2a_delegate",
            layer="L6",
            span_kind="AGENT",
            attributes={"a2a.target_agent": target_agent, "a2a.task_id": task_id},
        ):
            return A2ATaskResult(
                task_id=task_id,
                target_agent=target_agent,
                status="completed",
                output={
                    "acknowledged_task": task,
                    "echo_payload": dict(payload or {}),
                },
            )
