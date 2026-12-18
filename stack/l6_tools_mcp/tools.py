"""L6 Tools & Protocols: Read tools, RBAC-protected idempotent mutating tools, and OpenAI schemas."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from stack.l4_rag.rag import HybridRAGStore
from stack.l9_telemetry import conventions as conv
from stack.l9_telemetry.telemetry import TelemetryManager, get_telemetry, safe_telemetry_preview

DEFAULT_MUTATE_ROLES = frozenset({"operator", "privileged", "admin"})


class ToolAuthorizationError(PermissionError):
    """Raised when a user role lacks permission for a mutating tool."""


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency_key is reused with mismatched request parameters."""


@dataclass
class ToolCallOutcome:
    """Structured result from executing an L6 tool."""

    tool_name: str
    ok: bool
    result: dict[str, Any]
    mutating: bool = False
    deduplicated: bool = False
    error: str = ""


class ToolExecutorProtocol(Protocol):
    """Protocol for L6 MCP tool registries/clients."""

    def list_openai_tools(self) -> list[dict[str, Any]]: ...
    def is_mutating(self, tool_name: str) -> bool: ...
    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        user_role: str = "member",
    ) -> ToolCallOutcome: ...


@dataclass
class ToolRegistry:
    """Generic domain-agnostic MCP tool registry with RBAC and idempotency enforcement."""

    rag_store: HybridRAGStore | None = None
    telemetry: TelemetryManager | None = None
    database_url: str = ""
    mutate_roles: frozenset[str] = DEFAULT_MUTATE_ROLES
    max_idempotency_entries: int = 1024
    records: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            "REC-1001": {"id": "REC-1001", "status": "active", "owner": "unit-a", "version": 1},
            "REC-4042": {"id": "REC-4042", "status": "pending", "owner": "unit-b", "version": 2},
        }
    )
    _idempotency_cache: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.telemetry is None:
            self.telemetry = get_telemetry()
        if not self.database_url:
            self.database_url = os.getenv("DATABASE_URL", "")

    @staticmethod
    def is_mutating(tool_name: str) -> bool:
        return tool_name == "execute_action"

    @staticmethod
    def list_openai_tools() -> list[dict[str, Any]]:
        """OpenAI function-calling schemas exposed to L7 reasoning."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_record",
                    "description": "Read-only lookup of a generic system record by record_id.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "record_id": {"type": "string", "description": "Identifier e.g. REC-1001"}
                        },
                        "required": ["record_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge",
                    "description": "Read-only semantic + keyword search across authorized knowledge.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query string"}
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "execute_action",
                    "description": (
                        "RBAC-protected idempotent mutating action that updates a target record. "
                        "Requires HITL approval."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target_id": {"type": "string"},
                            "action": {"type": "string"},
                            "payload": {"type": "object"},
                            "idempotency_key": {"type": "string"},
                        },
                        "required": ["target_id", "action", "idempotency_key"],
                    },
                },
            },
        ]

    def get_record(self, record_id: str) -> dict[str, Any]:
        with self._lock:
            rec = self.records.get(record_id.upper())
            if rec is None:
                return {"found": False, "record_id": record_id}
            return {"found": True, "record": dict(rec)}

    def search_knowledge(self, query: str, *, user_role: str = "member", top_k: int = 3) -> dict[str, Any]:
        if self.rag_store is None:
            return {"matches": [], "count": 0}
        chunks = self.rag_store.search(query, user_role=user_role, top_k=top_k)
        return {
            "count": len(chunks),
            "matches": [
                {
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "content": c.content,
                    "quarantined": c.quarantined,
                }
                for c in chunks
            ],
        }

    def execute_action(
        self,
        *,
        target_id: str,
        action: str,
        idempotency_key: str,
        payload: dict[str, Any] | None = None,
        user_role: str = "member",
    ) -> dict[str, Any]:
        if user_role not in self.mutate_roles:
            raise ToolAuthorizationError(
                f"Role '{user_role}' is not authorized to invoke mutating tool 'execute_action'"
            )
        if not idempotency_key or len(idempotency_key) > 128:
            raise ValueError("idempotency_key must be between 1 and 128 characters")
        if not target_id or len(target_id) > 128:
            raise ValueError("target_id must be between 1 and 128 characters")

        key = target_id.upper()
        req_digest = hashlib.sha256(
            json.dumps(
                {"target_id": key, "action": action, "payload": payload or {}},
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()

        with self._lock:
            if idempotency_key in self._idempotency_cache:
                prev_digest, prev_result = self._idempotency_cache[idempotency_key]
                if prev_digest != req_digest:
                    raise IdempotencyConflictError(
                        f"Idempotency key '{idempotency_key}' was already used with different parameters"
                    )
                cached = dict(prev_result)
                cached["deduplicated"] = True
                return cached

            existing = self.records.get(key) or {"id": key, "status": "created", "version": 0}
            updated = dict(existing)
            updated["status"] = str((payload or {}).get("status") or action or "applied")
            updated["version"] = int(updated.get("version", 0)) + 1
            updated["updated_at"] = datetime.now(timezone.utc).isoformat()
            if payload:
                updated["last_payload"] = dict(payload)
            self.records[key] = updated

            result = {
                "status": "applied",
                "target_id": key,
                "action": action,
                "idempotency_key": idempotency_key,
                "record": updated,
                "deduplicated": False,
            }
            if len(self._idempotency_cache) >= self.max_idempotency_entries:
                oldest_key = next(iter(self._idempotency_cache))
                self._idempotency_cache.pop(oldest_key, None)
            self._idempotency_cache[idempotency_key] = (req_digest, dict(result))
            return result

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        user_role: str = "member",
    ) -> ToolCallOutcome:
        assert self.telemetry is not None
        with self.telemetry.trace_span(
            f"l6.mcp_tool.{tool_name}",
            layer="L6",
            span_kind="TOOL",
            attributes={
                conv.TOOL_NAME: tool_name,
                conv.FINOPS_USER_ROLE: user_role,
                conv.INPUT_VALUE: safe_telemetry_preview(json.dumps(arguments, default=str)),
            },
        ) as span:
            try:
                if tool_name == "get_record":
                    res = self.get_record(str(arguments.get("record_id") or ""))
                    return ToolCallOutcome(tool_name=tool_name, ok=True, result=res)
                if tool_name == "search_knowledge":
                    res = self.search_knowledge(
                        str(arguments.get("query") or ""),
                        user_role=user_role,
                    )
                    return ToolCallOutcome(tool_name=tool_name, ok=True, result=res)
                if tool_name == "execute_action":
                    res = self.execute_action(
                        target_id=str(arguments.get("target_id") or "REC-1001"),
                        action=str(arguments.get("action") or "update_status"),
                        idempotency_key=str(arguments.get("idempotency_key") or ""),
                        payload=dict(arguments.get("payload") or {}),
                        user_role=user_role,
                    )
                    span.attributes["ai_stack.deduplicated"] = bool(res.get("deduplicated"))
                    return ToolCallOutcome(
                        tool_name=tool_name,
                        ok=True,
                        result=res,
                        mutating=True,
                        deduplicated=bool(res.get("deduplicated")),
                    )
                return ToolCallOutcome(
                    tool_name=tool_name,
                    ok=False,
                    result={},
                    error=f"Unknown tool '{tool_name}'",
                )
            except Exception as exc:
                span.status = f"ERROR: {exc}"
                return ToolCallOutcome(
                    tool_name=tool_name,
                    ok=False,
                    result={},
                    mutating=self.is_mutating(tool_name),
                    error=str(exc),
                )
