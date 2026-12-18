"""FastMCP server adapter exposing L6 tools over MCP protocol."""

from __future__ import annotations

from typing import Any

from stack.l6_tools_mcp.tools import ToolRegistry


def create_fastmcp_server(registry: ToolRegistry | None = None) -> Any:
    """Build a FastMCP server instance wrapping ToolRegistry if fastmcp is installed."""
    from fastmcp import FastMCP

    reg = registry or ToolRegistry()
    mcp = FastMCP("enterprise-ai-stack-tools")

    @mcp.tool()
    def get_record(record_id: str) -> dict[str, Any]:
        """Read-only lookup of a generic system record by record_id."""
        return reg.get_record(record_id)

    @mcp.tool()
    def search_knowledge(query: str, user_role: str = "member") -> dict[str, Any]:
        """Read-only hybrid search across authorized knowledge."""
        return reg.search_knowledge(query, user_role=user_role)

    @mcp.tool()
    def execute_action(
        target_id: str,
        action: str,
        idempotency_key: str,
        payload: dict[str, Any] | None = None,
        user_role: str = "operator",
    ) -> dict[str, Any]:
        """RBAC-protected idempotent mutating action."""
        return reg.execute_action(
            target_id=target_id,
            action=action,
            idempotency_key=idempotency_key,
            payload=payload,
            user_role=user_role,
        )

    return mcp
