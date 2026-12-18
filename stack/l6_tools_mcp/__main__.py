"""Standalone CLI entrypoint for L6 MCP Tools & A2A."""

from __future__ import annotations

import argparse
import json

from stack.l6_tools_mcp.a2a import A2AClientStub
from stack.l6_tools_mcp.server import create_fastmcp_server
from stack.l6_tools_mcp.tools import ToolRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description="L6 FastMCP Tools & A2A CLI")
    parser.add_argument("--serve", action="store_true", help="Run FastMCP stdio server")
    parser.add_argument("--record-id", default="REC-1001", help="Record ID to fetch")
    args = parser.parse_args()

    registry = ToolRegistry()
    if args.serve:
        mcp = create_fastmcp_server(registry)
        mcp.run()
        return

    read_outcome = registry.execute("get_record", {"record_id": args.record_id})
    write_outcome = registry.execute(
        "execute_action",
        {
            "target_id": args.record_id,
            "action": "verify",
            "idempotency_key": "idem-cli-probe-1",
            "payload": {"status": "verified"},
        },
        user_role="operator",
    )
    a2a = A2AClientStub().delegate(target_agent="peer-agent", task="verify_status")
    print(
        json.dumps(
            {
                "read_outcome": read_outcome.result,
                "write_outcome": write_outcome.result,
                "a2a_status": a2a.status,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
