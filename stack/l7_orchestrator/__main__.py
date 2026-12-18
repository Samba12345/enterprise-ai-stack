"""Standalone CLI entrypoint for L7 Agent Orchestrator."""

from __future__ import annotations

import argparse
import json

from stack.l2_gateway.gateway import GatewayClient, GatewayConfig
from stack.l4_rag.seed import seed_corpus
from stack.l7_orchestrator.orchestrator import AgentOrchestrator


def main() -> None:
    parser = argparse.ArgumentParser(description="L7 Agent Orchestrator CLI")
    parser.add_argument(
        "--prompt",
        default="Please execute update on REC-4042",
        help="Prompt for the agent",
    )
    parser.add_argument("--role", default="operator", help="User role")
    parser.add_argument("--approve", action="store_true", help="Auto-approve HITL pause")
    args = parser.parse_args()

    gateway = GatewayClient(GatewayConfig.from_env())
    orch = AgentOrchestrator(gateway=gateway, use_postgres_checkpoints=False)
    seed_corpus(orch.rag_store)
    res = orch.run(args.prompt, user_role=args.role)
    if res.status == "interrupted" and args.approve:
        res = orch.resume(res.thread_id, approved=True)
    print(json.dumps(res.to_dict(), indent=2))


if __name__ == "__main__":
    main()
