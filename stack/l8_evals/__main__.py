"""Standalone CLI CI gate entrypoint for L8 Evals."""

from __future__ import annotations

import json
import sys

from stack.l2_gateway.gateway import GatewayClient, GatewayConfig
from stack.l7_orchestrator.orchestrator import AgentOrchestrator
from stack.l8_evals.evaluator import EvalRunner


def main() -> None:
    gateway = GatewayClient(GatewayConfig.from_env())
    orch = AgentOrchestrator(gateway=gateway, use_postgres_checkpoints=False)
    runner = EvalRunner()
    scorecard = runner.evaluate_suite(orch)
    print(json.dumps(scorecard.to_dict(), indent=2))
    sys.exit(0 if scorecard.gate_passed else 1)


if __name__ == "__main__":
    main()
