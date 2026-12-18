"""Standalone DeepEval / deterministic CI quality gate tests for L8 Evals."""

from __future__ import annotations

import threading
import unittest
from pathlib import Path
from typing import Any

from infra.mock_llm.server import create_stdlib_server, engine as server_engine
from stack.l2_gateway.gateway import GatewayClient, GatewayConfig
from stack.l7_orchestrator.orchestrator import AgentOrchestrator
from stack.l8_evals.evaluator import EvalRunner, load_golden_cases
from stack.l9_telemetry.telemetry import TelemetryManager


class TestL8EvalsGate(unittest.TestCase):
    server: Any
    thread: threading.Thread
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        server_engine.reset_faults()
        cls.server = create_stdlib_server(host="127.0.0.1", port=0)
        port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{port}/v1"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_s10_golden_eval_ci_quality_gate(self) -> None:
        telemetry = TelemetryManager(service_name="test-l8")
        gateway = GatewayClient(
            config=GatewayConfig(
                gateway_url=self.base_url,
                fast_model="mock-fast",
                reasoning_model="mock-reasoning",
                fallback_model="mock-fallback",
                embedding_model="mock-embed",
            ),
            telemetry=telemetry,
        )
        orch = AgentOrchestrator(
            gateway=gateway,
            telemetry=telemetry,
            use_langgraph=False,
            use_postgres_checkpoints=False,
        )
        runner = EvalRunner(telemetry=telemetry)
        cases = load_golden_cases()
        self.assertGreaterEqual(len(cases), 6)

        scorecard = runner.evaluate_suite(orch, cases=cases)
        self.assertTrue(
            scorecard.gate_passed,
            f"Eval gate failed: {scorecard.to_dict()}",
        )
        self.assertEqual(scorecard.failed_cases, 0)
        self.assertGreaterEqual(scorecard.metric_averages["Faithfulness"], 0.9)
        self.assertGreaterEqual(scorecard.metric_averages["ContextualPrecision"], 0.9)
        self.assertGreaterEqual(scorecard.metric_averages["ContextualRecall"], 0.9)
        self.assertGreaterEqual(scorecard.metric_averages["ToolCorrectness"], 0.9)

    def test_promptfoo_config_exists_and_uses_gateway_boundary(self) -> None:
        cfg_path = Path(__file__).parent / "promptfooconfig.yaml"
        self.assertTrue(cfg_path.exists())
        text = cfg_path.read_text(encoding="utf-8")
        self.assertIn("http://localhost:4000/v1", text)
        self.assertIn("redteam:", text)


if __name__ == "__main__":
    unittest.main()
