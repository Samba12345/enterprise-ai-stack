"""Standalone unit & HTTP tests for L2 Gateway, Semantic Cache, Failover, and Budgets."""

from __future__ import annotations

import threading
import unittest
from typing import Any

from infra.mock_llm.server import create_stdlib_server, engine as server_engine
from stack.l2_gateway.gateway import (
    BudgetExceededError,
    GatewayClient,
    GatewayConfig,
    select_tier,
)
from stack.l9_telemetry.telemetry import TelemetryManager


class TestL2Gateway(unittest.TestCase):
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

    def setUp(self) -> None:
        server_engine.reset_faults()
        self.telemetry = TelemetryManager(service_name="test-l2")
        self.gateway = GatewayClient(
            config=GatewayConfig(
                gateway_url=self.base_url,
                fast_model="mock-fast",
                reasoning_model="mock-reasoning",
                fallback_model="mock-fallback",
                embedding_model="mock-embed",
            ),
            telemetry=self.telemetry,
        )

    def test_tier_routing_selection(self) -> None:
        self.assertEqual(select_tier([{"role": "user", "content": "Hello"}]), "fast")
        self.assertEqual(
            select_tier([{"role": "user", "content": "Analyze the root cause of CODE-504"}]),
            "reasoning",
        )
        self.assertEqual(
            select_tier([{"role": "user", "content": "hi"}], has_tools=True),
            "reasoning",
        )

    def test_semantic_cache_hit_on_paraphrase(self) -> None:
        first = self.gateway.complete(
            [{"role": "user", "content": "How do I configure retry timeout CODE-504?"}],
            tier="fast",
        )
        self.assertFalse(first.cache_hit)
        self.assertGreater(first.total_tokens, 0)

        second = self.gateway.complete(
            [{"role": "user", "content": "Steps to configure retry timeout CODE-504 policy"}],
            tier="fast",
        )
        self.assertTrue(second.cache_hit)
        self.assertEqual(second.total_tokens, 0)
        self.assertEqual(second.cost_usd, 0.0)
        self.assertLess(second.duration_ms, 50.0)

        cross_tenant = self.gateway.complete(
            [{"role": "user", "content": "Steps to configure retry timeout CODE-504 policy"}],
            tier="fast",
            tenant_id="tenant-b",
        )
        self.assertFalse(cross_tenant.cache_hit)

    def test_circuit_breaker_failover_on_503(self) -> None:
        server_engine.set_fault("mock-reasoning", status_code=503, enabled=True)
        res = self.gateway.complete(
            [{"role": "user", "content": "Analyze multi-step policy evaluation"}],
            tier="reasoning",
            bypass_cache=True,
        )
        self.assertEqual(res.model, "mock-fallback")
        self.assertTrue(self.gateway.circuit_breaker.is_open("mock-reasoning"))

    def test_budget_cap_enforces_429(self) -> None:
        vkey = "sk-tenant-tiny-cap"
        self.gateway.ledger.set_limit(vkey, max_budget_usd=0.000001)

        first = self.gateway.complete(
            [{"role": "user", "content": "Analyze system partitioning strategy in detail"}],
            tier="reasoning",
            virtual_key=vkey,
            bypass_cache=True,
        )
        self.assertGreater(first.cost_usd, 0.000001)

        with self.assertRaises(BudgetExceededError) as ctx:
            self.gateway.complete(
                [{"role": "user", "content": "Another request"}],
                tier="reasoning",
                virtual_key=vkey,
                bypass_cache=True,
            )
        self.assertEqual(ctx.exception.status_code, 429)


if __name__ == "__main__":
    unittest.main()
