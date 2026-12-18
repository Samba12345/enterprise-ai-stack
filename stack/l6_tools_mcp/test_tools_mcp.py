"""Standalone tests for L6 MCP Tools (read, RBAC, idempotency) and A2A stub."""

from __future__ import annotations

import threading
import unittest
from typing import Any

from infra.mock_llm.server import create_stdlib_server, engine as server_engine
from stack.l2_gateway.gateway import GatewayClient, GatewayConfig
from stack.l4_rag.rag import HybridRAGStore
from stack.l4_rag.seed import seed_corpus
from stack.l6_tools_mcp.a2a import A2AClientStub
from stack.l6_tools_mcp.tools import ToolRegistry
from stack.l9_telemetry.telemetry import TelemetryManager


class TestL6ToolsMCP(unittest.TestCase):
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
        self.telemetry = TelemetryManager(service_name="test-l6")
        gateway = GatewayClient(
            config=GatewayConfig(
                gateway_url=self.base_url,
                fast_model="mock-fast",
                reasoning_model="mock-reasoning",
                fallback_model="mock-fallback",
                embedding_model="mock-embed",
            ),
            telemetry=self.telemetry,
        )
        self.rag = HybridRAGStore(gateway=gateway, telemetry=self.telemetry, use_postgres=False)
        seed_corpus(self.rag)
        self.registry = ToolRegistry(rag_store=self.rag, telemetry=self.telemetry)

    def test_read_tools_and_acl_search(self) -> None:
        rec = self.registry.execute("get_record", {"record_id": "REC-1001"})
        self.assertTrue(rec.ok)
        self.assertTrue(rec.result["found"])
        self.assertEqual(rec.result["record"]["id"], "REC-1001")

        search = self.registry.execute(
            "search_knowledge",
            {"query": "CODE-504 retry timeout"},
            user_role="member",
        )
        self.assertTrue(search.ok)
        self.assertGreater(search.result["count"], 0)

    def test_rbac_denies_viewer_and_allows_operator(self) -> None:
        denied = self.registry.execute(
            "execute_action",
            {
                "target_id": "REC-1001",
                "action": "archive",
                "idempotency_key": "idem-rbac-1",
            },
            user_role="viewer",
        )
        self.assertFalse(denied.ok)
        self.assertIn("not authorized", denied.error)

        allowed = self.registry.execute(
            "execute_action",
            {
                "target_id": "REC-1001",
                "action": "archive",
                "idempotency_key": "idem-rbac-2",
                "payload": {"status": "archived"},
            },
            user_role="operator",
        )
        self.assertTrue(allowed.ok)
        self.assertEqual(allowed.result["record"]["status"], "archived")
        self.assertEqual(allowed.result["record"]["version"], 2)

    def test_idempotency_key_prevents_duplicate_mutation(self) -> None:
        args = {
            "target_id": "REC-4042",
            "action": "approve",
            "idempotency_key": "idem-unique-42",
            "payload": {"status": "approved"},
        }
        first = self.registry.execute("execute_action", args, user_role="operator")
        self.assertTrue(first.ok)
        self.assertFalse(first.deduplicated)
        self.assertEqual(first.result["record"]["version"], 3)

        second = self.registry.execute("execute_action", args, user_role="operator")
        self.assertTrue(second.ok)
        self.assertTrue(second.deduplicated)
        self.assertEqual(second.result["record"]["version"], 3)

        conflicting = self.registry.execute(
            "execute_action",
            {**args, "action": "reject"},
            user_role="operator",
        )
        self.assertFalse(conflicting.ok)
        self.assertIn("different parameters", conflicting.error)

    def test_a2a_card_and_delegation(self) -> None:
        a2a = A2AClientStub(telemetry=self.telemetry)
        card = a2a.get_agent_card()
        self.assertIn("hitl", card.capabilities)
        res = a2a.delegate(target_agent="peer-worker", task="sync_state", payload={"id": "REC-1"})
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.output["acknowledged_task"], "sync_state")


if __name__ == "__main__":
    unittest.main()
