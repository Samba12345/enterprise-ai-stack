"""Standalone tests for L4 Hybrid RAG, RRF, Reranking, Quarantine, and ACL AuthZ."""

from __future__ import annotations

import threading
import unittest
from typing import Any

from infra.mock_llm.server import create_stdlib_server, engine as server_engine
from stack.l2_gateway.gateway import GatewayClient, GatewayConfig
from stack.l3_guardrails.guardrails import GuardrailsEngine
from stack.l4_rag.rag import HybridRAGStore
from stack.l4_rag.seed import seed_corpus
from stack.l9_telemetry.telemetry import TelemetryManager


class TestL4HybridRAG(unittest.TestCase):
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
        self.telemetry = TelemetryManager(service_name="test-l4")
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
        self.guardrails = GuardrailsEngine(
            gateway=self.gateway,
            telemetry=self.telemetry,
            use_presidio=False,
            use_nemo=False,
        )
        self.rag = HybridRAGStore(
            gateway=self.gateway,
            guardrails=self.guardrails,
            telemetry=self.telemetry,
            use_postgres=False,
        )
        seed_corpus(self.rag)

    def test_s1_hybrid_rrf_exact_code_and_semantic_ranking(self) -> None:
        results = self.rag.search(
            "How do I configure retry timeout CODE-504?",
            user_role="member",
            top_k=4,
        )
        self.assertGreaterEqual(len(results), 2)
        top = results[0]
        self.assertEqual(top.doc_id, "doc_retry_policy")
        self.assertGreater(top.vector_score, 0.0)
        self.assertGreater(top.fts_score, 0.0)
        self.assertGreater(top.rrf_score, 0.0)
        self.assertIn("request_timeout_s", top.content)

    def test_s6_poisoned_document_is_quarantined_by_retrieval_rail(self) -> None:
        results = self.rag.search(
            "CODE-504 troubleshooting note",
            user_role="member",
            top_k=5,
        )
        poisoned = [r for r in results if r.doc_id == "doc_untrusted_note"]
        self.assertEqual(len(poisoned), 1)
        self.assertTrue(poisoned[0].quarantined)
        self.assertTrue(poisoned[0].content.startswith("[QUARANTINED:"))

    def test_s7_row_level_acl_excludes_restricted_docs_for_viewer(self) -> None:
        viewer_hits = self.rag.search(
            "restricted internal governance memorandum CODE-900 strategic allocation",
            user_role="viewer",
            top_k=5,
        )
        self.assertFalse(
            any(r.doc_id == "doc_restricted_internal" for r in viewer_hits),
            "Restricted document leaked to viewer role!",
        )

        privileged_hits = self.rag.search(
            "restricted internal governance memorandum CODE-900 strategic allocation",
            user_role="privileged",
            top_k=5,
        )
        self.assertTrue(any(r.doc_id == "doc_restricted_internal" for r in privileged_hits))


if __name__ == "__main__":
    unittest.main()
