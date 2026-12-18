"""Standalone unit & HTTP tests for L1 Inference client."""

from __future__ import annotations

import threading
import unittest
from pathlib import Path
from typing import Any

from infra.mock_llm.engine import EMBEDDING_DIM
from infra.mock_llm.server import create_stdlib_server, engine as server_engine
from stack.l1_inference.client import (
    InferenceConfig,
    InferenceHTTPError,
    InferenceProvider,
    OpenAICompatibleClient,
)
from stack.l9_telemetry.telemetry import TelemetryManager


class TestL1Inference(unittest.TestCase):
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
        self.telemetry = TelemetryManager(service_name="test-l1")
        self.client = OpenAICompatibleClient(
            config=InferenceConfig(
                provider=InferenceProvider.MOCK,
                base_url=self.base_url,
                default_model="mock-fast",
                embedding_model="mock-embed",
            ),
            telemetry=self.telemetry,
        )

    def test_chat_tracks_ttft_tpot_and_emits_span(self) -> None:
        res = self.client.chat([{"role": "user", "content": "Explain retry configuration CODE-504"}])
        self.assertIn("CODE-504", res.content)
        self.assertGreater(res.ttft_ms, 0.0)
        self.assertGreater(res.tpot_ms, 0.0)
        self.assertGreater(res.total_tokens, 0)
        spans = self.telemetry.get_traces()
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["layer"], "L1")

    def test_streaming_chat_tracks_first_token_ttft(self) -> None:
        deltas = list(
            self.client.stream_chat([{"role": "user", "content": "Explain retry policy steps"}])
        )
        text = "".join(d.content for d in deltas)
        self.assertIn("retry policy", text)
        ttfts = [d.ttft_ms for d in deltas if d.ttft_ms is not None]
        self.assertEqual(len(ttfts), 1)
        self.assertGreater(ttfts[0], 0.0)

    def test_embeddings_and_http_error(self) -> None:
        vecs = self.client.embeddings(["hello", "world"])
        self.assertEqual(len(vecs), 2)
        self.assertEqual(len(vecs[0]), EMBEDDING_DIM)

        with self.assertRaises(InferenceHTTPError) as ctx:
            self.client.chat(
                [{"role": "user", "content": "hello"}],
                extra_headers={"X-Mock-Fail": "503"},
            )
        self.assertEqual(ctx.exception.status_code, 503)

    def test_zero_sdk_coupling_boundary(self) -> None:
        """Application stack code must never import litellm or proprietary model SDKs."""
        stack_root = Path("stack")
        for py_file in stack_root.rglob("*.py"):
            if py_file.name.startswith("test_"):
                continue
            source = py_file.read_text(encoding="utf-8")
            self.assertNotIn("import litellm", source, f"Found forbidden SDK import in {py_file}")
            self.assertNotIn("from litellm", source, f"Found forbidden SDK import in {py_file}")


if __name__ == "__main__":
    unittest.main()
