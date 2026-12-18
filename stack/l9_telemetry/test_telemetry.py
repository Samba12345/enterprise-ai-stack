"""Standalone unit tests for L9 Telemetry."""

from __future__ import annotations

import json
import logging
import os
import unittest

from stack.l9_telemetry import conventions as conv
from stack.l9_telemetry.telemetry import (
    JsonLogFormatter,
    TelemetryManager,
    estimate_cost_usd,
    safe_telemetry_preview,
)


class TestL9Telemetry(unittest.TestCase):
    def test_nested_spans_and_metrics(self) -> None:
        tm = TelemetryManager(service_name="test-stack")
        tid = tm.start_trace()

        with tm.trace_span("root.chain", layer="L7", span_kind="CHAIN", trace_id=tid) as root:
            with tm.trace_span("child.llm", layer="L1", span_kind="LLM", trace_id=tid) as child:
                child.attributes[conv.GEN_AI_REQUEST_MODEL] = "fast-tier"
                cost = estimate_cost_usd("fast-tier", 100, 50)
                tm.record_llm_usage(
                    model="fast-tier",
                    input_tokens=100,
                    output_tokens=50,
                    ttft_ms=8.5,
                    tpot_ms=1.2,
                    duration_ms=25.0,
                    cost_usd=cost,
                )

        spans = tm.get_traces(trace_id=tid)
        self.assertEqual(len(spans), 2)
        child_span, root_span = spans[0], spans[1]
        self.assertEqual(child_span["parent_span_id"], root_span["span_id"])
        self.assertIsNone(root_span["parent_span_id"])
        self.assertEqual(child_span["attributes"][conv.OPENINFERENCE_SPAN_KIND], "LLM")

        tm.record_cache_hit(model="fast-tier")
        tm.record_guardrail_block(rail="input", reason="prompt_injection")
        summary = tm.get_metrics_summary()
        self.assertEqual(summary["total_requests"], 1)
        self.assertEqual(summary["total_input_tokens"], 100)
        self.assertEqual(summary["total_output_tokens"], 50)
        self.assertEqual(summary["cache_hits"], 1)
        self.assertEqual(summary["guardrail_blocks"], 1)
        self.assertGreater(summary["total_cost_usd"], 0.0)

    def test_json_log_formatter(self) -> None:
        formatter = JsonLogFormatter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Inference complete",
            args=(),
            exc_info=None,
        )
        record.structured = {"trace_id": "abc123", "model": "fast-tier"}
        parsed = json.loads(formatter.format(record))
        self.assertEqual(parsed["message"], "Inference complete")
        self.assertEqual(parsed["trace_id"], "abc123")

    def test_safe_telemetry_preview_redacts_by_default(self) -> None:
        prev = os.environ.pop("OTEL_CAPTURE_CONTENT", None)
        try:
            redacted = safe_telemetry_preview("secret-token-12345")
            self.assertTrue(redacted.startswith("[redacted len=18 sha256="))
            self.assertNotIn("secret-token", redacted)

            os.environ["OTEL_CAPTURE_CONTENT"] = "true"
            self.assertEqual(safe_telemetry_preview("secret-token-12345"), "secret-token-12345")
        finally:
            if prev is None:
                os.environ.pop("OTEL_CAPTURE_CONTENT", None)
            else:
                os.environ["OTEL_CAPTURE_CONTENT"] = prev


if __name__ == "__main__":
    unittest.main()
