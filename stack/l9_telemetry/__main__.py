"""Standalone CLI entrypoint for L9 Telemetry verification."""

from __future__ import annotations

import argparse
import json

from stack.l9_telemetry import conventions as conv
from stack.l9_telemetry.telemetry import TelemetryManager, estimate_cost_usd


def main() -> None:
    parser = argparse.ArgumentParser(description="L9 Telemetry standalone probe")
    parser.add_argument("--demo", action="store_true", help="Emit sample GenAI span & metrics")
    args = parser.parse_args()

    tm = TelemetryManager()
    tid = tm.start_trace()
    with tm.trace_span("l9.demo_inference", layer="L1", span_kind="LLM", trace_id=tid) as span:
        span.attributes[conv.GEN_AI_REQUEST_MODEL] = "fast-tier"
        span.attributes[conv.GEN_AI_USAGE_INPUT_TOKENS] = 24
        span.attributes[conv.GEN_AI_USAGE_OUTPUT_TOKENS] = 18
        cost = estimate_cost_usd("fast-tier", 24, 18)
        tm.record_llm_usage(
            model="fast-tier",
            input_tokens=24,
            output_tokens=18,
            ttft_ms=11.4,
            tpot_ms=1.8,
            duration_ms=42.0,
            cost_usd=cost,
        )

    output = {
        "trace_id": tid,
        "demo": args.demo,
        "spans": tm.get_traces(trace_id=tid),
        "metrics": tm.get_metrics_summary(),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
