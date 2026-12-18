"""Standalone CLI entrypoint for L1 Inference."""

from __future__ import annotations

import argparse
import json

from stack.l1_inference.client import InferenceConfig, OpenAICompatibleClient


def main() -> None:
    parser = argparse.ArgumentParser(description="L1 OpenAI-compatible inference CLI")
    parser.add_argument("--prompt", default="Summarize retry timeout configuration CODE-504", help="User prompt")
    parser.add_argument("--model", default=None, help="Target model alias")
    parser.add_argument("--stream", action="store_true", help="Use SSE streaming")
    args = parser.parse_args()

    client = OpenAICompatibleClient(InferenceConfig.from_env())
    messages = [{"role": "user", "content": args.prompt}]
    if args.stream:
        ttft = None
        chunks: list[str] = []
        for delta in client.stream_chat(messages, model=args.model):
            if delta.ttft_ms is not None:
                ttft = delta.ttft_ms
            if delta.content:
                chunks.append(delta.content)
        print(json.dumps({"content": "".join(chunks), "ttft_ms": ttft}, indent=2))
    else:
        res = client.chat(messages, model=args.model)
        print(
            json.dumps(
                {
                    "model": res.model,
                    "content": res.content,
                    "ttft_ms": res.ttft_ms,
                    "tpot_ms": res.tpot_ms,
                    "total_tokens": res.total_tokens,
                    "cost_usd": res.cost_usd,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
