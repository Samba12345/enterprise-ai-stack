"""Standalone CLI entrypoint for L2 Gateway."""

from __future__ import annotations

import argparse
import json

from stack.l2_gateway.gateway import GatewayClient, GatewayConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="L2 AI Gateway CLI")
    parser.add_argument("--prompt", default="Summarize retry timeout configuration CODE-504", help="Prompt to route")
    parser.add_argument("--tier", default=None, help="Optional tier override (fast|reasoning)")
    args = parser.parse_args()

    client = GatewayClient(GatewayConfig.from_env())
    res = client.complete([{"role": "user", "content": args.prompt}], tier=args.tier)
    print(
        json.dumps(
            {
                "model": res.model,
                "content": res.content,
                "cache_hit": res.cache_hit,
                "cost_usd": res.cost_usd,
                "duration_ms": res.duration_ms,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
