"""Standalone CLI entrypoint for L4 Hybrid RAG."""

from __future__ import annotations

import argparse
import json

from stack.l2_gateway.gateway import GatewayClient, GatewayConfig
from stack.l3_guardrails.guardrails import GuardrailsEngine
from stack.l4_rag.rag import HybridRAGStore
from stack.l4_rag.seed import seed_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="L4 Hybrid RAG CLI probe")
    parser.add_argument("--query", default="How do I configure retry timeout CODE-504?", help="Search query")
    parser.add_argument("--role", default="member", help="User ACL role")
    parser.add_argument("--top-k", type=int, default=3, help="Number of results")
    args = parser.parse_args()

    gateway = GatewayClient(GatewayConfig.from_env())
    guardrails = GuardrailsEngine(gateway=gateway, use_presidio=False, use_nemo=False)
    store = HybridRAGStore(gateway=gateway, guardrails=guardrails)
    seed_corpus(store)
    results = store.search(args.query, user_role=args.role, top_k=args.top_k)
    print(
        json.dumps(
            [
                {
                    "doc_id": r.doc_id,
                    "rrf_score": r.rrf_score,
                    "rerank_score": r.rerank_score,
                    "quarantined": r.quarantined,
                    "content": r.content,
                }
                for r in results
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
