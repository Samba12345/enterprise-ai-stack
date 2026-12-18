"""Standalone CLI entrypoint for L5 Persistent Agent Memory."""

from __future__ import annotations

import argparse
import json

from stack.l5_memory.memory import AgentMemoryStore


def main() -> None:
    parser = argparse.ArgumentParser(description="L5 Bi-Temporal & Audit Memory CLI probe")
    parser.add_argument("--rev", default="9f3a8c1d4e7b2a09", help="Revision ID to store and recall")
    args = parser.parse_args()

    mem = AgentMemoryStore(use_postgres=False)
    f1 = mem.upsert_fact(subject="entity:primary", predicate="assigned_owner", value="owner_alpha", session_id="s1")
    f2 = mem.upsert_fact(subject="entity:primary", predicate="assigned_owner", value="owner_beta", session_id="s2")
    mem.append_audit_log(
        session_id="s2",
        actor="system-agent",
        event_type="state_revision",
        payload=f"Applied revision {args.rev} to entity:primary",
    )

    active = mem.get_active_facts(subject="entity:primary")
    history = mem.get_fact_history(subject="entity:primary", predicate="assigned_owner")
    audit_hits = mem.search_audit_logs(args.rev)

    print(
        json.dumps(
            {
                "active_fact": active[0].object_value if active else None,
                "superseded_id": f1.superseded_by == f2.fact_id,
                "history_count": len(history),
                "audit_recall": [h.payload for h in audit_hits],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
