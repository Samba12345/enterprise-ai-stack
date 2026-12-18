"""Standalone tests for L5 Bi-Temporal Facts and Lossless Audit Log Memory."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from stack.l5_memory.memory import AgentMemoryStore
from stack.l9_telemetry.telemetry import TelemetryManager


class TestL5Memory(unittest.TestCase):
    def setUp(self) -> None:
        self.telemetry = TelemetryManager(service_name="test-l5")
        self.mem = AgentMemoryStore(telemetry=self.telemetry, use_postgres=False)

    def test_s9_bi_temporal_supersession_and_point_in_time_recall(self) -> None:
        t1 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
        t2 = t1 + timedelta(hours=8)

        f_alpha = self.mem.upsert_fact(
            subject="entity:primary",
            predicate="assigned_owner",
            value="owner_alpha",
            session_id="sess-1",
            valid_from=t1,
        )
        f_beta = self.mem.upsert_fact(
            subject="entity:primary",
            predicate="assigned_owner",
            value="owner_beta",
            session_id="sess-2",
            valid_from=t2,
        )

        # Active fact reflects owner_beta; owner_alpha is closed and superseded_by owner_beta
        active = self.mem.get_active_facts(subject="entity:primary")
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].object_value, "owner_beta")
        self.assertEqual(f_alpha.valid_to, t2)
        self.assertEqual(f_alpha.superseded_by, f_beta.fact_id)

        # Point-in-time query during session 1 still resolves owner_alpha
        historical = self.mem.get_active_facts(
            subject="entity:primary",
            as_of=t1 + timedelta(hours=2),
        )
        self.assertEqual(len(historical), 1)
        self.assertEqual(historical[0].object_value, "owner_alpha")

        history = self.mem.get_fact_history(subject="entity:primary", predicate="assigned_owner")
        self.assertEqual([h.object_value for h in history], ["owner_alpha", "owner_beta"])

    def test_s9_lossless_exact_revision_id_audit_recall(self) -> None:
        target_rev = "9f3a8c1d4e7b2a09"
        self.mem.append_audit_log(
            session_id="sess-1",
            actor="agent-worker",
            event_type="state_revision",
            payload="Applied revision a1b2c3d4e5f60001 to entity:staging",
        )
        self.mem.append_audit_log(
            session_id="sess-2",
            actor="agent-worker",
            event_type="state_revision",
            payload=f"Applied revision {target_rev} updating CODE-504 policy",
        )

        hits = self.mem.search_audit_logs(target_rev)
        self.assertEqual(len(hits), 1)
        self.assertIn(target_rev, hits[0].payload)
        self.assertEqual(hits[0].event_type, "state_revision")


if __name__ == "__main__":
    unittest.main()
