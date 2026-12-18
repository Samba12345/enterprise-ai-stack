"""Standalone tests for L10 Simulator (S1-S10) and FastAPI Control Plane."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from app.simulator import StackSimulator


class TestL10Simulator(unittest.TestCase):
    def test_all_10_scenarios_pass_offline(self) -> None:
        sim = StackSimulator(auto_embedded_mock=True)
        try:
            report = sim.run_all()
        finally:
            sim.close()

        self.assertEqual(report["total"], 10)
        self.assertTrue(
            report["all_passed"],
            f"Simulator failures: {[r for r in report['results'] if not r['passed']]}",
        )
        self.assertEqual(report["passed"], 10)

    def test_web_ui_html_contains_all_console_sections(self) -> None:
        html_path = Path(__file__).parent / "web" / "index.html"
        self.assertTrue(html_path.exists())
        html = html_path.read_text(encoding="utf-8")
        self.assertIn("Layer Playground", html)
        self.assertIn("Live Trace Waterfall", html)
        self.assertIn("Human-in-the-Loop (HITL)", html)
        self.assertIn("/api/simulate", html)
        self.assertIn("/api/hitl/", html)


@unittest.skipUnless(
    importlib.util.find_spec("fastapi") is not None,
    "fastapi not installed in minimal Python environment",
)
class TestL10FastAPIControlPlane(unittest.TestCase):
    def test_control_plane_endpoints(self) -> None:
        from fastapi.testclient import TestClient

        from app.main import create_app

        with TestClient(create_app(auto_embedded_mock=True)) as client:
            self.assertEqual(client.get("/").status_code, 200)
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")

            for layer in ("l1", "l2", "l3", "l4", "l5", "l6", "l7", "l8"):
                resp = client.post(f"/api/layers/{layer}", json={"prompt": "How do I configure retry timeout CODE-504?"})
                self.assertEqual(resp.status_code, 200, f"Layer {layer} failed: {resp.text}")

            paused = client.post(
                "/api/chat",
                json={"prompt": "Please execute update on REC-4042", "user_role": "operator"},
            ).json()
            self.assertEqual(paused["status"], "interrupted")

            resumed = client.post(
                f"/api/hitl/{paused['thread_id']}/resume",
                json={"approved": True, "reason": "Verified"},
            ).json()
            self.assertEqual(resumed["status"], "completed")

            traces = client.get("/api/traces").json()
            self.assertGreater(len(traces["spans"]), 0)

            sse = client.get("/api/simulate")
            self.assertEqual(sse.status_code, 200)
            self.assertIn('"all_passed": true', sse.text)


if __name__ == "__main__":
    unittest.main()
