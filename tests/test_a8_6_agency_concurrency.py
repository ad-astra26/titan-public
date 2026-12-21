"""L3 — Agency subprocess concurrency / ordering tests."""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from queue import Queue
import pytest

# Persistence resolves through TITAN_DATA_DIR; without this the objects built here write the repo's
# data/ (the LIVE Titan's state in the shared checkout). Guarded by conftest's data/ write detector.
pytestmark = pytest.mark.usefixtures("titan_data_dir")

_HERE = os.path.dirname(__file__)
_ROOT = os.path.normpath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


class TestAgencyWorkerQueryOrdering(unittest.TestCase):
    """Worker processes QUERY messages serially + emits RESPONSE in order."""

    def _make_cfg(self, td: str) -> dict:
        return {
            "info_banner": {"titan_id": "TEST"},
            "memory_and_storage": {"data_dir": td},
            "inference": {"ollama_cloud_api_key": "", "venice_api_key": ""},
            "agency": {"enabled": True, "llm_budget_per_hour": 100},
            "stealth_sage": {},
            "expressive": {"output_path": td},
            "audio": {"max_duration_seconds": 30, "sample_rate": 44100},
            "knowledge_pipeline": {"budgets": {}},
            "network": {"wallet_keypair_path": "data/titan_identity_keypair.json"},
        }

    def test_ten_concurrent_queries_responses_in_order(self):
        """Inject 10 handle_intent QUERYs back-to-back; expect 10 RESPONSEs in the same rid order. This is the unit-level
        guarantor for the 7d soak gate.
        """
        from titan_hcl.modules.agency_worker import agency_worker_main
        recv, send = Queue(), Queue()

        # Inject 10 IMPULSEs back-to-back, each with a distinct rid + impulse_id
        for i in range(10):
            recv.put({
                "type": "QUERY", "src": "test_caller", "dst": "agency_worker",
                "rid": f"rid-{i:02d}",
                "payload": {
                    "action": "handle_intent",
                    "intent": {
                        "posture": "meditate",
                        "urgency": 0.3,
                        "impulse_id": i,
                        "source_layer": "spirit",
                        "source_dims": [0],
                        "deficit_values": [0.2],
                        "trinity_snapshot": {},
                    },
                },
                "ts": time.time(),
            })
        recv.put({"type": "MODULE_SHUTDOWN", "src": "guardian", "dst": "agency_worker"})

        with tempfile.TemporaryDirectory() as td:
            agency_worker_main(recv, send, "agency_worker", self._make_cfg(td))

        # Drain — extract RESPONSEs in send order
        responses = []
        while not send.empty():
            try:
                m = send.get_nowait()
            except Exception:
                break
            if m.get("type") == "RESPONSE":
                responses.append(m)

        # Expect exactly 10 RESPONSEs, rid order preserved
        self.assertEqual(len(responses), 10,
                         f"Expected 10 RESPONSEs, got {len(responses)}: "
                         f"{[r.get('rid') for r in responses]}")
        for i, r in enumerate(responses):
            self.assertEqual(r["rid"], f"rid-{i:02d}",
                             f"Response #{i} has wrong rid — ordering inverted: "
                             f"got {r['rid']}, expected rid-{i:02d}")

    def test_mixed_action_types_responses_in_order(self):
        """Worker handles different actions (handle_intent, agency_stats, assess) interleaved + RESPONSE rid order
        matches QUERY arrival order.
        """
        from titan_hcl.modules.agency_worker import agency_worker_main
        recv, send = Queue(), Queue()

        # 5 mixed QUERYs in deterministic order
        recv.put({
            "type": "QUERY", "src": "t", "dst": "agency_worker",
            "rid": "Q1", "payload": {"action": "agency_stats"},
            "ts": time.time(),
        })
        recv.put({
            "type": "QUERY", "src": "t", "dst": "agency_worker",
            "rid": "Q2",
            "payload": {
                "action": "handle_intent",
                "intent": {"posture": "rest", "impulse_id": 1, "trinity_snapshot": {}},
            },
            "ts": time.time(),
        })
        recv.put({
            "type": "QUERY", "src": "t", "dst": "agency_worker",
            "rid": "Q3", "payload": {"action": "assessment_stats"},
            "ts": time.time(),
        })
        recv.put({
            "type": "QUERY", "src": "t", "dst": "agency_worker",
            "rid": "Q4",
            "payload": {
                "action": "assess",
                "action_result": {
                    "action_id": 1, "impulse_id": 1, "posture": "rest",
                    "helper": "infra_inspect", "success": True,
                    "result": "system_ok", "enrichment_data": {},
                    "error": None,
                },
            },
            "ts": time.time(),
        })
        recv.put({
            "type": "QUERY", "src": "t", "dst": "agency_worker",
            "rid": "Q5", "payload": {"action": "agency_stats"},
            "ts": time.time(),
        })
        recv.put({"type": "MODULE_SHUTDOWN", "src": "guardian", "dst": "agency_worker"})

        with tempfile.TemporaryDirectory() as td:
            agency_worker_main(recv, send, "agency_worker", self._make_cfg(td))

        # Drain RESPONSE messages in send order
        responses = []
        while not send.empty():
            try:
                m = send.get_nowait()
            except Exception:
                break
            if m.get("type") == "RESPONSE":
                responses.append(m["rid"])

        # Order preserved
        self.assertEqual(responses, ["Q1", "Q2", "Q3", "Q4", "Q5"],
                         f"RESPONSE rid order violated: {responses}")


class TestAgencyWorkerStatsBroadcast(unittest.TestCase):
    """AGENCY_STATS + ASSESSMENT_STATS broadcasts emitted at boot if loop runs long enough (the 60s tick is too long
    for unit tests, so we verify the broadcast structure is right when triggered).
    """

    def test_boot_is_the_booted_slot_and_agency_ready_carries_the_helpers(self):
        """AGENCY_READY stays — the domain event the parent seeds its proxy cache from — and carries the helper list with
        a count that matches it.
        """
        import threading
        from titan_hcl.core.module_state import ModuleStateReader
        from titan_hcl.modules.agency_worker import agency_worker_main
        recv, send = Queue(), Queue()
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "info_banner": {"titan_id": "T-X"},
                "memory_and_storage": {"data_dir": td},
                "inference": {"ollama_cloud_api_key": "", "venice_api_key": ""},
                "agency": {"enabled": True, "llm_budget_per_hour": 10},
                "stealth_sage": {}, "expressive": {"output_path": td},
                "audio": {"max_duration_seconds": 30, "sample_rate": 44100},
                "knowledge_pipeline": {"budgets": {}},
                "network": {"wallet_keypair_path": "data/titan_identity_keypair.json"},
            }
            worker = threading.Thread(
                target=agency_worker_main, args=(recv, send, "agency_worker", cfg), daemon=True)
            worker.start()
            try:
                reader = ModuleStateReader(module_name="agency_worker")
                seen, deadline = None, time.time() + 20.0
                while time.time() < deadline and seen != "booted":
                    seen = getattr(reader.read(), "state", None)
                    time.sleep(0.02)
                reader.close()
            finally:
                recv.put({"type": "MODULE_SHUTDOWN", "src": "guardian", "dst": "agency_worker"})
                worker.join(timeout=20.0)
            self.assertFalse(worker.is_alive())
        self.assertEqual(seen, "booted")
        sent = []
        while not send.empty():
            try:
                sent.append(send.get_nowait())
            except Exception:
                break
        self.assertEqual([m for m in sent if m.get("type") == "MODULE_READY"], [])
        agency_ready = [m for m in sent if m.get("type") == "AGENCY_READY"]
        self.assertEqual(len(agency_ready), 1)
        payload = agency_ready[0]["payload"]
        self.assertIsInstance(payload["helpers"], list)
        self.assertGreater(len(payload["helpers"]), 0)
        self.assertEqual(payload["helper_count"], len(payload["helpers"]))


if __name__ == "__main__":
    unittest.main()
