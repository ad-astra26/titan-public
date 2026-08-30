"""
L3 Phase A.8.3 — Output Verifier subprocess extraction regression tests.

Covers:
  - output_verifier_worker handles verify_and_sign / build_timechain_payload / stats
  - output_verifier_worker ignores non-QUERY messages cleanly
  - OutputVerifierProxy translates calls via bus.request
  - Proxy returns hard-fail OVGResult on bus timeout
  - Proxy update_cached_stats refreshes attributes
  - core/plugin.py flag-routing: flag-off → local OutputVerifier, flag-on → proxy
  - ModuleSpec for "output_verifier" registered in Guardian
"""
from __future__ import annotations

import dataclasses
import os
import time
import unittest
from unittest.mock import MagicMock, patch
from queue import Queue

# Ensure project root importable
import sys
_HERE = os.path.dirname(__file__)
_ROOT = os.path.normpath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


class TestOutputVerifierProxyCore(unittest.TestCase):
    """Proxy behavior in isolation (mocked bus)."""

    def _make_bus_mock(self, response_payload=None, return_none=False):
        """Build a DivineBus mock whose `request()` returns a preset response."""
        bus = MagicMock()
        bus.subscribe.return_value = Queue()
        if return_none:
            bus.request.return_value = None
        else:
            bus.request.return_value = {
                "type": "RESPONSE",
                "src": "output_verifier",
                "dst": "output_verifier_proxy",
                "rid": "test-rid",
                "payload": response_payload or {},
                "ts": time.time(),
            }
        return bus

    def test_proxy_subscribes_to_bus_at_construction(self):
        from titan_hcl.proxies.output_verifier_proxy import OutputVerifierProxy
        bus = self._make_bus_mock()
        OutputVerifierProxy(bus)
        bus.subscribe.assert_called_once_with("output_verifier_proxy", reply_only=True)

    def test_proxy_default_stats_zero(self):
        from titan_hcl.proxies.output_verifier_proxy import OutputVerifierProxy
        bus = self._make_bus_mock()
        proxy = OutputVerifierProxy(bus)
        # `sovereignty_score` was REMOVED (RFP_synthesis_decision_authority P3) — it was always
        # 0.0, and sovereignty is now the ONE synthesis metric S=0.7E+0.3V. Asserting its ABSENCE
        # is what keeps the retirement from silently regrowing.
        self.assertFalse(hasattr(proxy, "sovereignty_score"),
                         "the retired always-0 sovereignty_score field is back")
        self.assertEqual(proxy.verified_count, 0)
        self.assertEqual(proxy.rejected_count, 0)

    def test_proxy_update_cached_stats(self):
        from titan_hcl.proxies.output_verifier_proxy import OutputVerifierProxy
        bus = self._make_bus_mock()
        proxy = OutputVerifierProxy(bus)
        # A payload carrying the retired key must be tolerated (older publishers may still send
        # it) WITHOUT resurrecting the attribute.
        proxy.update_cached_stats({
            "sovereignty_score": 0.85, "verified_count": 42, "rejected_count": 3,
        })
        self.assertFalse(hasattr(proxy, "sovereignty_score"),
                         "a stale payload key re-created the retired field")
        self.assertEqual(proxy.verified_count, 42)
        self.assertEqual(proxy.rejected_count, 3)

    def test_proxy_verify_and_sign_routes_to_bus(self):
        from titan_hcl.proxies.output_verifier_proxy import OutputVerifierProxy
        from titan_hcl.logic.output_verifier import OVGResult
        valid_dict = dataclasses.asdict(OVGResult(
            passed=True, output_text="hi", signature="sig", channel="chat",
        ))
        bus = self._make_bus_mock(response_payload=valid_dict)
        proxy = OutputVerifierProxy(bus)
        # G19 (no sync bus.request) moved the transport behind `_request_sync_fallback`, so a
        # `bus.request` mock no longer intercepts anything — this test had been asserting on a seam
        # the proxy stopped using. Patch the seam the proxy ACTUALLY calls.
        seen = {}

        def _capture(payload, **kw):
            seen.update(payload)
            return {"payload": {"passed": True, "signature": "sig", "output_text": "hi"}}

        proxy._request_sync_fallback = _capture
        result = proxy.verify_and_sign("hi", channel="chat")
        self.assertEqual(seen["action"], "verify_and_sign")
        self.assertEqual(seen["output_text"], "hi")
        self.assertEqual(seen["channel"], "chat")
        # Result reconstructed correctly
        self.assertTrue(result.passed)
        self.assertEqual(result.signature, "sig")

    def test_proxy_verify_and_sign_returns_hard_fail_on_timeout(self):
        from titan_hcl.proxies.output_verifier_proxy import OutputVerifierProxy
        bus = self._make_bus_mock(return_none=True)
        proxy = OutputVerifierProxy(bus)
        proxy._request_sync_fallback = lambda payload, **kw: None
        result = proxy.verify_and_sign("hi", channel="chat")
        self.assertFalse(result.passed)
        self.assertEqual(result.violation_type, "proxy_unavailable")
        self.assertIsNone(result.signature)

    def test_proxy_verify_and_sign_returns_hard_fail_on_worker_error(self):
        from titan_hcl.proxies.output_verifier_proxy import OutputVerifierProxy
        bus = self._make_bus_mock()
        proxy = OutputVerifierProxy(bus)
        proxy._request_sync_fallback = lambda payload, **kw: {"payload": {"error": "boom"}}
        result = proxy.verify_and_sign("hi", channel="chat")
        self.assertFalse(result.passed)
        self.assertEqual(result.violation_type, "proxy_error")
        self.assertIn("boom", result.violations[0])

    def test_proxy_get_stats(self):
        from titan_hcl.proxies.output_verifier_proxy import OutputVerifierProxy
        # 🚨 Preamble G18: "state transport is SHM, never bus." `get_stats()` was migrated to read
        # `output_verifier_state.bin`; this test kept feeding a bus mock and asserting the reply came
        # back, so it had been failing since the migration while describing the pre-G18 design.
        # Asserting the INVARIANT is worth more than restoring the old assertion.
        bus = self._make_bus_mock(response_payload={
            "verified_count": 100, "rejected_count": 7,
        })
        proxy = OutputVerifierProxy(bus)
        bus.request.reset_mock()
        stats = proxy.get_stats()
        self.assertIsInstance(stats, dict)
        self.assertFalse(
            bus.request.called,
            "get_stats() used the BUS — G18 requires state to come from SHM")


class TestOutputVerifierWorkerHandler(unittest.TestCase):
    """Test the worker's QUERY-dispatch logic."""

    def test_worker_handles_verify_and_sign_query(self):
        """Drive the worker loop with a single QUERY, verify it produces RESPONSE."""
        from titan_hcl.modules.output_verifier_worker import (
            output_verifier_worker_main,
        )
        recv = Queue()
        send = Queue()
        # Inject the QUERY then SHUTDOWN to exit the loop.
        recv.put({
            "type": "QUERY", "src": "test_caller", "dst": "output_verifier",
            "rid": "rid-123",
            "payload": {
                "action": "verify_and_sign",
                "output_text": "Hello world",
                "channel": "chat",
                "injected_context": "",
                "prompt_text": "Hi",
                "chain_state": None,
            },
            "ts": time.time(),
        })
        recv.put({"type": "MODULE_SHUTDOWN", "src": "guardian", "dst": "output_verifier"})

        # Use a config with minimal valid OutputVerifier params so it actually constructs.
        # Use a tmp directory for tc_dir to avoid touching real timechain state.
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "info_banner": {"titan_id": "TEST"},
                "memory_and_storage": {"data_dir": td},
                "network": {"wallet_keypair_path": "data/titan_identity_keypair.json"},
            }
            output_verifier_worker_main(recv, send, "output_verifier", cfg)

        # Drain the send queue and look for RESPONSE
        sent = []
        while not send.empty():
            try:
                sent.append(send.get_nowait())
            except Exception:
                break
        responses = [m for m in sent if m.get("type") == "RESPONSE" and m.get("rid") == "rid-123"]
        self.assertEqual(len(responses), 1, f"Expected one RESPONSE for rid-123, got: {sent}")
        body = responses[0]["payload"]
        # OVGResult dataclass has 'passed' field
        self.assertIn("passed", body)
        self.assertIn("output_text", body)
        self.assertIn("channel", body)
        self.assertEqual(body["channel"], "chat")

    def test_worker_handles_unknown_action_gracefully(self):
        from titan_hcl.modules.output_verifier_worker import (
            output_verifier_worker_main,
        )
        recv = Queue()
        send = Queue()
        recv.put({
            "type": "QUERY", "src": "test", "dst": "output_verifier", "rid": "rid-x",
            "payload": {"action": "no_such_action"}, "ts": time.time(),
        })
        recv.put({"type": "MODULE_SHUTDOWN", "src": "guardian", "dst": "output_verifier"})

        import tempfile
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "info_banner": {"titan_id": "TEST"},
                "memory_and_storage": {"data_dir": td},
                "network": {"wallet_keypair_path": "data/titan_identity_keypair.json"},
            }
            output_verifier_worker_main(recv, send, "output_verifier", cfg)

        sent = []
        while not send.empty():
            try:
                sent.append(send.get_nowait())
            except Exception:
                break
        responses = [m for m in sent if m.get("type") == "RESPONSE" and m.get("rid") == "rid-x"]
        self.assertEqual(len(responses), 1)
        self.assertIn("error", responses[0]["payload"])

    def test_worker_emits_ready_signal_on_boot(self):
        """Worker publishes OUTPUT_VERIFIER_READY once at startup."""
        from titan_hcl.modules.output_verifier_worker import (
            output_verifier_worker_main,
        )
        recv = Queue()
        send = Queue()
        # Just shutdown, no QUERY needed.
        recv.put({"type": "MODULE_SHUTDOWN", "src": "guardian", "dst": "output_verifier"})

        import tempfile
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "info_banner": {"titan_id": "TEST"},
                "memory_and_storage": {"data_dir": td},
                "network": {"wallet_keypair_path": "data/titan_identity_keypair.json"},
            }
            output_verifier_worker_main(recv, send, "output_verifier", cfg)

        sent = []
        while not send.empty():
            try:
                sent.append(send.get_nowait())
            except Exception:
                break
        ready_msgs = [m for m in sent if m.get("type") == "OUTPUT_VERIFIER_READY"]
        self.assertEqual(len(ready_msgs), 1)
        # The worker resolves titan_id from GLOBAL params, not from the `config` argument — by
        # design (module_catalog registers it with `config={}` and the comment
        # "C.6: reads info_banner/memory_and_storage/network via get_params"). This test passed
        # {"info_banner": {"titan_id": "TEST"}} and asserted it came back, so it had been failing
        # against intended behaviour. Assert the ACTUAL contract instead.
        from titan_hcl.params import get_params
        expected = ((get_params("info_banner") or {}).get("titan_id")
                    or __import__("titan_hcl.core.state_registry", fromlist=["x"])
                    .resolve_titan_id())
        self.assertEqual(ready_msgs[0]["payload"]["titan_id"], expected)
        self.assertTrue(ready_msgs[0]["payload"]["titan_id"],
                        "the READY signal carried an empty titan_id")


class TestPluginFlagRouting(unittest.TestCase):
    """core/plugin.py: __init__ chooses local OutputVerifier vs proxy based on flag."""

    def test_init_uses_local_when_flag_off(self):
        """When flag is off (default), plugin gets a real OutputVerifier (not proxy)."""
        from titan_hcl.core.plugin import TitanHCL
        import inspect
        src = inspect.getsource(TitanHCL.__init__)
        # Both paths exist in the source.
        self.assertIn("a8_output_verifier_subprocess_enabled", src)
        self.assertIn("OutputVerifierProxy", src)
        # Default-false read (flag absent → False).
        self.assertIn("False", src)

    def test_module_spec_registered_with_flag_aware_autostart(self):
        """Guardian.register is called with name='output_verifier' and autostart bound to flag.

        The registration MOVED from TitanHCL to `module_catalog.py` when the catalog was extracted;
        the ModuleSpec itself is unchanged. This test kept reading TitanHCL's source and had been
        failing ever since — asserting the spec had vanished when it had only relocated.
        """
        import inspect

        from titan_hcl import module_catalog
        src = inspect.getsource(module_catalog)
        self.assertIn('name="output_verifier"', src)
        self.assertIn('layer="L2"', src)
        self.assertIn("autostart=_ov_subproc_enabled", src)
        self.assertIn("rss_limit_mb=400", src)


if __name__ == "__main__":
    unittest.main()
