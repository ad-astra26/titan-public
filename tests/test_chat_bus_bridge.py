""""""
from __future__ import annotations

import asyncio
import inspect
import threading
import time
import unittest
from queue import Queue as ThreadQueue
from unittest.mock import AsyncMock, MagicMock


from titan_hcl import bus
from titan_hcl.api.chat_bridge_client import ChatBridgeClient


class TestChatBridgeClientInterface(unittest.TestCase):
    """Layer 1 — interface stability."""

    def test_request_async_is_coroutine(self):
        self.assertTrue(asyncio.iscoroutinefunction(ChatBridgeClient.request_async))

    def test_request_async_signature(self):
        sig = inspect.signature(ChatBridgeClient.request_async)
        params = list(sig.parameters)
        # self + src + dst + payload + timeout
        self.assertEqual(params, ["self", "src", "dst", "payload", "timeout"])
        self.assertEqual(sig.parameters["timeout"].default, 60.0)

    def test_handle_response_signature(self):
        sig = inspect.signature(ChatBridgeClient.handle_response)
        # self + msg
        self.assertEqual(list(sig.parameters), ["self", "msg"])

    def test_pending_count_starts_at_zero(self):
        c = ChatBridgeClient(send_queue=None)
        self.assertEqual(c.pending_count(), 0)


class TestChatBridgeClientSendPath(unittest.TestCase):
    """Layer 2 — request_async puts the right wire shape on send_queue."""

    def test_request_async_puts_query_on_send_queue(self):
        sq = ThreadQueue()
        client = ChatBridgeClient(send_queue=sq)

        async def runner():
            # Don't await full result — start the request, inspect what
            # got sent, then resolve manually so wait_for doesn't time out.
            task = asyncio.create_task(client.request_async(
                "chat_subproc", "chat_handler",
                {"action": "chat", "body": {"message": "hi"}},
                timeout=2.0,
            ))
            # Yield once so request_async runs through the put_nowait.
            await asyncio.sleep(0)
            self.assertFalse(sq.empty(), "send_queue should have the QUERY")
            msg = sq.get_nowait()
            self.assertEqual(msg["type"], bus.QUERY)
            self.assertEqual(msg["src"], "chat_subproc")
            self.assertEqual(msg["dst"], "chat_handler")
            self.assertIn("rid", msg)
            self.assertEqual(msg["payload"]["action"], "chat")
            self.assertEqual(msg["payload"]["body"]["message"], "hi")
            # Now feed a RESPONSE to resolve the Future, otherwise task
            # times out + emits a warning.
            client.handle_response({
                "type": bus.RESPONSE, "src": "chat_handler",
                "dst": "chat_subproc", "rid": msg["rid"],
                "payload": {"status_code": 200, "body": {}, "extra_headers": None},
                "ts": time.time(),
            })
            reply = await task
            self.assertIsNotNone(reply)

        asyncio.run(runner())

    def test_request_async_returns_none_when_send_queue_is_none(self):
        client = ChatBridgeClient(send_queue=None)

        async def runner():
            return await client.request_async("a", "b", {}, timeout=0.5)

        result = asyncio.run(runner())
        self.assertIsNone(result, "graceful degradation expected when no queue")


class TestChatBridgeClientReceivePath(unittest.TestCase):
    """Layer 3 — handle_response dispatches by rid; rejects non-matches."""

    def test_handle_response_rejects_non_response_type(self):
        client = ChatBridgeClient(send_queue=None)
        # No call to request_async — no pending entries; should always
        # return False for non-RESPONSE.
        self.assertFalse(client.handle_response({"type": bus.QUERY, "rid": "x"}))
        self.assertFalse(client.handle_response({"type": "OTHER", "rid": "x"}))

    def test_handle_response_rejects_unknown_rid(self):
        client = ChatBridgeClient(send_queue=None)
        self.assertFalse(client.handle_response({
            "type": bus.RESPONSE, "rid": "nonexistent-rid", "payload": {}}))

    def test_handle_response_rejects_non_dict(self):
        client = ChatBridgeClient(send_queue=None)
        self.assertFalse(client.handle_response("not-a-dict"))
        self.assertFalse(client.handle_response(None))

    def test_handle_response_resolves_matching_future(self):
        sq = ThreadQueue()
        client = ChatBridgeClient(send_queue=sq)

        async def runner():
            task = asyncio.create_task(client.request_async(
                "chat_subproc", "chat_handler", {"action": "chat"},
                timeout=2.0,
            ))
            await asyncio.sleep(0)
            msg = sq.get_nowait()
            rid = msg["rid"]
            # Simulate parent reply
            response = {
                "type": bus.RESPONSE, "src": "chat_handler",
                "dst": "chat_subproc", "rid": rid,
                "payload": {"status_code": 200, "body": {"response": "hello"}},
                "ts": time.time(),
            }
            self.assertTrue(client.handle_response(response))
            reply = await asyncio.wait_for(task, timeout=2.0)
            return reply

        reply = asyncio.run(runner())
        self.assertIsNotNone(reply)
        self.assertEqual(reply["payload"]["body"]["response"], "hello")


class TestChatBridgeRoundTrip(unittest.TestCase):
    """Layer 4 — full request → reply round-trip."""

    def test_round_trip_returns_reply_payload(self):
        sq = ThreadQueue()
        client = ChatBridgeClient(send_queue=sq)

        # Spin up a "parent" thread that consumes from sq + replies via
        # handle_response (mimics the real kernel→bus→parent→bus→
        # api_subprocess flow without standing up the actual bus).
        def parent_thread():
            msg = sq.get(timeout=2.0)
            response = {
                "type": bus.RESPONSE, "src": "chat_handler",
                "dst": "chat_subproc", "rid": msg["rid"],
                "payload": {
                    "status_code": 200,
                    "body": {"response": "answer", "session_id": "s1",
                             "mode": "Sovereign", "mood": "calm"},
                    "extra_headers": {"X-Titan-Verified": "true"},
                },
                "ts": time.time(),
            }
            client.handle_response(response)

        async def runner():
            t = threading.Thread(target=parent_thread, daemon=True)
            t.start()
            return await client.request_async(
                "chat_subproc", "chat_handler",
                {"action": "chat",
                 "body": {"message": "hi", "session_id": "s1"},
                 "claims": {"sub": "user1"},
                 "headers": {}},
                timeout=3.0,
            )

        reply = asyncio.run(runner())
        self.assertIsNotNone(reply)
        self.assertEqual(reply["payload"]["status_code"], 200)
        self.assertEqual(reply["payload"]["body"]["response"], "answer")
        self.assertEqual(reply["payload"]["extra_headers"]["X-Titan-Verified"], "true")

    def test_concurrent_requests_dont_collide_on_rid(self):
        """Multiple in-flight requests must each receive their own reply."""
        sq = ThreadQueue()
        client = ChatBridgeClient(send_queue=sq)

        # Parent thread: drain sq, build per-rid replies in random order.
        def parent_thread():
            msgs = []
            while len(msgs) < 3:
                msgs.append(sq.get(timeout=2.0))
            # Reply in REVERSE order to prove rid-matching (not FIFO).
            for msg in reversed(msgs):
                rid = msg["rid"]
                bodyresp = msg["payload"]["body"]["message"]
                client.handle_response({
                    "type": bus.RESPONSE, "src": "chat_handler",
                    "dst": "chat_subproc", "rid": rid,
                    "payload": {"status_code": 200,
                                "body": {"response": f"reply-to-{bodyresp}"}},
                    "ts": time.time(),
                })

        async def runner():
            t = threading.Thread(target=parent_thread, daemon=True)
            t.start()
            results = await asyncio.gather(
                client.request_async("chat_subproc", "chat_handler",
                    {"action": "chat", "body": {"message": "A"}}, 3.0),
                client.request_async("chat_subproc", "chat_handler",
                    {"action": "chat", "body": {"message": "B"}}, 3.0),
                client.request_async("chat_subproc", "chat_handler",
                    {"action": "chat", "body": {"message": "C"}}, 3.0),
            )
            return results

        results = asyncio.run(runner())
        self.assertEqual(len(results), 3)
        replies = [r["payload"]["body"]["response"] for r in results]
        # Each request gets its own reply matched by rid.
        self.assertIn("reply-to-A", replies)
        self.assertIn("reply-to-B", replies)
        self.assertIn("reply-to-C", replies)


class TestChatBridgeTimeout(unittest.TestCase):
    """Layer 5 — timeout handling."""

    def test_request_async_returns_none_on_timeout(self):
        sq = ThreadQueue()
        client = ChatBridgeClient(send_queue=sq)

        async def runner():
            # No parent thread → no reply ever arrives → timeout
            return await client.request_async(
                "chat_subproc", "chat_handler",
                {"action": "chat"},
                timeout=0.3,  # short but not too short
            )

        t0 = time.time()
        reply = asyncio.run(runner())
        elapsed = time.time() - t0
        self.assertIsNone(reply)
        self.assertGreater(elapsed, 0.2)  # waited the timeout
        self.assertLess(elapsed, 1.0)     # didn't deadlock

    def test_pending_cleaned_after_timeout(self):
        sq = ThreadQueue()
        client = ChatBridgeClient(send_queue=sq)

        async def runner():
            await client.request_async(
                "chat_subproc", "chat_handler", {"action": "chat"},
                timeout=0.2,
            )
            return client.pending_count()

        n = asyncio.run(runner())
        self.assertEqual(n, 0, "pending dict should be cleaned after timeout")


class TestChatEndpointRefusals(unittest.TestCase):
    """The refusals `/chat` makes BEFORE any work, on the path that makes them now: `titan_hcl/api/chat.py::chat`."""

    @staticmethod
    def _post(message: str, **app_state):
        from types import SimpleNamespace

        from titan_hcl.api.chat import ChatRequest, chat
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(**app_state)), headers={}, client=None)
        return asyncio.run(chat(ChatRequest(message=message), request, claims={"sub": "u"}))

    def test_an_empty_message_is_refused_with_400_before_any_service_is_asked(self):
        import json
        for blank in ("", "   \n"):
            resp = self._post(blank)               # no chat service installed at all: 400 must come first
            self.assertEqual(resp.status_code, 400, blank)
            self.assertIn("empty", json.loads(resp.body)["error"].lower())

    def test_no_chat_service_installed_is_503_not_a_crash(self):
        import json
        resp = self._post("hi")                    # app.state has no agno_proxy, no agno_bridge, no titan_hcl
        self.assertEqual(resp.status_code, 503)
        self.assertIn("unavailable", json.loads(resp.body)["error"].lower())


class TestCreateAppExposesChatBridgeBus(unittest.TestCase):
    """create_app accepts chat_bridge_bus parameter and exposes it on app.state — the contract chat.py Mode 2 depends
    on.
    """

    def test_create_app_signature_includes_chat_bridge_bus(self):
        from titan_hcl.api import create_app
        sig = inspect.signature(create_app)
        self.assertIn("chat_bridge_bus", sig.parameters)
        self.assertIsNone(sig.parameters["chat_bridge_bus"].default)

    def test_create_app_stores_chat_bridge_bus_on_app_state(self):
        """Source-inspection — runtime asserting requires booting the plugin which is heavy. Source-inspection is
        consistent with test_a8_thread_count.py pattern.
        """
        from titan_hcl.api import create_app as ca_mod
        src = inspect.getsource(ca_mod)
        self.assertIn("app.state.chat_bridge_bus = chat_bridge_bus", src)


if __name__ == "__main__":
    unittest.main()
