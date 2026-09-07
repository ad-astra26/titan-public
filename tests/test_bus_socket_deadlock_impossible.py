"""deadlock-impossible regression test."""
from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from titan_hcl.core.bus_socket import BusSocketClient


def _make_client(name: str = "deadlock_test") -> BusSocketClient:
    return BusSocketClient(
        titan_id="T1",
        authkey=b"\x00" * 32,
        name=name,
        sock_path="/tmp/test_bus_deadlock.sock",
        topics=None,
    )


@pytest.mark.asyncio
async def test_main_thread_publish_during_broker_stall():
    """deadlock-impossible regression."""
    client = _make_client()

    fake_sock = MagicMock()
    client._sock = fake_sock

    # send_frame blocks forever — simulates a totally stalled broker.
    # The writer thread will be wedged here; the publisher (asyncio
    # MainThread) MUST NOT be.
    stall_event = threading.Event()

    def block_forever(sock, payload):
        stall_event.wait()  # never set during the test — blocks indefinitely

    sibling_completed = asyncio.Event()

    async def publisher_task():
        """Inside the asyncio MainThread loop — publishes once. Pre-fix this would call sock.sendall() and never return,
        wedging the loop.
        """
        # Use direct client.publish — same call path as the kernel's
        # _heartbeat_loop that triggered the production deadlock.
        client.publish({
            "type": "DEADLOCK_TEST",
            "src": "publisher_task",
            "dst": "guardian",
            "payload": {"trigger": "deadlock_regression"},
        })

    async def sibling_task():
        """Independent coroutine that just sleeps. Must complete regardless of what the publisher task does to the bus."""
        await asyncio.sleep(0.2)
        sibling_completed.set()

    with patch(
        "titan_hcl.core.bus_socket.send_frame",
        side_effect=block_forever,
    ):
        # Start the writer thread — it'll block on send_frame and
        # NEVER drain. That's exactly the production failure mode.
        client._writer_thread = threading.Thread(
            target=client._writer_loop, daemon=True,
            name=f"bus-writer-{client.name}")
        client._writer_thread.start()
        try:
            # Run BOTH tasks on the SAME asyncio loop. The whole
            # point of this test is that the publisher task does not
            # wedge the loop, so the sibling task can complete.
            await asyncio.wait_for(
                asyncio.gather(publisher_task(), sibling_task()),
                timeout=2.0,
            )
        finally:
            # Unblock the wedged writer thread so it can clean up.
            stall_event.set()
            client._stop_event.set()
            client._outbound_event.set()
            client._writer_thread.join(timeout=2.0)

    assert sibling_completed.is_set(), (
        "VIOLATION: asyncio MainThread was wedged by publish() during broker stall. Sibling task never completed. This "
        "is the exact failure mode py-spy diagnosed on T3 PID 3827138 at 2026-05-14 05:48 UTC (13.5h hang). The fix "
        "MUST ensure publish() returns after enqueue, NEVER blocks on socket I/O from the caller's thread."
    )


@pytest.mark.asyncio
async def test_main_thread_loop_remains_responsive_under_sustained_publish_storm():
    """Variant of the deadlock test with a publish STORM (100 publishes in tight loop) against a stalled broker. Pre-
    fix the first publish would wedge; sibling never runs. Post-fix all 100 enqueue + return; sibling runs in
    interleaved fashion with the storm.
    """
    client = _make_client()
    fake_sock = MagicMock()
    client._sock = fake_sock

    stall_event = threading.Event()

    def block_forever(sock, payload):
        stall_event.wait()

    sibling_counter = {"count": 0}

    async def publisher_task():
        for i in range(100):
            client.publish({
                "type": "STORM",
                "src": "publisher",
                "dst": "y",
                "payload": {"i": i},
            })
            # Tiny yield so the loop has a chance to schedule the sibling.
            await asyncio.sleep(0)

    async def sibling_task():
        for _ in range(10):
            await asyncio.sleep(0.01)
            sibling_counter["count"] += 1

    with patch(
        "titan_hcl.core.bus_socket.send_frame",
        side_effect=block_forever,
    ):
        client._writer_thread = threading.Thread(
            target=client._writer_loop, daemon=True,
            name=f"bus-writer-{client.name}")
        client._writer_thread.start()
        try:
            await asyncio.wait_for(
                asyncio.gather(publisher_task(), sibling_task()),
                timeout=2.0,
            )
        finally:
            stall_event.set()
            client._stop_event.set()
            client._outbound_event.set()
            client._writer_thread.join(timeout=2.0)

    assert sibling_counter["count"] == 10, (
        f"Sibling task only ticked {sibling_counter['count']}/10 — the asyncio loop was wedged by the publish storm. requires publish() to "
        f"return after enqueue without blocking."
    )
