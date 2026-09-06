"""Tests for SharedBlackboard and DivineBus v2 dual-channel (Phase S1+S2)."""
import threading
import time
import pytest
from titan_hcl.shared_blackboard import SharedBlackboard
from titan_hcl.bus import DivineBus, BODY_STATE, MIND_STATE, IMPULSE


class TestSharedBlackboard:
    def test_write_and_read(self):
        bb = SharedBlackboard()
        bb.write("body", {"tensor": [0.5, 0.5, 0.5]})
        data, ts = bb.read("body")
        assert data == {"tensor": [0.5, 0.5, 0.5]}
        assert ts > 0

    def test_read_returns_latest(self):
        bb = SharedBlackboard()
        bb.write("body", {"v": 1})
        bb.write("body", {"v": 2})
        bb.write("body", {"v": 3})
        data, _ = bb.read("body")
        assert data["v"] == 3
        assert bb.stats["writes"] == 3

    def test_read_if_newer(self):
        bb = SharedBlackboard()
        bb.write("body", {"v": 1})
        _, ts = bb.read("body")
        time.sleep(0.01)
        bb.write("body", {"v": 2})
        result = bb.read_if_newer("body", ts)
        assert result is not None
        assert result["v"] == 2

    def test_read_if_newer_returns_none_when_stale(self):
        bb = SharedBlackboard()
        bb.write("body", {"v": 1})
        future = time.time() + 100
        result = bb.read_if_newer("body", future)
        assert result is None

    def test_read_nonexistent_key(self):
        bb = SharedBlackboard()
        data, ts = bb.read("nonexistent")
        assert data is None
        assert ts == 0.0

    def test_thread_safety(self):
        bb = SharedBlackboard()
        errors = []

        def writer(key, count):
            try:
                for i in range(count):
                    bb.write(key, {"i": i})
            except Exception as e:
                errors.append(e)

        def reader(key, count):
            try:
                for _ in range(count):
                    bb.read(key)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=writer, args=("k1", 100)),
            threading.Thread(target=writer, args=("k2", 100)),
            threading.Thread(target=reader, args=("k1", 100)),
            threading.Thread(target=reader, args=("k2", 100)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(errors) == 0
        assert bb.stats["writes"] == 200

    def test_stats(self):
        bb = SharedBlackboard()
        bb.write("a", {"v": 1})
        bb.write("b", {"v": 2})
        bb.read("a")
        stats = bb.stats
        assert stats["key_count"] == 2
        assert stats["writes"] == 2
        assert stats["reads"] == 1


class TestDivineBusBlackboard:
    def test_state_msg_written_to_blackboard(self):
        bus = DivineBus(maxsize=100)
        bus.subscribe("test")
        msg = {"type": BODY_STATE, "src": "body", "dst": "all",
               "ts": time.time(), "payload": {"tensor": [0.5]*5}}
        bus.publish(msg)
        data, ts = bus.blackboard.read("body_BODY_STATE")
        assert data is not None
        assert data["payload"]["tensor"] == [0.5]*5

    def test_event_msg_not_on_blackboard(self):
        bus = DivineBus(maxsize=100)
        bus.subscribe("test")
        msg = {"type": IMPULSE, "src": "spirit", "dst": "all",
               "ts": time.time(), "payload": {"impulse_id": 1}}
        bus.publish(msg)
        data, _ = bus.blackboard.read("spirit_IMPULSE")
        assert data is None  # IMPULSE is event, not state

    def test_blackboard_accessible_via_bus(self):
        bus = DivineBus(maxsize=100)
        assert bus.blackboard is not None
        assert isinstance(bus.blackboard, SharedBlackboard)

    def test_migrated_trinity_state_writes_the_blackboard_and_no_queue(self):
        """G18 — a migrated trinity STATE type reaches the blackboard, NOT a queue.

        This test previously asserted the opposite ("state messages still go to
        queues (dual-write)"). RFP_g18 §7.D / D-SPEC-162 (2026-06-22) put
        BODY_STATE / MIND_STATE / SPIRIT_STATE into `_STATE_NO_BROADCAST_TYPES`:
        their consumers read SHM, so the dst="all" fan-out is skipped ENTIRELY
        and only the latest-value blackboard write is kept. Asserting the removed
        half made a deliberate G18 migration look like a routing bug.
        """
        bus = DivineBus(maxsize=100)
        q = bus.subscribe("consumer")
        msg = {"type": BODY_STATE, "src": "body", "dst": "all",
               "ts": time.time(), "payload": {"tensor": [0.5] * 5}}
        bus.publish(msg)
        bb_data, _ = bus.blackboard.read("body_BODY_STATE")
        assert bb_data is not None, "the latest-value blackboard write is KEPT"
        from queue import Empty
        with pytest.raises(Empty):
            q.get_nowait()

    def test_unmigrated_state_type_still_dual_writes(self):
        """The dual-write is not gone — it is gone for the MIGRATED types only.

        OUTER_TRINITY_STATE is a STATE_MSG_TYPE in neither suppression set
        (`_STATE_NO_BROADCAST_TYPES` nor the high-rate `_HIGH_RATE_BROADCAST_TYPES`
        flood cap — SPHERE_PULSE is in the latter and would NOT arrive), so it must
        still reach both surfaces. Without this the suite would go green on a
        change that dropped every queue delivery, not just the three migrated ones.
        """
        from titan_hcl.bus import OUTER_TRINITY_STATE
        bus = DivineBus(maxsize=100)
        q = bus.subscribe("consumer")
        msg = {"type": OUTER_TRINITY_STATE, "src": "body", "dst": "all",
               "ts": time.time(), "payload": {"phase": 0.5}}
        bus.publish(msg)
        bb_data, _ = bus.blackboard.read("body_OUTER_TRINITY_STATE")
        assert bb_data is not None
        assert q.get_nowait()["type"] == OUTER_TRINITY_STATE
