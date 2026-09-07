"""The failsafe watchdog's telemetry must report the watchdog's actual state."""
from typing import Any

import pytest

from titan_hcl.logic.meta_reasoning_state_publisher import MetaReasoningStatePublisher


class _Engine:
    """A meta-engine whose audit carries the PRODUCER's real failsafe shape."""

    def __init__(self, **overrides):
        self._failsafe = {
            "status": "disabled_failsafe",
            "total_failures": 42,
            "failsafe_trip_count": 3,
            "cooldown_remaining": 817,
            "disabled_reason": "severity_sum=9 >= 6",
            "window_size": 7,                 # ← 7 failures in the rolling window
            "unique_signatures_in_window": 4,
            "severity_sum_in_window": 9,
            "severity_trip_threshold": 6,
            "last_failure_ts": 1_757_000_000.0,
        }
        self._failsafe.update(overrides)

    def get_audit_stats(self) -> dict:
        return {"failsafe": dict(self._failsafe)}


def _failsafe_payload(engine: Any) -> dict:
    pub = MetaReasoningStatePublisher.__new__(MetaReasoningStatePublisher)
    payload = pub._compute_payload(engine)
    return payload.get("meta_cgn", {}).get("failsafe", {})


def test_recent_failures_reports_the_real_window():
    """THE CLAIM: a tripped watchdog must not report zero failures."""
    fs = _failsafe_payload(_Engine())
    assert fs.get("recent_failures") == 7, (
        f"recent_failures={fs.get('recent_failures')!r} while the producer's rolling window "
        f"holds 7 failures — the publisher is reading a key the producer never emits, so this "
        f"field is structurally zero and an operator reads 'all clear' from a tripped watchdog")


def test_the_trip_state_is_visible():
    """status/trip-count/cooldown are the fields that answer 'did it fire?'."""
    fs = _failsafe_payload(_Engine())
    assert fs.get("status") == "disabled_failsafe"
    assert fs.get("failsafe_trip_count") == 3, "the lifetime trip count is not published"
    assert fs.get("cooldown_remaining") == 817, "cooldown is not published"


def test_a_real_timestamp_is_published_not_a_phantom_key():
    """`last_check_ts` had no producer; `last_failure_ts` is real."""
    fs = _failsafe_payload(_Engine())
    assert fs.get("last_failure_ts") == 1_757_000_000.0
    assert "last_check_ts" not in fs, (
        "last_check_ts is still published — nothing computes it (the failsafe is evaluated "
        "per-failure, not on a periodic check), so it can only ever be 0.0")


def test_a_healthy_watchdog_still_reads_as_healthy():
    """The other direction — the fix must not invent failures."""
    fs = _failsafe_payload(_Engine(status="active", total_failures=0, failsafe_trip_count=0,
                                   window_size=0, severity_sum_in_window=0,
                                   last_failure_ts=0.0, cooldown_remaining=0))
    assert fs.get("status") == "active"
    assert fs.get("recent_failures") == 0
    assert fs.get("failsafe_trip_count") == 0


def test_a_missing_failsafe_block_degrades_safely():
    """Telemetry may never break the publisher that carries everything else."""
    class _Empty:
        def get_audit_stats(self):
            return {}
    fs = _failsafe_payload(_Empty())
    assert fs.get("status") == "unknown"
    assert fs.get("recent_failures") == 0
