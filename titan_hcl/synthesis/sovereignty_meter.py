"""SovereigntyRatioMeter — the headline sovereignty metric ( P3)."""

from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Optional

__all__ = [
    "SovereigntyRatioMeter",
    "WINDOW_SECONDS",
    "boot_seed_from_marks",
]

WINDOW_SECONDS = {
    "24h": 24 * 3600,
    "7d": 7 * 24 * 3600,
    "all": None,  # unbounded
}


class SovereigntyRatioMeter:
    """Rolling-window mean of the per-reply sovereignty score S. Thread-safe."""

    def __init__(
        self,
        *,
        windows: Optional[list] = None,
        max_marks: int = 50000,
        clock=None,
        on_record: Optional[Callable[[float, float], None]] = None,
    ) -> None:
        self._windows = list(windows) if windows else ["24h", "7d", "all"]
        import time as _time
        self._clock = clock or _time.time
        self._marks: deque = deque(maxlen=max_marks)
        self._lock = threading.Lock()
        self._all_time = [0, 0.0, 0.0, 0.0]
        self._on_record = on_record

    # ── recording ─────────────────────────────────────────────────────

    def record_reply(
        self, s: float, ts: Optional[float] = None, *,
        e: float = 0.0, v: float = 0.0, _persist: bool = True,
    ) -> None:
        """Record one completed reply's sovereignty score `s ∈ [0,1]` + its components `e`/`v ∈ [0,1]` (the E/V of `S =
        0.7·E + 0.3·V`).
        """
        t = float(ts if ts is not None else self._clock())
        sv = _clamp01(s)
        ev = _clamp01(e)
        vv = _clamp01(v)
        with self._lock:
            self._marks.append((t, sv, ev, vv))
            self._all_time[0] += 1
            self._all_time[1] += sv
            self._all_time[2] += ev
            self._all_time[3] += vv
        if _persist and self._on_record is not None:
            try:
                self._on_record(t, sv, ev, vv)
            except Exception:
                pass

    def set_all_time(self, replies: int, sum_s: float, sum_e: float = 0.0,
                     sum_v: float = 0.0) -> None:
        """Set the `all` window to the totals of the durable history."""
        with self._lock:
            self._all_time = [max(0, int(replies)), float(sum_s),
                              float(sum_e), float(sum_v)]

    # ── compute ───────────────────────────────────────────────────────

    def compute(self, now_ts: Optional[float] = None) -> dict:
        """Return {window: {replies, sovereignty, e, v, trend}} for each window."""
        now = float(now_ts if now_ts is not None else self._clock())
        with self._lock:
            marks = list(self._marks)
            all_time = tuple(self._all_time)
        out: dict = {}
        for w in self._windows:
            span = WINDOW_SECONDS.get(w)
            if span is None:
                out[w] = self._all_time_stats(all_time)
            else:
                out[w] = self._window_stats(marks, now, span)
        return out

    @staticmethod
    def _all_time_stats(all_time) -> dict:
        n, ss, se, sv = all_time
        return {
            "replies": n,
            "sovereignty": round(ss / n, 4) if n else None,
            "e": round(se / n, 4) if n else None,
            "v": round(sv / n, 4) if n else None,
            "trend": None,
        }

    def last_known(self, window: str = "7d") -> Optional[dict]:
        """The last headline that was true: the `window` mean AS OF THE LAST REPLY, with that reply's timestamp —
        `{as_of, window, replies, sovereignty, e, v}`. None when no mark is held (Titan never replied).
        """
        with self._lock:
            marks = list(self._marks)
        if not marks:
            return None
        as_of = max(self._mark_fields(m)[0] for m in marks)
        stats = self._window_stats(marks, as_of, WINDOW_SECONDS[window])
        return {
            "as_of": as_of, "window": window, "replies": stats["replies"],
            "sovereignty": stats["sovereignty"], "e": stats["e"], "v": stats["v"],
        }

    @staticmethod
    def _mark_fields(m):
        """Unpack a mark tolerantly: (ts, s) legacy or (ts, s, e, v) current."""
        t = m[0]
        s = m[1]
        e = m[2] if len(m) > 2 else 0.0
        v = m[3] if len(m) > 3 else 0.0
        return t, s, e, v

    def _window_stats(self, marks, now, span) -> dict:
        if span is None:
            lo, prev_lo = float("-inf"), None
        else:
            lo = now - span
            prev_lo = now - 2 * span
        cur = [self._mark_fields(m) for m in marks if self._mark_fields(m)[0] >= lo]
        replies = len(cur)
        if not replies:
            # No reply in the window is NO VALUE — never a score of zero
            # A reader that needs a number takes `last_known`.
            return {"replies": 0, "sovereignty": None, "e": None, "v": None,
                    "trend": None}
        mean_s = sum(f[1] for f in cur) / replies
        mean_e = sum(f[2] for f in cur) / replies
        mean_v = sum(f[3] for f in cur) / replies
        trend = None
        if span is not None:
            prev = [self._mark_fields(m)[1] for m in marks
                    if prev_lo <= self._mark_fields(m)[0] < lo]
            # A trend compares two windows that both hold replies; against an
            # empty one there is nothing to compare with.
            if prev:
                trend = round(mean_s - sum(prev) / len(prev), 4)
        return {
            "replies": replies,
            "sovereignty": round(mean_s, 4),
            "e": round(mean_e, 4),
            "v": round(mean_v, 4),
            "trend": trend,
        }


def _clamp01(x: float) -> float:
    try:
        x = float(x)
    except Exception:
        return 0.0
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def boot_seed_from_marks(
    meter: "SovereigntyRatioMeter",
    query_fn: Callable[[float, int], object],
    *,
    since_ts: float,
    cap: int = 50000,
    totals_fn: Optional[Callable[[], dict]] = None,
) -> dict:
    """Reseed `meter` from the durable `sovereignty_marks` store."""
    out = {
        "scanned": 0,
        "replies": 0,
        "capped": False,
        "window_since_ts": float(since_ts),
    }
    try:
        rows = list(query_fn(float(since_ts), int(cap) + 1))
    except Exception:
        return out
    if len(rows) > cap:
        out["capped"] = True
        rows = rows[:cap]
    for r in rows:
        try:
            ts = float(r[0])
            s = float(r[1])
            # Tolerate legacy (ts, s) rows (e/v absent → 0.0) so a pre-P3
            # marks table still replays cleanly.
            e = float(r[2]) if len(r) > 2 and r[2] is not None else 0.0
            v = float(r[3]) if len(r) > 3 and r[3] is not None else 0.0
        except Exception:
            continue
        out["scanned"] += 1
        try:
            meter.record_reply(s, ts, e=e, v=v, _persist=False)
            out["replies"] += 1
        except Exception:
            continue
    if totals_fn is not None:
        # The whole history, not the replayed window. A failed read leaves the
        # replay's own count in place and SAYS so — `all` is then only the
        # window, and the caller logs it.
        try:
            tot = totals_fn() or {}
            meter.set_all_time(
                int(tot["replies"]), float(tot["sum_s"]),
                float(tot.get("sum_e", 0.0)), float(tot.get("sum_v", 0.0)))
            out["all_time_replies"] = int(tot["replies"])
        except Exception as exc:
            out["all_time_error"] = str(exc)[:160]
    return out
