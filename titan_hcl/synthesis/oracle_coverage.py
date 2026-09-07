"""`scored_by` coverage analyzer."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Optional

logger = logging.getLogger(__name__)


ToolCallReader = Callable[[float, int], list[dict]]

# ``batch_reader(since_ts: float, limit: int) -> list[dict]``
# Returns OracleVerdictBatch TXs in window. Dict shape:
#   {"tx_hash": str, "ts": float, "entries": [{"parent_tool_call_tx": ..., ...}]}
BatchReader = Callable[[float, int], list[dict]]


def _default_tool_call_reader(since_ts: float, limit: int) -> list[dict]:
    return []


def _default_batch_reader(since_ts: float, limit: int) -> list[dict]:
    return []


@dataclass
class CoverageReport:
    """The measurable surface — returned by analyze() and exposed via Observatory /v6/synthesis/oracles/coverage."""

    window_seconds: float
    as_of: float
    total_tool_call_txs: int
    scored_by_oracle: int          # write-time "oracle" + retrospective oracle-batch joins
    scored_by_llm: int             # will populate this
    unscored: int
    coverage_ratio: float          # (oracle + llm) / total; 0.0 if total==0


class CoverageAnalyzer:
    """Computes the coverage ratio over a sliding window."""

    def __init__(
        self,
        *,
        tool_call_reader: ToolCallReader = _default_tool_call_reader,
        batch_reader: BatchReader = _default_batch_reader,
        now_fn: Callable[[], float] = time.time,
        default_window_seconds: float = 30 * 24 * 3600.0,
        default_limit: int = 10_000,
    ):
        self._tool_call_reader = tool_call_reader
        self._batch_reader = batch_reader
        self._now_fn = now_fn
        self._default_window_seconds = float(default_window_seconds)
        self._default_limit = int(default_limit)

    def analyze(
        self,
        *,
        window_seconds: Optional[float] = None,
        limit: Optional[int] = None,
    ) -> CoverageReport:
        """Compute the coverage report over the window."""
        now = self._now_fn()
        window = float(window_seconds if window_seconds is not None else self._default_window_seconds)
        cap = int(limit if limit is not None else self._default_limit)
        since_ts = now - window

        # 1. Tool-call TXs in window
        try:
            tool_calls = list(self._tool_call_reader(since_ts, cap) or [])
        except Exception:
            logger.exception("[coverage] tool_call_reader raised")
            tool_calls = []

        # 2. Oracle-batch TXs in window → set of parent_tool_call_tx hashes
        try:
            batches = list(self._batch_reader(since_ts, cap) or [])
        except Exception:
            logger.exception("[coverage] batch_reader raised")
            batches = []

        oracle_scored_via_batch: set[str] = set()
        for batch in batches:
            entries = batch.get("entries") if isinstance(batch, dict) else None
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                verdict = str(entry.get("verdict", "unknown")).lower()
                if verdict not in ("true", "false"):
                    continue
                ref = entry.get("parent_tool_call_tx")
                if isinstance(ref, str) and ref:
                    oracle_scored_via_batch.add(ref)

        # 3. Classify each tool_call
        total = len(tool_calls)
        oracle_n = 0
        llm_n = 0
        unscored_n = 0
        for tc in tool_calls:
            tx_hash = tc.get("tx_hash") if isinstance(tc, dict) else None
            write_time_scored = tc.get("scored_by") if isinstance(tc, dict) else None
            # Retrospective oracle path joins first
            if tx_hash in oracle_scored_via_batch:
                oracle_n += 1
                continue
            if write_time_scored == "oracle":
                oracle_n += 1
            elif write_time_scored == "llm":
                llm_n += 1
            else:
                unscored_n += 1

        scored_total = oracle_n + llm_n
        ratio = (scored_total / total) if total > 0 else 0.0

        return CoverageReport(
            window_seconds=window,
            as_of=now,
            total_tool_call_txs=total,
            scored_by_oracle=oracle_n,
            scored_by_llm=llm_n,
            unscored=unscored_n,
            coverage_ratio=ratio,
        )

    def report_dict(
        self,
        *,
        window_seconds: Optional[float] = None,
        limit: Optional[int] = None,
    ) -> dict:
        """Convenience for the Observatory route — returns a plain dict ready to serialize as JSON."""
        r = self.analyze(window_seconds=window_seconds, limit=limit)
        return {
            "window_seconds": r.window_seconds,
            "as_of": r.as_of,
            "total_tool_call_txs": r.total_tool_call_txs,
            "scored_by_oracle": r.scored_by_oracle,
            "scored_by_llm": r.scored_by_llm,
            "unscored": r.unscored,
            "coverage_ratio": r.coverage_ratio,
            "a6_gate_passes": r.coverage_ratio >= 0.95,
        }


__all__ = (
    "CoverageAnalyzer",
    "CoverageReport",
    "ToolCallReader",
    "BatchReader",
)
