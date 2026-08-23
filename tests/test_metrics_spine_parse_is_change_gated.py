"""The 28.9 MB GIL freeze, every 60 seconds.

`MetricsAggregator._groundedness` parsed the WHOLE spine snapshot on every
export pass to produce a top-50 heatmap. Measured on T1 2026-08-23: 19,382
concepts + 182,654 composition edges = 28.9 MB, 2.14 s to parse on a quiet box
and 5.5-24.5 s under real load. `json.load` holds the GIL for the entire parse,
so every call froze every Python thread in the synthesis process — the single
writer thread and the heartbeat included.

The spine export is throttled to ~4 minutes while metrics runs every ~60 s, so
three of every four parses re-read a BYTE-IDENTICAL file.
"""
import json
import os
import time

import pytest

from titan_hcl.synthesis.metrics_aggregator import MetricsAggregator


class _Meter:
    def compute(self, now):
        return {}


def _spine(n=5):
    return {"concepts": [
        {"concept_id": f"c{i}", "name": f"n{i}", "groundedness": i / 10.0}
        for i in range(n)]}


@pytest.fixture
def agg(tmp_path):
    sp = tmp_path / "spine_snapshot.json"
    sp.write_text(json.dumps(_spine()))
    a = MetricsAggregator(
        sovereignty_meter=_Meter(),
        snapshot_path=str(tmp_path / "metrics.json"),
        data_dir=str(tmp_path),
        spine_snapshot_path=str(sp),
        groundedness_top_n=3,
    )
    return a, sp


def _count_parses(agg_obj, monkeypatch):
    calls = {"n": 0}
    real = agg_obj._read_json

    def counting(path):
        if path == agg_obj._spine_path:
            calls["n"] += 1
        return real(path)

    monkeypatch.setattr(agg_obj, "_read_json", counting)
    return calls


def test_unchanged_spine_is_parsed_once_not_every_call(agg, monkeypatch):
    a, _sp = agg
    calls = _count_parses(a, monkeypatch)
    for _ in range(5):
        out = a._groundedness()
    assert calls["n"] == 1, (
        f"the 28.9 MB spine was parsed {calls['n']}x for 5 identical calls — "
        f"each parse holds the GIL and freezes the writer AND the heartbeat")
    assert out["available"] is True
    assert out["count"] == 5
    assert len(out["heatmap"]) == 3


def test_a_changed_spine_serves_STALE_then_refreshes_behind(agg, monkeypatch):
    """The contract after the async refresh landed, pinned deterministically.

    A changed spine must NOT block the caller on a multi-second parse: the
    previous heatmap is served immediately and the re-parse happens on a
    background thread. An earlier version of this test asserted the new value
    came back synchronously; with the refresh in place that passed or failed
    by timing (2 of 5 runs red). A test that passes by race is worse than one
    that fails.
    """
    a, sp = agg
    calls = _count_parses(a, monkeypatch)
    first = a._groundedness()
    assert first["count"] == 5 and calls["n"] == 1   # inline on the first call

    sp.write_text(json.dumps(_spine(9)))
    os.utime(sp, (12345, 12345))                     # force a distinct mtime

    # 1. the caller is NOT blocked — it gets the previous heatmap right away
    immediate = a._groundedness()
    assert immediate["count"] == 5, (
        "the caller was blocked on a re-parse instead of being served the "
        "previous heatmap")

    # 2. the refresh lands behind it
    for _ in range(100):
        if a._g_cache_val.get("count") == 9:
            break
        time.sleep(0.05)
    assert a._g_cache_val["count"] == 9, (
        "the background refresh never landed — the cache would serve a stale "
        "heatmap forever")
    assert calls["n"] == 2, f"expected exactly one re-parse, got {calls['n']}"
    assert a._groundedness()["count"] == 9


def test_missing_spine_does_not_poison_the_cache(agg, monkeypatch):
    a, sp = agg
    a._groundedness()
    sp.unlink()
    out = a._groundedness()
    assert out["available"] is False
    sp.write_text(json.dumps(_spine(4)))
    os.utime(sp, (23456, 23456))
    # Same serve-stale contract as above: the first call after the file
    # reappears hands back what we had, and the refresh lands behind it.
    a._groundedness()
    for _ in range(100):
        if a._g_cache_val.get("count") == 4:
            break
        time.sleep(0.05)
    assert a._groundedness()["count"] == 4, (
        "the cache never recovered after the spine went missing and came back")


def test_the_big_parsed_structure_is_not_retained(agg):
    """Caching the PARSED spine would trade a CPU problem for a memory one —
    ~200 MB of Python objects on a box that has neither to spare. Only the
    small derived dict may be held."""
    a, _sp = agg
    a._groundedness()
    assert set(a._g_cache_val) <= {"available", "count", "heatmap"}
    assert len(a._g_cache_val.get("heatmap", [])) <= a._top_n
