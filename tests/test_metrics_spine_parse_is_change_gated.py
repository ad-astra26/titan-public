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


def test_a_changed_spine_IS_reparsed(agg, monkeypatch):
    """The cache must not go stale — a genuinely new snapshot must be read."""
    a, sp = agg
    calls = _count_parses(a, monkeypatch)
    first = a._groundedness()
    assert first["count"] == 5

    sp.write_text(json.dumps(_spine(9)))
    os.utime(sp, (12345, 12345))          # force a distinct mtime
    second = a._groundedness()

    assert calls["n"] == 2, "a CHANGED spine must be re-parsed"
    assert second["count"] == 9, (
        "the cache went stale — it served the old heatmap for a new snapshot")


def test_missing_spine_does_not_poison_the_cache(agg, monkeypatch):
    a, sp = agg
    a._groundedness()
    sp.unlink()
    out = a._groundedness()
    assert out["available"] is False
    sp.write_text(json.dumps(_spine(4)))
    os.utime(sp, (23456, 23456))
    assert a._groundedness()["count"] == 4


def test_the_big_parsed_structure_is_not_retained(agg):
    """Caching the PARSED spine would trade a CPU problem for a memory one —
    ~200 MB of Python objects on a box that has neither to spare. Only the
    small derived dict may be held."""
    a, _sp = agg
    a._groundedness()
    assert set(a._g_cache_val) <= {"available", "count", "heatmap"}
    assert len(a._g_cache_val.get("heatmap", [])) <= a._top_n
