""""""
from __future__ import annotations

import logging
import threading

import pytest

from titan_hcl.modules import synthesis_worker as sw

# Persistence resolves through TITAN_DATA_DIR; without this the objects built here write the repo's
# data/ (the LIVE Titan's state in the shared checkout). Guarded by conftest's data/ write detector.
pytestmark = pytest.mark.usefixtures("titan_data_dir")


class _FakeWriter:
    """A writer whose labelled stats are unmistakable in a log line."""

    def __init__(self, top_total="spine_export(4x,57.3s)", top_max="fork_gc(1x,13.0s)"):
        self._top_total, self._top_max = top_total, top_max

    def stats(self) -> dict:
        return {"depth": 7, "depth_interactive": 2, "depth_bulk": 5, "peak_depth": 19,
                "submitted": 40, "completed": 33, "timeouts": 3, "abandoned_ran": 2,
                "abandoned_skipped": 0, "rejected": 0, "bulk_promoted": 0, "maxsize": 64,
                "utilisation": 0.61, "service_total_s": 91.4, "service_max_s": 13.0,
                "service_mean_ms": 1516.0,
                "top_by_total": self._top_total, "top_by_max": self._top_max}


class _FakeStore:
    def __init__(self, writer): self._writer = writer
    def export_snapshot(self, _path): return 0


class _FakeBundleStore:
    def export_snapshot(self, _path): return 0


def _run_one_pass(caplog, writer) -> str:
    """Drive the REAL `_export_loop` for a single pass and return what it logged."""
    stop = threading.Event()
    holders = {k: {"fn": (lambda: None)} for k in
               ("spine", "fork", "fork_activation", "oracle", "metrics", "kuzu", "wire")}

    calls = {"n": 0}

    def _wait(*_a, **_k):
        calls["n"] += 1
        if calls["n"] >= 2:                   # the bottom-of-pass wait: one full pass has run
            stop.set()
            return True
        return False

    ev = threading.Event()
    ev.wait = _wait                           # type: ignore[method-assign]
    ev.is_set = stop.is_set                   # type: ignore[method-assign]

    with caplog.at_level(logging.INFO, logger=sw.logger.name):
        sw._export_loop(
            _FakeStore(writer), _FakeBundleStore(), "/dev/null", "/dev/null",
            holders["spine"], holders["fork"], holders["fork_activation"],
            holders["oracle"], holders["metrics"], holders["kuzu"], holders["wire"],
            None, "synthesis", 0.01, ev, threading.Lock())
    return "\n".join(r.getMessage() for r in caplog.records)


def test_the_export_pass_NAMES_the_op_that_ate_the_writer_thread(caplog):
    """The whole claim in one assertion: the periodic line carries the LABELS, so the culprit can be named on a
    healthy box instead of only after a deadline miss.
    """
    out = _run_one_pass(caplog, _FakeWriter())
    assert "export pass" in out, "the export pass did not log at all — the fixture is wrong"
    assert "spine_export(4x,57.3s)" in out, (
        f"the export-pass line does not name the op consuming the writer thread by TOTAL time. That is the instrument "
        f"says is missing\n{out}")
    assert "fork_gc(1x,13.0s)" in out, (
        f"the line does not name the single WORST op (top_by_max):\n{out}")


def test_it_also_carries_the_numbers_those_labels_explain(caplog):
    """A label without its magnitude is not evidence. `mean_op`/`max_op`/depth are what made the 13 s figure legible
    in the first place; the label only says which op owns it.
    """
    out = _run_one_pass(caplog, _FakeWriter())
    for token in ("mean_op", "max_op", "depth"):
        assert token in out, f"the export-pass line is missing {token!r}:\n{out}"


def test_a_writer_that_CANNOT_report_never_breaks_the_export_pass(caplog):
    """The export pass is load-bearing and the diagnostic is not. A writer whose `stats()` raises must cost us the
    diagnostic, never the pass — an instrument that can take down the thing it measures is worse than no
    instrument.
    """
    class _Broken:
        def stats(self): raise RuntimeError("writer is wedged")

    out = _run_one_pass(caplog, _Broken())
    assert "export pass" in out, (
        f"a broken writer.stats() took the whole export pass down with it:\n{out}")
