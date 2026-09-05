"""`_writer_diag` must print the numbers that answer "is the bound biting?".

`SynthesisWriter.stats()` has computed `rejected`, `abandoned_ran`, `abandoned_skipped` and
`timeouts` since the bounded queue shipped — and `_writer_diag` rendered **none of them**. So the
closing conditions of `BUG-SYNTHESIS-WRITER-QUEUE-STARVATION-20260822` and
`BUG-SPINE-EXPORT-IS-A-90S-OP-ON-THE-WRITER-THREAD-20260822`, both of which are live-only reads of
this exact log line, could not be evaluated: the numbers existed and were thrown away one function
before the log. *An instrument that computes a value and does not surface it is not an instrument.*
"""
from titan_hcl.modules.synthesis_worker import _writer_diag


class _Writer:
    def __init__(self, **st):
        base = {"depth": 3, "peak_depth": 19, "service_mean_ms": 42.0,
                "service_max_s": 1.5, "top_by_total": "a:1", "top_by_max": "b:2",
                "rejected": 0, "abandoned_ran": 0, "abandoned_skipped": 0,
                "timeouts": 0, "depth_interactive": 0, "depth_bulk": 0}
        base.update(st)
        self._st = base

    def stats(self):
        return self._st


class _Store:
    def __init__(self, writer):
        self._writer = writer


def test_pressure_counters_are_reported_when_non_zero():
    """THE CLAIM: the three numbers that decide two open bugs reach the log."""
    out = _writer_diag(_Store(_Writer(rejected=7, abandoned_ran=2, timeouts=5)))
    assert "rej=7" in out, f"rejected never reached the log line: {out}"
    assert "ab_ran=2" in out, f"abandoned_ran never reached the log line: {out}"
    assert "to=5" in out, f"timeouts never reached the log line: {out}"


def test_a_healthy_writer_stays_terse():
    """The other direction: permanent `rej0 ab0 to0` trains the reader to skip the line."""
    out = _writer_diag(_Store(_Writer()))
    for tag in ("rej=", "ab_ran=", "ab_skip=", "to="):
        assert tag not in out, f"zero-valued {tag} rendered — that is decoration, not signal"
    assert "writer=depth3" in out, "the base diagnostic was lost"


def test_lane_depths_are_reported_when_present():
    """The dream sequence does not use the BULK lane; this is how that becomes visible."""
    out = _writer_diag(_Store(_Writer(depth_interactive=11, depth_bulk=0)))
    assert "lanes=i11/b0" in out, f"lane split not surfaced: {out}"


def test_the_diagnostic_never_breaks_the_export_pass():
    """It is a diagnostic. It may never take down the thing it measures."""
    class _Exploding:
        def stats(self):
            raise RuntimeError("boom")
    assert _writer_diag(_Store(_Exploding())) == ""
