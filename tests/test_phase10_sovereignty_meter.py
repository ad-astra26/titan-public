"""P3 — SovereigntyRatioMeter as the rolling-mean of per-reply S."""

from titan_hcl.synthesis.sovereignty_meter import SovereigntyRatioMeter


def _meter(now=10_000.0):
    clk = {"t": now}
    m = SovereigntyRatioMeter(windows=["24h", "7d", "all"], clock=lambda: clk["t"])
    return m, clk


def test_mean_basic():
    m, _ = _meter()
    for s in (0.2, 0.4, 0.6, 0.8):
        m.record_reply(s, ts=10_000.0)
    out = m.compute(now_ts=10_000.0)["all"]
    assert out["replies"] == 4
    assert out["sovereignty"] == 0.5  # mean of 0.2,0.4,0.6,0.8


def test_zero_replies_report_no_value():
    """a window with no reply reports NO value — never a score of 0.0, which every reader took for "Titan has no
    sovereignty".
    """
    m, _ = _meter()
    out = m.compute(now_ts=10_000.0)
    assert out["all"]["sovereignty"] is None
    assert out["all"]["replies"] == 0
    assert out["24h"]["sovereignty"] is None
    assert out["24h"]["trend"] is None
    assert m.last_known() is None


def test_record_clamps_out_of_range():
    m, _ = _meter()
    m.record_reply(1.5, ts=10_000.0)   # clamps to 1.0
    m.record_reply(-0.3, ts=10_000.0)  # clamps to 0.0
    out = m.compute(now_ts=10_000.0)["all"]
    assert out["replies"] == 2
    assert out["sovereignty"] == 0.5


def test_window_bucketing():
    m, _ = _meter()
    now = 1_000_000.0
    m.record_reply(0.8, ts=now)
    m.record_reply(0.2, ts=now - 2 * 24 * 3600)  # 2 days ago
    out = m.compute(now_ts=now)
    assert out["24h"]["replies"] == 1
    assert out["24h"]["sovereignty"] == 0.8       # only the recent reply
    assert out["7d"]["replies"] == 2
    assert out["7d"]["sovereignty"] == 0.5        # mean of both
    assert out["all"]["replies"] == 2


def test_trend_sign():
    m, _ = _meter()
    now = 1_000_000.0
    span = 24 * 3600
    # prior window mean 0.2; current window mean 0.8 → trend +0.6
    m.record_reply(0.2, ts=now - span - 10)
    m.record_reply(0.2, ts=now - span - 20)
    m.record_reply(0.8, ts=now - 10)
    m.record_reply(0.8, ts=now - 20)
    out = m.compute(now_ts=now)["24h"]
    assert out["sovereignty"] == 0.8
    assert out["trend"] == 0.6  # 0.8 - 0.2


def test_all_window_has_no_trend():
    m, _ = _meter()
    m.record_reply(0.5, ts=10_000.0)
    assert m.compute(now_ts=10_000.0)["all"]["trend"] is None


# ── E/V components roll alongside S (chronicle re-source 3-axis) ──────

def test_ev_components_rolled():
    """The meter rolls mean E + mean V alongside S so the chronicle re-source can render the faithful S/E/V narrative
    without recomputing.
    """
    m, _ = _meter()
    m.record_reply(0.62, ts=10_000.0, e=0.7, v=0.2)
    m.record_reply(0.50, ts=10_000.0, e=0.5, v=0.3)
    out = m.compute(now_ts=10_000.0)["all"]
    assert out["replies"] == 2
    assert out["sovereignty"] == 0.56   # mean(0.62, 0.50)
    assert out["e"] == 0.6              # mean(0.7, 0.5)
    assert out["v"] == 0.25            # mean(0.2, 0.3)


def test_ev_default_zero_for_legacy_callers():
    """A caller that passes only s (no e/v) yields zeroed components — never NaN, never affects the headline S."""
    m, _ = _meter()
    m.record_reply(0.8, ts=10_000.0)
    out = m.compute(now_ts=10_000.0)["all"]
    assert out["sovereignty"] == 0.8
    assert out["e"] == 0.0
    assert out["v"] == 0.0


def test_ev_clamped():
    m, _ = _meter()
    m.record_reply(0.5, ts=10_000.0, e=1.7, v=-0.4)
    out = m.compute(now_ts=10_000.0)["all"]
    assert out["e"] == 1.0
    assert out["v"] == 0.0
