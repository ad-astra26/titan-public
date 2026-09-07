"""the supervisor enforces rss_limit against RssAnon (real private memory), NOT VmRSS."""
import os

from titan_hcl.orchestrator.core import Orchestrator


def _read_status_mb(field: str) -> float:
    with open(f"/proc/{os.getpid()}/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024.0
    return -1.0


def test_get_rss_mb_returns_rss_anon_not_vmrss():
    # The enforced value must equal RssAnon, and RssAnon <= VmRSS (the mmap
    # delta is exactly what we must NOT count toward the limit).
    enforced = Orchestrator._get_rss_mb(os.getpid())
    rss_anon = _read_status_mb("RssAnon")
    vmrss = _read_status_mb("VmRSS")
    assert rss_anon > 0 and vmrss > 0
    # enforced tracks RssAnon (small drift if the process allocates between the
    # two reads; assert it's on the RssAnon side, well below VmRSS+slack).
    assert abs(enforced - rss_anon) < max(5.0, rss_anon * 0.1)
    assert enforced <= vmrss + 1.0          # never the inflated VmRSS
    assert rss_anon <= vmrss                 # RssAnon is the lower (real) figure


def test_get_rss_mb_dead_pid_is_zero():
    # A non-existent pid → 0.0 (no crash) — the running-only guard upstream
    # means this is belt-and-suspenders, but it must never raise.
    assert Orchestrator._get_rss_mb(2_147_483_000) == 0.0


def test_enforcement_uses_real_memory_not_mmap_inflation():
    enforced = Orchestrator._get_rss_mb(os.getpid())
    rss_anon = _read_status_mb("RssAnon")
    assert abs(enforced - rss_anon) < max(5.0, rss_anon * 0.1)
