"""titan_hcl.probes._common — shared probe primitives (11H Chunk)."""
from __future__ import annotations

import time
from typing import Any, Optional

from ..core.module_state import ProbeResult


def shell_probe(module_name: str, bus_client: Optional[Any] = None) -> ProbeResult:
    """trivial-pass probe shell — returns ok_()."""
    t0 = time.perf_counter()
    # Light no-op so the probe takes a measurable (non-zero) latency even
    # on the shell path. This makes the orchestrator's probe-budget
    # histograms meaningful before per-worker migration lands.
    _ = module_name
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ProbeResult.ok_(latency_ms=elapsed_ms)
