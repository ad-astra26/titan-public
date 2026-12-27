"""Concurrency smoke test for dashboard endpoints — item 6."""
import asyncio
import os
import time

import pytest

pytest_plugins = ["pytest_asyncio"]
pytestmark = [pytest.mark.asyncio, pytest.mark.live_titan]

T1_BASE = os.environ.get("TITAN_T1_URL", "http://localhost:7777")
CONCURRENT = 20
LATENCY_THRESHOLD_S = 2.0

ENDPOINTS = [
    "/health",
    "/status",
    "/status/mood",
    "/v3/trinity",
    "/v4/inner-trinity",
    "/v4/reasoning",
    "/v4/meta-reasoning",
    "/v4/bus-health",
]

# Endpoints with inherent external latency; tested with a looser budget so
# they still catch event-loop regressions without false-failing on LLM time.
SLOW_ENDPOINTS = ["/v4/mood-narrative"]
SLOW_ENDPOINT_THRESHOLD_S = 8.0  # LLM call + event-loop overhead budget


async def _titan_reachable() -> bool:
    """"""
    try:
        import httpx  # noqa: WPS433 — deferred import so missing httpx doesn't crash collection
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(T1_BASE + "/health")
            return r.status_code == 200
    except Exception:
        return False


def _system_quiet_enough() -> bool:
    """Return True if 1-minute load average < 2× CPU count."""
    try:
        load1, _, _ = os.getloadavg()
        cpu_count = os.cpu_count() or 1
        return load1 < (cpu_count * 2.0)
    except Exception:
        return True  # assume OK if we can't read load (e.g. non-Unix)


async def _timed_get(client, path):
    t0 = time.time()
    try:
        r = await client.get(T1_BASE + path)
        return (path, time.time() - t0, r.status_code)
    except Exception as e:
        return (path, time.time() - t0, f"error: {e}")


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_endpoint_concurrent_latency(endpoint: str):
    """Endpoint must respond <2s under 20 concurrent requests."""
    if not await _titan_reachable():
        pytest.skip(f"no living Titan at {T1_BASE} unreachable — skipping live integration test")
    if not _system_quiet_enough():
        load1, _, _ = os.getloadavg()
        pytest.skip(f"System load too high (load1={load1:.1f}) — concurrent latency thresholds assume a quiet system; skipping to avoid false-fail")

    import httpx
    # Reasonable per-request timeout; test fails fast if a request hangs
    async with httpx.AsyncClient(timeout=LATENCY_THRESHOLD_S + 3.0) as client:
        tasks = [_timed_get(client, endpoint) for _ in range(CONCURRENT)]
        results = await asyncio.gather(*tasks, return_exceptions=False)

    max_latency = max(r[1] for r in results)
    failures = [r for r in results if not isinstance(r[2], int) or r[2] >= 500]

    # Per-endpoint assertions with context for debugging
    assert max_latency < LATENCY_THRESHOLD_S, (
        f"{endpoint}: max latency {max_latency:.2f}s exceeds {LATENCY_THRESHOLD_S}s "
        f"under {CONCURRENT}-concurrent load. Indicates async-block regression — "
        f"check that the route wraps proxy/sync calls in asyncio.to_thread. "
        f"Full latencies (sorted): {sorted(r[1] for r in results)}"
    )
    assert not failures, (
        f"{endpoint}: {len(failures)}/{CONCURRENT} requests returned 5xx or error: "
        f"{failures[:3]}"
    )


@pytest.mark.parametrize("endpoint", SLOW_ENDPOINTS)
async def test_slow_endpoint_concurrent_latency(endpoint: str):
    """Endpoints with inherent external latency (LLM calls): tolerate higher threshold but still verify event-loop
    doesn't serialize further.
    """
    if not await _titan_reachable():
        pytest.skip(f"no living Titan at {T1_BASE} unreachable — skipping live integration test")
    if not _system_quiet_enough():
        load1, _, _ = os.getloadavg()
        pytest.skip(f"System load too high (load1={load1:.1f}) — concurrent latency thresholds assume a quiet system; skipping to avoid false-fail")

    import httpx
    async with httpx.AsyncClient(timeout=SLOW_ENDPOINT_THRESHOLD_S + 2.0) as client:
        tasks = [_timed_get(client, endpoint) for _ in range(CONCURRENT)]
        results = await asyncio.gather(*tasks, return_exceptions=False)

    max_latency = max(r[1] for r in results)
    assert max_latency < SLOW_ENDPOINT_THRESHOLD_S, (
        f"{endpoint}: max latency {max_latency:.2f}s exceeds slow-endpoint "
        f"threshold {SLOW_ENDPOINT_THRESHOLD_S}s. LLM call is expected to "
        f"be slow, but not THIS slow — indicates event-loop serialization "
        f"of the outbound HTTP call (should be non-blocking via httpx). "
        f"Full latencies: {sorted(r[1] for r in results)}"
    )


async def test_all_endpoints_parallel_no_stall():
    """All fast endpoints hit 20× concurrently at the SAME TIME — simulates frontend opening all observatory tabs at
    once. Tests the event loop doesn't serialize across endpoints.
    """
    if not await _titan_reachable():
        pytest.skip(f"no living Titan at {T1_BASE} unreachable — skipping live integration test")
    if not _system_quiet_enough():
        load1, _, _ = os.getloadavg()
        pytest.skip(f"System load too high (load1={load1:.1f}) — concurrent latency thresholds assume a quiet system; skipping to avoid false-fail")

    import httpx
    async with httpx.AsyncClient(timeout=LATENCY_THRESHOLD_S + 3.0) as client:
        # Interleave requests across all fast endpoints: [e1 e2 e3 e1 e2 e3 ...]
        tasks = []
        for _ in range(CONCURRENT):
            for ep in ENDPOINTS:
                tasks.append(_timed_get(client, ep))
        t0 = time.time()
        results = await asyncio.gather(*tasks, return_exceptions=False)
        total_wall = time.time() - t0

    # With 8 endpoints × 20 concurrent = 160 requests, if event loop is
    # non-blocking the total should finish in ~max_latency seconds (not
    # 160×latency). Budget: 10s total wall-clock.
    assert total_wall < 10.0, (
        f"All-endpoints parallel test took {total_wall:.1f}s total — "
        f"event loop appears to be serializing requests. "
        f"Expected ~2-4s max if async routes are properly non-blocking."
    )

    # No individual request should exceed threshold
    slowest = sorted(results, key=lambda r: -r[1])[:5]
    worst_latency = slowest[0][1]
    assert worst_latency < LATENCY_THRESHOLD_S, (
        f"Slowest request {slowest[0][0]} took {worst_latency:.2f}s. "
        f"Top 5 slowest: {[(r[0], round(r[1], 2)) for r in slowest]}"
    )
