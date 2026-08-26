"""`F4` — the Observatory's backend addresses must come from the ENVIRONMENT, never a literal.

🚨 **The defect this closes.** The Observatory was migrated from the dev box to the web box on
2026-08-25. Its `app.env` was correctly given `TITAN_T1_INTERNAL_URL=http://203.0.113.10:7777` (T1's
VPC address) and the API route handlers read it. But `next.config.mjs`'s `rewrites()` carried
**hardcoded literals**, and Next bakes `rewrites()` into the routes manifest at **BUILD** time —
where no runtime env can reach. `[V]` measured 2026-08-26: **15 607** `Failed to proxy
http://127.0.0.1:7777/health — ECONNREFUSED` in 17 h, on a unit reporting `NRestarts=0` and 74 MB.

⚠️ **Why no existing gate saw it.** The process was genuinely healthy — it was serving errors
reliably — and the site answered **200** on all four names. A gate that measures the process cannot
see a wrong destination compiled into that process.

**So this test drives the real config and asserts on the OUTCOME.** It evaluates `next.config.mjs`
with sentinel addresses and requires every destination to have followed them. A `grep` for
`127.0.0.1` would pass the moment someone wrote `'http://203.0.113.10:7777'` as a literal — which is
the same bug with a different number.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

CONFIG = Path(__file__).resolve().parents[1] / "titan-observatory" / "next.config.mjs"

#: 🚨 `titan-observatory/` is DELIBERATELY NOT PUBLISHED (the full Observatory stays in the private
#: repo), but `tests/` ships wholesale — so without this guard the public copy of this file does not
#: skip. It reaches `_load()`, node fails on a missing config, and `assert out.returncode == 0`
#: trips: four failures against a target that was never meant to be there. The existing node-missing
#: skip does not cover it, because the problem is the MISSING SUBJECT, not a missing tool.
#: (Mine, written earlier on 2026-08-26; found by auditing what `tests/` actually publishes.)
pytestmark = pytest.mark.skipif(
    not CONFIG.exists(),
    reason="titan-observatory is not shipped to the public repo — nothing to check there")

T1, T2, T3 = "http://sentinel-t1:9991", "http://sentinel-t2:9992", "http://sentinel-t3:9993"

_EVAL = """
import(process.argv[1]).then(async (m) => {
  const c = m.default;
  process.stdout.write(JSON.stringify({
    rewrites: await c.rewrites(),
    hosts: (c.images?.remotePatterns ?? []).map((p) => p.hostname),
  }));
}).catch((e) => { console.error(e.message); process.exit(1); });
"""


def _load() -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not available")
    env = {**os.environ, "TITAN_T1_INTERNAL_URL": T1,
           "TITAN_T2_INTERNAL_URL": T2, "TITAN_T3_INTERNAL_URL": T3}
    out = subprocess.run([node, "--input-type=module", "-e", _EVAL, str(CONFIG)],
                         capture_output=True, text=True, timeout=120, env=env,
                         cwd=CONFIG.parent)
    assert out.returncode == 0, f"next.config.mjs failed to evaluate: {out.stderr}"
    return json.loads(out.stdout)


def test_EVERY_rewrite_destination_follows_the_environment():
    """The whole finding in one assertion: not one destination may be pinned at build time."""
    data = _load()
    assert data["rewrites"], "no rewrites at all — fail closed rather than pass vacuously"

    stranded = [r for r in data["rewrites"]
                if not any(r["destination"].startswith(s) for s in (T1, T2, T3))]
    assert not stranded, (
        "these destinations ignored the environment and are frozen into the build — the exact shape "
        f"that cost 15 607 dead proxy calls in 17 h (F4): "
        f"{[(r['source'], r['destination']) for r in stranded]}")


def test_the_T1_paths_that_WENT_DARK_are_the_ones_covered():
    """Named explicitly, because these are the paths the Observatory's data panels live on. A future
    refactor that drops one would restore the outage for that path alone, silently."""
    by_source = {r["source"]: r["destination"] for r in _load()["rewrites"]}
    for src in ("/health", "/status", "/status/:path*", "/v6/:path*", "/v4/:path*",
                "/media/:path*", "/api/chat", "/api/chat/:path*"):
        assert src in by_source, f"{src} lost its rewrite — that path goes to next-server and 404s"
        assert by_source[src].startswith(T1), (
            f"{src} -> {by_source[src]} does not point at T1. Chat and the data panels are T1's "
            f"(Maker, 2026-08-26), and nginx on the web box does NOT intercept these paths: its "
            f"tier-3 vhost has one location, `/` -> 127.0.0.1:3000.")


def test_the_IMAGE_ALLOWLIST_moves_with_the_addresses():
    """The half that fails QUIETLY. `/media/...` is fetched SERVER-SIDE by the image optimizer, which
    refuses any origin not allowlisted — so a `remotePatterns` left behind turns the Autonomous Art
    tiles blank while every other path works, and nothing logs a proxy error."""
    data = _load()
    for origin in (T1, T2, T3):
        host = origin.split("//", 1)[1].split(":", 1)[0]
        assert host in data["hosts"], (
            f"{host} is routed to but not in remotePatterns, so the image optimizer will refuse it: "
            f"{data['hosts']}")


def test_a_developer_with_NO_environment_still_gets_a_working_local_default():
    """The other half: the defaults must keep `npm run dev` zero-config. A fix that forced every
    developer to set three variables would be abandoned, and abandoned safety is no safety."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not available")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TITAN_T")}
    out = subprocess.run([node, "--input-type=module", "-e", _EVAL, str(CONFIG)],
                         capture_output=True, text=True, timeout=120, env=env, cwd=CONFIG.parent)
    assert out.returncode == 0, out.stderr
    health = next(r for r in json.loads(out.stdout)["rewrites"] if r["source"] == "/health")
    assert health["destination"] == "http://127.0.0.1:7777/health", (
        f"the local-dev default changed: {health['destination']}")
