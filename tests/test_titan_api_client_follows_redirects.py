"""Internal API calls must follow the /v4 -> /v6 redirects, or they deliver nothing.

🚨 **Measured live on T1, 2026-08-29.** Every internal `/v4/` route now 301/308-redirects to its
`/v6/` home, and `httpx` does NOT follow redirects by default. Every caller written as a bare
`httpx.get(f"{api_base}/v4/...")` has therefore been receiving a redirect envelope and calling
`.json()` on an empty body:

    GET  /v4/metabolic-state              301 -> /v6/metabolism/metabolic-state
    GET  /v4/metabolism/evaluate-gate     301 -> /v6/...
    GET  /v4/neuromodulators              301 -> /v6/nervous-system/neuromodulators
    GET  /v4/inner-trinity                301 -> /v6/trinity/inner
    GET  /v4/vocabulary, /v4/state        301
    POST /v4/social-perception            308 -> /v6/social/perception
    POST /v4/meta-reasoning/event-reward  308 -> /v6/cognition/meta-reasoning/event-reward

**Only ONE of the eight logged anything.** `EventsTeacher` warned `Neuromod fetch failed: Expecting
value: line 1 column 1 (char 0)` — the JSON parser meeting an empty redirect body. The rest degraded
in silence: `metabolic-state` fell through a `status_code == 200` check into its raw-SOL fallback, so
the metabolic TIER system had simply stopped being consulted; `evaluate-gate` never recorded its
decision in the ring buffer at all, though its comment says it records "regardless of gates_enforced".

The POSTs are the worse half: a 308 that is not followed means the BODY was never delivered, and the
caller sees a perfectly ordinary response object.

**Why a client seam rather than eight edits.** Rewriting the paths to `/v6/` fixes today's redirect
and rebuilds the same trap for the next route move — and the next move will again be invisible,
because a redirect that nobody follows looks exactly like a service returning nothing. One helper
that follows redirects AND says so keeps path drift observable instead of silent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from titan_hcl.utils.titan_api_client import get_json, post_json  # noqa: E402

TEACHER = ROOT / "titan_hcl" / "logic" / "events_teacher.py"

_API = "http://localhost:7777"


def _key() -> str | None:
    p = Path.home() / ".titan" / "secrets.toml"
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        if line.strip().startswith("internal_key"):
            return line.split('"')[1]
    return None


def _t1_up() -> bool:
    try:
        import httpx
        return httpx.get(f"{_API}/health", timeout=3).status_code == 200
    except Exception:
        return False


live = pytest.mark.skipif(not _t1_up(), reason="T1 not reachable on :7777")


# ─────────────────────────────────────────────────────────────────────────────
# Live — against the running product, because this defect only exists in the wiring
# ─────────────────────────────────────────────────────────────────────────────

@live
@pytest.mark.parametrize("path", ["/v4/neuromodulators", "/v4/inner-trinity", "/v4/metabolic-state"])
def test_the_helper_returns_real_json_through_a_redirect(path):
    got = get_json(_API + path, headers={"X-Titan-Internal-Key": _key() or ""}, timeout=15)
    assert isinstance(got, dict) and got, (
        f"{path} came back empty through the helper. This is the state EventsTeacher has been "
        f"running in: an affective input that silently yields nothing.")


@live
def test_a_BARE_httpx_call_still_fails_the_same_way_it_did_in_production():
    """The control. Without this, a green suite proves only that the helper works — not that the
    original pattern was ever broken, which is the claim the whole fix rests on."""
    import httpx
    r = httpx.get(f"{_API}/v4/neuromodulators",
                  headers={"X-Titan-Internal-Key": _key() or ""}, timeout=15)
    assert r.status_code in (301, 302, 307, 308), (
        f"expected a redirect from /v4/, got {r.status_code}. If the routes stopped redirecting, "
        f"this whole fix needs re-deriving rather than trusting.")
    with pytest.raises(json.JSONDecodeError):
        r.json()   # exactly the "Expecting value: line 1 column 1" seen in the live logs


# ─────────────────────────────────────────────────────────────────────────────
# Failure handling — a helper that hides errors is worse than the bare call
# ─────────────────────────────────────────────────────────────────────────────

@live
def test_a_404_returns_None_rather_than_a_half_truth():
    """🚨 It must not paper over a genuine failure. The original bug was invisible degradation;
    a helper that returns `{}` for a dead route would be the same disease with better manners."""
    assert get_json(_API + "/v4/definitely-not-a-route", timeout=10) is None


def test_an_unreachable_host_returns_None_and_does_not_raise():
    """Callers sit inside worker loops. An exception escaping here kills a teaching window."""
    assert get_json("http://127.0.0.1:9/nope", timeout=2) is None
    assert post_json("http://127.0.0.1:9/nope", {"a": 1}, timeout=2) is None


# ─────────────────────────────────────────────────────────────────────────────
# RULE 2 — does the product actually run this?
# ─────────────────────────────────────────────────────────────────────────────

def test_events_teacher_has_no_bare_v4_httpx_calls_left():
    body = TEACHER.read_text(encoding="utf-8")
    offenders = [
        ln.strip() for ln in body.splitlines()
        if "httpx.get(" in ln and "/v4/" in ln
    ]
    assert not offenders, (
        f"bare httpx /v4/ calls remain in events_teacher.py: {offenders}. Each one silently "
        f"receives a redirect envelope and parses it as data.")
    assert "titan_api_client" in body, "events_teacher.py does not import the client seam."
