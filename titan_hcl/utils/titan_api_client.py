"""The one way an internal component talks to Titan's own HTTP API.

🚨 **Why this exists.** `httpx` does not follow redirects by default, and every internal `/v4/` route
now 301/308-redirects to a `/v6/` home. On 2026-08-29 that meant eight call sites across four files
had been receiving redirect envelopes and treating them as data:

    GET  /v4/neuromodulators        301 -> /v6/nervous-system/neuromodulators
    GET  /v4/inner-trinity          301 -> /v6/trinity/inner
    GET  /v4/metabolic-state        301 -> /v6/metabolism/metabolic-state
    POST /v4/social-perception      308 -> /v6/social/perception          (body never delivered)
    POST /v4/meta-reasoning/...     308 -> /v6/cognition/meta-reasoning/...

Exactly one of the eight logged anything (`Expecting value: line 1 column 1` — the JSON parser
meeting an empty redirect body). The rest degraded silently: a `status_code == 200` check simply went
false and the caller took its fallback path, or skipped recording entirely.

**Rewriting the paths to `/v6/` would fix today and rebuild the trap for the next route move.** A
redirect nobody follows is indistinguishable from a service returning nothing, so the failure is
invisible by construction. This seam follows redirects *and* says so at WARNING — path drift stays
observable instead of quietly absorbed, which is the actual property we lost.

**It returns `None` on failure and never raises.** Callers are worker loops and teaching windows; an
exception escaping here kills the window. But `None` is deliberately NOT `{}`: a helper that returned
an empty dict for a dead route would be the same invisible degradation with better manners, and the
caller could not tell "the service said nothing" from "the service is gone".
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

#: Warn once per redirected path, not once per call. A teaching window that polls four endpoints
#: every minute would otherwise bury its own journal — and a log nobody can read is a log nobody
#: reads.
_WARNED: set[str] = set()

_REDIRECTS = (301, 302, 303, 307, 308)


def _note_redirect(url: str, resp) -> None:
    try:
        if not resp.history:
            return
    except Exception:
        return
    if url in _WARNED:
        return
    _WARNED.add(url)
    logger.warning(
        "[titan_api] %s redirected to %s — the call site still names a legacy path. It WORKS "
        "(the redirect was followed) but the path should be updated; a caller that does not "
        "follow redirects would silently receive nothing here.",
        url, str(resp.url))


def get_json(url: str, *, headers: dict | None = None, params: dict | None = None,
             timeout: float = 10.0) -> dict | None:
    """GET and parse JSON, following redirects. `None` on any failure."""
    try:
        import httpx
        resp = httpx.get(url, headers=headers, params=params, timeout=timeout,
                         follow_redirects=True)
        _note_redirect(url, resp)
        if resp.status_code != 200:
            logger.debug("[titan_api] GET %s -> HTTP %s", url, resp.status_code)
            return None
        return resp.json()
    except Exception as e:
        logger.debug("[titan_api] GET %s failed: %s: %s", url, type(e).__name__, e)
        return None


def post_json(url: str, payload: Any, *, headers: dict | None = None,
              timeout: float = 10.0) -> dict | None:
    """POST JSON and parse the reply, following redirects. `None` on any failure.

    308 (and 307) preserve method and body across the redirect, which is precisely why the POST
    cases were silent: the caller got an ordinary response object back and the body had gone nowhere.
    """
    try:
        import httpx
        resp = httpx.post(url, json=payload, headers=headers, timeout=timeout,
                          follow_redirects=True)
        _note_redirect(url, resp)
        if resp.status_code >= 400:
            logger.debug("[titan_api] POST %s -> HTTP %s", url, resp.status_code)
            return None
        try:
            return resp.json()
        except Exception:
            return {}          # a 2xx with an empty body is success, not failure
    except Exception as e:
        logger.debug("[titan_api] POST %s failed: %s: %s", url, type(e).__name__, e)
        return None
