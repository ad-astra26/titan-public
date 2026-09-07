"""The one way an internal component talks to Titan's own HTTP API."""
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
    """POST JSON and parse the reply, following redirects. `None` on any failure."""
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
