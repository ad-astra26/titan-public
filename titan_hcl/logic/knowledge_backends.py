"""knowledge_backends — direct-REST backend adapters called by knowledge_router."""

from __future__ import annotations

import logging
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


# ── Result shape ─────────────────────────────────────────────────────

@dataclass
class BackendResult:
    """Outcome of a single backend fetch attempt."""
    backend: str
    query: str
    success: bool = False
    raw_text: str = ""
    structured: Optional[dict] = None
    error_type: str = ""
    error_msg: str = ""
    bytes_consumed: int = 0
    latency_ms: float = 0.0
    status_code: int = 0


# ── Shared constants ─────────────────────────────────────────────────

_UA = ("Mozilla/5.0 (compatible; TitanKnowledgeBot/1.0; "
       "+https://example.com)")

# Cap raw_text stored per result so cache entries don't balloon on verbose
# Wiktionary responses (common words have 50+ definitions → 100KB+ JSON).
_RAW_TEXT_CAP = 5000


def _truncate(text: str) -> str:
    if len(text) > _RAW_TEXT_CAP:
        return text[:_RAW_TEXT_CAP] + f"… [truncated at {_RAW_TEXT_CAP} chars]"
    return text


def _encode_title(topic: str) -> str:
    """URL-encode a topic for REST API paths."""
    return urllib.parse.quote(topic.strip(), safe="")


# ── Wiktionary backend ───────────────────────────────────────────────

_WIKTIONARY_URL = "https://en.wiktionary.org/api/rest_v1/page/definition/{w}"


async def fetch_wiktionary(word: str, timeout: float = 10.0) -> BackendResult:
    """Fetch definitions from the Wiktionary REST API."""
    result = BackendResult(backend="wiktionary", query=word)
    url = _WIKTIONARY_URL.format(w=_encode_title(word))
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(
                timeout=timeout, headers={"User-Agent": _UA},
                follow_redirects=True) as client:
            resp = await client.get(url)
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.status_code = resp.status_code
        result.bytes_consumed = len(resp.content)

        if resp.status_code == 429:
            result.error_type = "rate_limit"
            return result
        if 500 <= resp.status_code < 600:
            result.error_type = "http_5xx"
            return result
        if resp.status_code == 404:
            result.error_type = "empty"  # word not in dictionary
            return result
        if resp.status_code >= 400:
            result.error_type = "http_4xx"
            result.error_msg = f"HTTP {resp.status_code}"
            return result

        try:
            payload = resp.json()
        except Exception as e:
            result.error_type = "parse_error"
            result.error_msg = str(e)[:200]
            return result

        en_entries = payload.get("en") or []
        if not en_entries:
            result.error_type = "empty"
            return result

        parts = []
        for entry in en_entries:
            pos = entry.get("partOfSpeech", "")
            for defn in entry.get("definitions", []):
                text = defn.get("definition", "").strip()
                if text:
                    parts.append(f"[{pos}] {text}" if pos else text)
        if not parts:
            result.error_type = "empty"
            return result

        result.structured = payload
        result.raw_text = _truncate("\n".join(parts))
        result.success = True
        return result

    except httpx.TimeoutException as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "timeout"
        result.error_msg = str(e)[:200]
        return result
    except (httpx.ConnectError, httpx.NetworkError) as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "network"
        result.error_msg = str(e)[:200]
        return result
    except Exception as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "parse_error"
        result.error_msg = str(e)[:200]
        return result


# ── Free Dictionary backend ──────────────────────────────────────────

_FREE_DICT_URL = "https://api.dictionaryapi.dev/api/v2/entries/en/{w}"


async def fetch_free_dictionary(word: str, timeout: float = 10.0) -> BackendResult:
    """Fetch definitions from the free dictionary API."""
    result = BackendResult(backend="free_dictionary", query=word)
    url = _FREE_DICT_URL.format(w=_encode_title(word))
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(
                timeout=timeout, headers={"User-Agent": _UA},
                follow_redirects=True) as client:
            resp = await client.get(url)
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.status_code = resp.status_code
        result.bytes_consumed = len(resp.content)

        if resp.status_code == 429:
            result.error_type = "rate_limit"
            return result
        if 500 <= resp.status_code < 600:
            result.error_type = "http_5xx"
            return result
        if resp.status_code == 404:
            result.error_type = "empty"
            return result
        if resp.status_code >= 400:
            result.error_type = "http_4xx"
            result.error_msg = f"HTTP {resp.status_code}"
            return result

        try:
            payload = resp.json()
        except Exception as e:
            result.error_type = "parse_error"
            result.error_msg = str(e)[:200]
            return result

        if not isinstance(payload, list) or not payload:
            result.error_type = "empty"
            return result

        parts = []
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            for meaning in entry.get("meanings", []) or []:
                pos = meaning.get("partOfSpeech", "")
                for defn in meaning.get("definitions", []) or []:
                    text = (defn.get("definition") or "").strip()
                    if text:
                        parts.append(f"[{pos}] {text}" if pos else text)
        if not parts:
            result.error_type = "empty"
            return result

        result.structured = {"entries": payload}
        result.raw_text = _truncate("\n".join(parts))
        result.success = True
        return result

    except httpx.TimeoutException as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "timeout"
        result.error_msg = str(e)[:200]
        return result
    except (httpx.ConnectError, httpx.NetworkError) as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "network"
        result.error_msg = str(e)[:200]
        return result
    except Exception as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "parse_error"
        result.error_msg = str(e)[:200]
        return result


# ── Wikipedia summary backend ────────────────────────────────────────

_WIKIPEDIA_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{t}"


async def fetch_wikipedia_summary(topic: str, timeout: float = 10.0) -> BackendResult:
    """Fetch an article summary from the Wikipedia REST API."""
    result = BackendResult(backend="wikipedia_direct", query=topic)
    url = _WIKIPEDIA_URL.format(t=_encode_title(topic))
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(
                timeout=timeout, headers={"User-Agent": _UA},
                follow_redirects=True) as client:
            resp = await client.get(url)
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.status_code = resp.status_code
        result.bytes_consumed = len(resp.content)

        if resp.status_code == 429:
            result.error_type = "rate_limit"
            return result
        if 500 <= resp.status_code < 600:
            result.error_type = "http_5xx"
            return result
        if resp.status_code == 404:
            result.error_type = "empty"
            return result
        if resp.status_code >= 400:
            result.error_type = "http_4xx"
            result.error_msg = f"HTTP {resp.status_code}"
            return result

        try:
            payload = resp.json()
        except Exception as e:
            result.error_type = "parse_error"
            result.error_msg = str(e)[:200]
            return result

        extract = (payload.get("extract") or "").strip()
        if not extract:
            result.error_type = "empty"
            return result

        result.structured = {
            "title": payload.get("title", ""),
            "description": payload.get("description", ""),
            "extract": extract,
            "content_urls": payload.get("content_urls", {}),
            "type": payload.get("type", ""),
        }
        result.raw_text = _truncate(extract)
        result.success = True
        return result

    except httpx.TimeoutException as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "timeout"
        result.error_msg = str(e)[:200]
        return result
    except (httpx.ConnectError, httpx.NetworkError) as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "network"
        result.error_msg = str(e)[:200]
        return result
    except Exception as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "parse_error"
        result.error_msg = str(e)[:200]
        return result


# ── SearXNG raw backend ──────────────────────────────────────────────



async def fetch_searxng_raw(topic: str,
                             searxng_url: str = "http://localhost:8080/search",
                             max_results: int = 5,
                             timeout: float = 10.0) -> BackendResult:
    """Fetch SearXNG results directly (no Sage, no distillation)."""
    result = BackendResult(backend="searxng_raw", query=topic)
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(
                timeout=timeout, headers={"User-Agent": _UA},
                follow_redirects=True) as client:
            resp = await client.get(
                searxng_url,
                params={"q": topic, "format": "json", "categories": "general"})
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.status_code = resp.status_code
        result.bytes_consumed = len(resp.content)

        if resp.status_code == 429:
            result.error_type = "rate_limit"
            return result
        if 500 <= resp.status_code < 600:
            result.error_type = "http_5xx"
            return result
        if resp.status_code >= 400:
            result.error_type = "http_4xx"
            result.error_msg = f"HTTP {resp.status_code}"
            return result

        try:
            payload = resp.json()
        except Exception as e:
            result.error_type = "parse_error"
            result.error_msg = str(e)[:200]
            return result

        items = (payload.get("results") or [])[:max_results]
        if not items:
            result.error_type = "empty"
            return result

        lines = []
        for it in items:
            title = (it.get("title") or "").strip()
            content = (it.get("content") or "").strip()[:200]
            url = (it.get("url") or "").strip()
            if title or content:
                lines.append(f"- {title}: {content} ({url})")
        if not lines:
            result.error_type = "empty"
            return result

        result.structured = {"results": items}
        result.raw_text = _truncate(
            f"Found {len(items)} results for '{topic}':\n"
            + "\n".join(lines))
        result.success = True
        return result

    except httpx.TimeoutException as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "timeout"
        result.error_msg = str(e)[:200]
        return result
    except (httpx.ConnectError, httpx.NetworkError) as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "network"
        result.error_msg = str(e)[:200]
        return result
    except Exception as e:
        result.latency_ms = round((time.monotonic() - t0) * 1000, 1)
        result.error_type = "parse_error"
        result.error_msg = str(e)[:200]
        return result


# ── Backend registry (name → callable) ───────────────────────────────


BACKEND_REGISTRY = {
    "wiktionary": fetch_wiktionary,
    "free_dictionary": fetch_free_dictionary,
    "wikipedia_direct": fetch_wikipedia_summary,
}


__all__ = [
    "BackendResult",
    "fetch_wiktionary",
    "fetch_free_dictionary",
    "fetch_wikipedia_summary",
    "fetch_searxng_raw",
    "BACKEND_REGISTRY",
]
