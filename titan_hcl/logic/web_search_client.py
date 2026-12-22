"""The one way Titan asks the web: every worker that searches calls `search()` here."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx

from titan_hcl.logic.knowledge_backends import fetch_wikipedia_summary
from titan_hcl.params import get_params

log = logging.getLogger(__name__)

SEARCH_TIMEOUT_S = 20.0   # the service itself waits for slow engines (~9-12 s seen)
SUBJECT_TIMEOUT_S = 8.0
PAGE_TIMEOUT_S = 5.0

_SUBJECT_INSTRUCTION = (
    "Name the ONE thing this text asks a factual question about, as the title of its encyclopedia article (a place, "
    "person, organisation, product, substance, work, event or established concept). Answer with the title only, no other "
    "word. If the text is conversation, a feeling, an opinion, or a question addressed to you about yourself, answer "
    "exactly: NONE")


class CouldNotLook(Exception):
    """Nobody could answer: the search service or every engine it asked refused, failed or was too slow."""

    KINDS = ("could_not_look", "timeout", "network")

    def __init__(self, message: str, kind: str = "could_not_look", status_code: int = 0):
        assert kind in self.KINDS, kind
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code


@dataclass(frozen=True)
class SearchAnswer:
    """`rows` are `{url, title, content, engine}`; empty means the engines answered and found nothing."""
    rows: list[dict]
    subject: str = ""
    engines_answered: list[str] = field(default_factory=list)
    engines_down: list[str] = field(default_factory=list)
    bytes_received: int = 0


def _api() -> tuple[str, str]:
    cfg = get_params("api") or {}
    return f"http://127.0.0.1:{int(cfg.get('port', 7777))}", cfg.get("internal_key", "") or ""


async def name_subject(question: str) -> str:
    """The one thing the question is about, or "" when there is none (or the model did not answer in time)."""
    from titan_hcl.inference import get_model_for_task
    from titan_hcl.logic.llm_distill_client import distill_via_http_async
    api_base, key = _api()
    said = await distill_via_http_async(
        text=question[:1500], instruction=_SUBJECT_INSTRUCTION, api_base=api_base, internal_key=key,
        model=get_model_for_task("research_distill"), max_tokens=400, temperature=0.0,
        consumer="web_search_subject", timeout_s=SUBJECT_TIMEOUT_S)
    name = (said or "").strip().strip("\"'`*.: ")
    if not name or name.upper() == "NONE" or "\n" in name or len(name) > 120:
        return ""
    return name


async def _subject_page(question: str) -> tuple[str, Optional[dict]]:
    """(subject, its page as a row). Any failure costs only this row — the search goes on without it."""
    try:
        subject = await name_subject(question)
        if not subject:
            return "", None
        page = await fetch_wikipedia_summary(subject, timeout=PAGE_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001 — logged; the ordinary search still answers
        log.warning("[WebSearch] naming the subject failed (%s: %s) — searching without it", type(e).__name__, e)
        return "", None
    if not page.success:
        log.info("[WebSearch] subject %r has no page (%s)", subject, page.error_type)
        return subject, None
    url = ((page.structured.get("content_urls") or {}).get("desktop") or {}).get("page", "")
    return subject, {"url": url, "title": page.structured["title"], "content": page.structured["extract"],
                     "engine": "wikipedia"}


async def _ask_service(question: str, searxng_url: str) -> tuple[list[dict], list[str], int]:
    """(rows, engines that did not answer, bytes) from the search service. Raises `CouldNotLook`."""
    base = searxng_url.rstrip("/").removesuffix("/search")
    try:
        # The service is on this machine: never through a proxy.
        async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT_S, trust_env=False) as client:
            resp = await client.get(f"{base}/search", params={"q": question, "format": "json", "language": "en"})
    except httpx.TimeoutException as e:
        raise CouldNotLook(f"the search service did not answer within {SEARCH_TIMEOUT_S:.0f} s", "timeout") from e
    except httpx.HTTPError as e:
        raise CouldNotLook(f"the search service is unreachable ({type(e).__name__})", "network") from e
    if resp.status_code != 200:
        raise CouldNotLook(f"the search service answered HTTP {resp.status_code}", status_code=resp.status_code)
    try:
        body = resp.json()
    except ValueError as e:
        raise CouldNotLook("the search service's answer was not JSON", status_code=200) from e
    # An infobox is the encyclopedia engine's answer; it never appears in `results`.
    rows = [{"url": str(b.get("id") or ""), "title": str(b.get("infobox") or ""), "content": str(b.get("content") or ""),
             "engine": str(b.get("engine") or "")} for b in body.get("infoboxes") or [] if b.get("id")]
    rows += [{"url": str(r["url"]), "title": str(r.get("title") or ""), "content": str(r.get("content") or ""),
              "engine": str(r.get("engine") or "")} for r in body.get("results") or [] if r.get("url")]
    down = sorted({str(e[0]) for e in body.get("unresponsive_engines") or [] if e})
    if not rows and down:
        raise CouldNotLook(f"every search engine refused or did not answer ({', '.join(down)})", status_code=200)
    return rows, down, len(resp.content)


async def search(question: str, *, searxng_url: str, limit: int = 5) -> SearchAnswer:
    """Search the web for `question`. The subject's own page, when there is one, is the first row."""
    t0 = time.monotonic()
    (subject, page), service = await asyncio.gather(
        _subject_page(question), _ask_service(question, searxng_url), return_exceptions=True)
    if isinstance(service, BaseException) and not isinstance(service, CouldNotLook):
        raise service
    failure = service if isinstance(service, CouldNotLook) else None
    if failure and page is None:
        log.warning("[WebSearch] could not look for %r: %s", question[:80], failure)
        raise CouldNotLook(f"I could not look: {failure}", failure.kind, failure.status_code) from failure
    rows, down, size = ([], ["search service"], 0) if failure else service
    seen: set[str] = set()
    merged = [r for r in ([page] if page else []) + rows if not (r["url"] in seen or seen.add(r["url"]))][:limit]
    answer = SearchAnswer(rows=merged, subject=subject, engines_answered=sorted({r["engine"] for r in merged if r["engine"]}),
                          engines_down=down, bytes_received=size)
    log.info("[WebSearch] %r subject=%r page=%s rows=%d answered=%s down=%s %d ms", question[:80], subject,
             bool(page), len(merged), answer.engines_answered, down, round((time.monotonic() - t0) * 1000))
    return answer
