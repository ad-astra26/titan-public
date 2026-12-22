"""The one way Titan asks the web: every worker that searches calls `search()` here."""
from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from typing import Optional

import httpx

from titan_hcl.core.shadow_data_dir import resolve_data_path
from titan_hcl.logic.knowledge_backends import fetch_wikipedia_summary
from titan_hcl.params import get_params

log = logging.getLogger(__name__)

SEARCH_TIMEOUT_S = 20.0   # the service itself waits for slow engines (~9-12 s seen)
SUBJECT_TIMEOUT_S = 8.0
PAGE_TIMEOUT_S = 5.0
# The general engines go out through a small shared proxy account. A constant, not a setting: a running kernel keeps the
# config schema it booted with, so a new key would make it refuse every configuration change until its next restart.
SEARCHES_PER_DAY = 40

_READING_INSTRUCTION = (
    "Decide what this text needs and answer with one line, no other word.\n"
    "If it asks a factual question about ONE thing (a place, person, organisation, product, substance, work, event or "
    "established concept): answer the title of that thing's encyclopedia article.\n"
    "If it asks for facts that a web search could find, but not about one such thing: answer exactly WEB\n"
    "If it is conversation, a feeling, a memory, an opinion, or a question addressed to you about yourself or about the "
    "two of you: answer exactly NONE")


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
    not_searched: str = ""    # why only the subject's page is here: the search service gave nothing
    bytes_received: int = 0


def _count_db() -> str:
    """The research cache's file — the one store every searching process already opens."""
    return str(resolve_data_path("data/search_cache.db"))


def _take_a_place() -> bool:
    """Take one of the `SEARCHES_PER_DAY` places of the last 24 hours; False when none is free."""
    now = time.time()
    with closing(sqlite3.connect(_count_db(), timeout=5.0, isolation_level=None)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE IF NOT EXISTS web_search_log (ts REAL NOT NULL)")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM web_search_log WHERE ts <= ?", (now - 7 * 86400,))
        used = conn.execute("SELECT COUNT(*) FROM web_search_log WHERE ts > ?", (now - 86400,)).fetchone()[0]
        if used < SEARCHES_PER_DAY:
            conn.execute("INSERT INTO web_search_log(ts) VALUES (?)", (now,))
        conn.execute("COMMIT")
    return used < SEARCHES_PER_DAY


def _api() -> tuple[str, str]:
    cfg = get_params("api") or {}
    return f"http://127.0.0.1:{int(cfg.get('port', 7777))}", cfg.get("internal_key", "") or ""


@dataclass(frozen=True)
class Reading:
    """What a text needs. `kind`: subject (about one thing, named) · web (a question for the web, no single subject)
    · conversation (nothing for the web) · unknown (the model did not answer).
    """
    kind: str
    subject: str = ""

    @property
    def is_for_the_web(self) -> bool:
        return self.kind in ("subject", "web")


async def read_question(text: str) -> Reading:
    """Read what `text` needs. Whoever passes on a PERSON's words asks this first and sends nothing unless
    `is_for_the_web`.
    """
    from titan_hcl.inference import get_model_for_task
    from titan_hcl.logic.llm_distill_client import distill_via_http_async
    api_base, key = _api()
    said = await distill_via_http_async(
        text=text[:1500], instruction=_READING_INSTRUCTION, api_base=api_base, internal_key=key,
        model=get_model_for_task("research_distill"), max_tokens=400, temperature=0.0,
        consumer="web_search_subject", timeout_s=SUBJECT_TIMEOUT_S)
    name = (said or "").strip().strip("\"'`*.: ")
    if name.upper() == "NONE":
        return Reading("conversation")
    if name.upper() == "WEB":
        return Reading("web")
    if not name or "\n" in name or len(name) > 120:
        return Reading("unknown")
    return Reading("subject", name)


async def _subject_page(question: str, reading: Optional[Reading]) -> tuple[str, Optional[dict]]:
    """(subject, its page as a row). Any failure costs only this row — the search goes on without it."""
    try:
        subject = (reading or await read_question(question)).subject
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
    try:
        free = await asyncio.to_thread(_take_a_place)
    except sqlite3.Error as e:
        log.error("[WebSearch] the search count cannot be kept (%s) — not searching", e)
        raise CouldNotLook("the count of today's searches cannot be read") from e
    if not free:
        raise CouldNotLook(f"all {SEARCHES_PER_DAY} web searches of the last 24 hours are used")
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


async def search(question: str, *, searxng_url: str, limit: int = 5, reading: Optional[Reading] = None) -> SearchAnswer:
    """Search the web for `question`. The subject's own page, when there is one, is the first row."""
    t0 = time.monotonic()
    (subject, page), service = await asyncio.gather(
        _subject_page(question, reading), _ask_service(question, searxng_url), return_exceptions=True)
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
                          engines_down=down, not_searched=str(failure or ""), bytes_received=size)
    log.info("[WebSearch] %r subject=%r page=%s rows=%d answered=%s down=%s%s %d ms", question[:80], subject,
             bool(page), len(merged), answer.engines_answered, down, f" NOT SEARCHED: {failure}" if failure else "", round((time.monotonic() - t0) * 1000))
    return answer
