"""Maker-fact extractor — the gated post-turn producer of Maker facts."""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

logger = logging.getLogger(__name__)

_SELF_DISCLOSURE = re.compile(
    r"\b(i'?m\b|i am\b|i was\b|i'?ve\b|i have\b|i had\b|i like\b|i love\b|i enjoy\b|"
    r"i hate\b|i prefer\b|i work\b|i worked\b|i live\b|i lived\b|i grew up\b|i study\b|"
    r"i studied\b|i learned\b|i can\b|i'?ll\b|i'?d\b|my name\b|my job\b|my work\b|"
    r"my favou?rite\b|my hometown\b|my partner\b|my wife\b|my husband\b|my kids?\b|"
    r"my family\b|i'?m from\b|i come from\b)",
    re.IGNORECASE)

_EXTRACT_SYSTEM = (
    "You extract durable personal facts a person states about THEMSELVES. "
    "Output ONLY a JSON array, nothing else.")


def looks_like_self_disclosure(text: str) -> bool:
    """Near-zero-cost gate: does this turn plausibly state a durable fact about the speaker? Skips the LLM on the
    overwhelming majority of turns that don't.
    """
    return bool(_SELF_DISCLOSURE.search(text or ""))


def build_extraction_prompt(text: str) -> str:
    return (
        "From the message below, extract durable facts the speaker states about "
        "THEMSELVES (occupation, location, hobby, preference, relationship, skill, "
        "background, etc.). IGNORE transient state, questions, requests, opinions "
        "about others, and anything not about the speaker. Use a short snake_case "
        "category. Output ONLY a JSON array of "
        '{"category": "...", "value": "...", "confidence": <0.0-1.0>} — '
        "an empty array [] if there are no durable self-facts.\n\nMessage:\n"
        + (text or "").strip())


def _parse_facts(raw: str) -> list[dict]:
    """Robustly pull the JSON array out of an LLM reply (tolerates code fences / surrounding prose). Returns only
    well-formed {category, value, confidence}.
    """
    s = (raw or "").strip()
    if "```" in s:
        s = re.sub(r"```(?:json)?", "", s).strip("` \n")
    i, j = s.find("["), s.rfind("]")
    if i == -1 or j == -1 or j < i:
        return []
    try:
        arr = json.loads(s[i:j + 1])
    except Exception:  # noqa: BLE001
        return []
    out: list[dict] = []
    if isinstance(arr, list):
        for o in arr:
            if not isinstance(o, dict):
                continue
            cat = str(o.get("category", "") or "").strip()
            val = str(o.get("value", "") or "").strip()
            if not cat or not val:
                continue
            try:
                conf = float(o.get("confidence", 0.7))
            except (TypeError, ValueError):
                conf = 0.7
            out.append({"category": cat, "value": val,
                        "confidence": max(0.0, min(1.0, conf))})
    return out


def extract_maker_facts(text: str, llm_fn: Callable[[str], str]) -> list[dict]:
    """One LLM call → durable self-facts. `llm_fn(prompt) -> str`. Soft (returns [] on any failure). Caller must have
    pre-filtered with `looks_like_self_disclosure`.
    """
    try:
        raw = llm_fn(build_extraction_prompt(text)) or ""
    except Exception as e:  # noqa: BLE001
        logger.debug("[MakerFactExtractor] llm call failed: %s", e)
        return []
    return _parse_facts(raw)


def maker_fact_loop(queue, maker_store, llm_fn, stop_event,
                    interval_s: float = 20.0, per_pass_cap: int = 8) -> None:
    """Off-hot-path daemon (sibling of the turn-judge): drain Maker turns, gate, and write extracted facts to the
    Maker model. LLM is network I/O on its own thread → no GIL/heartbeat starvation. Every step soft — a failure
    must never break chat.
    """
    while not stop_event.wait(interval_s):
        n = 0
        try:
            while queue and n < per_pass_cap:
                item = queue.popleft()
                n += 1
                text = str((item or {}).get("prompt", "") or "").strip()
                if not text or not looks_like_self_disclosure(text):
                    continue
                facts = extract_maker_facts(text, llm_fn)
                logger.info(
                    "[MakerFactExtractor] maker self-disclosure turn drained → "
                    "%d candidate fact(s) extracted", len(facts))
                for f in facts:
                    try:
                        maker_store.record_fact(
                            category=f["category"], value=f["value"],
                            provenance="maker-told", confidence=f["confidence"],
                            source_turn=text[:280])
                        logger.info(
                            "[MakerFactExtractor] recorded MakerFact "
                            "category=%s provenance=maker-told confidence=%.2f",
                            str(f.get("category", "")),
                            float(f.get("confidence", 0.0) or 0.0))
                    except Exception as e:  # noqa: BLE001
                        logger.debug("[MakerFactExtractor] record_fact soft-fail: %s", e)
        except Exception as e:  # noqa: BLE001
            logger.debug("[MakerFactExtractor] loop pass soft-fail: %s", e)
