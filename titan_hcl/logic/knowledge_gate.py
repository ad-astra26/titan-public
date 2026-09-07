"""Knowledge gate — shared "what does Titan know about topic X?" utility."""
from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_DB = "data/inner_memory.db"

# Same stopword set as agno_hooks.py section [24]. Kept in sync here so
# both the /chat path and the X path extract topics identically.
STOPWORDS = frozenset({
    "i", "a", "the", "is", "are", "was", "were", "do", "does",
    "what", "how", "why", "when", "where", "who", "which",
    "can", "could", "would", "should", "will", "to", "of",
    "in", "on", "at", "for", "with", "and", "or", "but",
    "not", "this", "that", "it", "my", "your", "me", "you",
    "be", "have", "has", "had", "been", "being", "am",
    "tell", "about", "please", "hi", "hello", "hey", "thanks",
})

_WORD_RE = re.compile(r"[a-zA-Z]+")


def extract_topic_words(text: str, max_words: int = 5) -> list[str]:
    """Extract candidate topic words from free-form text."""
    if not text:
        return []
    out: list[str] = []
    for w in _WORD_RE.findall(text.lower()):
        if len(w) <= 2:
            continue
        if w in STOPWORDS:
            continue
        out.append(w)
        if len(out) >= max_words:
            break
    return out


def check_topic_confidence(topics: list[str],
                           db_path: str = _DEFAULT_DB) -> float:
    """Return max confidence across all knowledge_concepts rows whose topic LIKE-matches any of the given keywords."""
    conf, _topic = check_topic_confidence_with_match(topics, db_path=db_path)
    return conf


def check_topic_confidence_with_match(
        topics: list[str],
        db_path: str = _DEFAULT_DB) -> tuple[float, str]:
    """Like `check_topic_confidence` but also returns the matched topic."""
    if not topics:
        return 0.0, ""
    if not Path(db_path).exists():
        return 0.0, ""
    try:
        db = sqlite3.connect(db_path, timeout=2.0)
        try:
            best_conf = 0.0
            best_topic = ""
            for kw in topics:
                row = db.execute(
                    "SELECT topic, confidence FROM knowledge_concepts "
                    "WHERE topic LIKE ? "
                    "ORDER BY confidence DESC LIMIT 1",
                    (f"%{kw}%",)
                ).fetchone()
                if row and row[1] is not None:
                    try:
                        v = float(row[1])
                    except (TypeError, ValueError):
                        continue
                    if v > best_conf:
                        best_conf = v
                        best_topic = str(row[0] or "")
            return best_conf, best_topic
        finally:
            db.close()
    except sqlite3.Error as e:
        logger.debug("[knowledge_gate] DB error on topics=%s: %s", topics, e)
        return 0.0, ""


def assess_text(text: str, db_path: str = _DEFAULT_DB,
                max_words: int = 5) -> tuple[list[str], float]:
    """Convenience: extract topic words AND look up confidence."""
    topics = extract_topic_words(text, max_words=max_words)
    return topics, check_topic_confidence(topics, db_path=db_path)
