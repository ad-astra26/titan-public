"""titan_hcl.synthesis.confirmation_intent — deterministic confirm/dispute detector."""
from __future__ import annotations

import re

# Explicit dispute of / request to re-do the prior researched answer.
_DISPUTE_RE = re.compile(
    r"\b(wrong|incorrect|inaccurate|not (?:right|correct|true|it|quite)|"
    r"that'?s (?:wrong|incorrect|not (?:right|it))|search (?:more|again)|"
    r"look (?:it up )?again|try again|doesn'?t (?:seem|look) right|"
    r"out[ -]?dated|out[ -]of[ -]date|stale|disagree|"
    r"that'?s not (?:it|right|true))\b",
    re.IGNORECASE,
)
# Leading "no"/"nope" that is a dispute (excludes benign "no problem/worries/thanks").
_LEADING_NO_RE = re.compile(
    r"^\s*(?:no|nope)\b(?!\s+(?:problem|worries|thanks|thank|big deal))",
    re.IGNORECASE,
)

# Explicit positive acknowledgement of the prior answer.
_CONFIRM_RE = re.compile(
    r"\b(thanks|thank you|thx|cheers|correct|exactly|perfect|great|"
    r"that'?s (?:it|right|correct|helpful)|yep|yeah|"
    r"got it|makes sense|helpful|appreciate|spot on|accurate|"
    r"good (?:answer|to know)|that helps|nice one)\b",
    re.IGNORECASE,
)
_BARE_YES_RE = re.compile(r"\byes\b", re.IGNORECASE)


def detect_confirmation(user_turn: str) -> str:
    """Classify the user's reaction to the prior researched answer."""
    text = user_turn or ""
    if _DISPUTE_RE.search(text) or _LEADING_NO_RE.search(text):
        return "dispute"
    if _CONFIRM_RE.search(text) or _BARE_YES_RE.search(text):
        return "confirm"
    return "neutral"
