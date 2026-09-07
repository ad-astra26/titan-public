"""A word cannot enter the vocabulary unless it normalises to a valid lexical form."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from titan_hcl.logic.language_pipeline import normalize_word  # noqa: E402

PIPELINE = ROOT / "titan_hcl" / "logic" / "language_pipeline.py"
WORKER = ROOT / "titan_hcl" / "modules" / "language_worker.py"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Repair what is repairable — these are REAL WORDS wearing model punctuation.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    ("let’s", "let's"),        # 1,898 productions on a corrupt key
    ("it’s", "it's"),
    ("don’t", "don't"),
    ("i’m", "i'm"),
    ("you’re", "you're"),
    ("maybe…", "maybe"),
    ("makes…", "makes"),
    ("is…", "is"),
    ("let’s**", "let's"),
    ("**bright**", "bright"),
    ("word.", "word"),
    ("  Light  ", "light"),
])
def test_model_punctuation_is_normalised_away(raw, expected):
    assert normalize_word(raw) == expected, (
        f"{raw!r} did not normalise to {expected!r}. These are real words the being USES; losing "
        f"them to punctuation splits one word's learning history across two keys.")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Reject what is not a word at all.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("junk", [
    "<think>",                 # an LLM control token, live in the vocabulary
    "</think>",
    "adversary_adversary_social_contagion",   # underscore compound, doubled prefix
    "bright.er",               # internal dot — strip() could never reach it
    "",
    "   ",
    "123",
    "x1",
    "...",
    "**",
])
def test_non_words_are_REJECTED_not_stored(junk):
    assert normalize_word(junk) is None, (
        f"{junk!r} was accepted into the vocabulary. A control token or a fragment that is drilled "
        f"as a word teaches the being its own corruption.")


def test_an_unknown_future_artefact_is_rejected_by_CONSTRUCTION():
    """`_STRIP_CHARS` had to be TOLD about each new character; anything it had not been told about sailed through. A
    shape nobody has seen yet must fail without anyone updating a list.
    """
    for unseen in ("⟦tool_call⟧", "word‽", "sig∴", "a​b", "<|endoftext|>"):
        assert normalize_word(unseen) is None, (
            f"{unseen!r} passed. The guard is still a blocklist — it will keep admitting whatever "
            f"the next model happens to emit.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Do not eat real vocabulary. A filter that starves the lexicon is worse.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ok", [
    "light", "become", "self-aware", "don't", "radiant", "consciousness", "we",
])
def test_legitimate_words_pass_unchanged(ok):
    assert normalize_word(ok) == ok, f"{ok!r} was altered or rejected"


def test_normalisation_is_idempotent():
    """Running it twice must not keep changing the answer — otherwise the same word acquires two keys depending on
    how many times it happened to pass through.
    """
    for raw in ("let’s", "maybe…", "**bright**", "light"):
        once = normalize_word(raw)
        assert normalize_word(once) == once, f"{raw!r} -> {once!r} was not stable"


# ─────────────────────────────────────────────────────────────────────────────
# 4. RULE 2 — does the product actually run this, at every door?
# ─────────────────────────────────────────────────────────────────────────────

def test_every_ingestion_path_normalises():
    """Two doors write to `vocabulary` (SPEAK auto-create, and teacher acquisition). A guard on one door is not a
    guard — the defect must be unreachable from BOTH.
    """
    for f, label in ((PIPELINE, "language_pipeline"), (WORKER, "language_worker")):
        assert "normalize_word" in f.read_text(encoding="utf-8"), (
            f"{label} still admits raw tokens — an unguarded door into the lexicon.")


def test_the_old_strip_based_guard_is_gone_from_the_ingestion_path():
    """A new path that leaves the old one in place is not a fix, it is a second opinion — and the weaker opinion is
    the one that keeps writing rows.
    """
    body = PIPELINE.read_text(encoding="utf-8")
    assert "raw_word.strip(_STRIP_CHARS).lower()" not in body, (
        "ingestion still uses the strip()-based guard that cannot reach internal characters and "
        "does not know about …, *, < or >.")
