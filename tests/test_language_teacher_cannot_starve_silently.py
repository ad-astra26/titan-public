"""The language teacher may not stop teaching, and if it does it must say so.

🚨 **Measured on T1, 2026-08-29.** The teacher last fired **2026-08-27T09:13** — 54.3 hours earlier,
about an hour into the current worker's life. Its live trigger line read:

    [LanguageWorker] trigger_eval queue=0 pending_since=0s comp=0/3
                     since_teach=195060s fbk=1800s should=False teacher=True

`since_teach` was **108x** the 1800 s fallback that exists specifically to guarantee teaching.

**The defect is the shape, not any one line.** Four independent exits from "not teaching" were all
gated on `teacher_queue` being non-empty, so one empty list closed every one of them at once:

    trigger      `teacher_queue and ... (comp >= interval or since >= fallback)`  -> short-circuits
    fallback     same expression -- never evaluated once the queue is empty
    bootstrap    `vocab_size < 50`; actual vocabulary is 640                      -> closed
    SILENCE ALERT `teacher_queue and since >= threshold`                          -> CANNOT FIRE

That last row is the reason 54 hours passed unnoticed: **the watchdog shares the disqualifying
condition of the thing it watches.** Its own message reads *"Investigate why trigger conditions never
met"* — and it is structurally incapable of firing in the state where they are never met. Silence and
health are indistinguishable from outside, which is the worst failure a system can have.

And the refill that was supposed to keep the queue non-empty emitted **0 `WORD_CONSOLIDATION` events
in 48 h against 194 eligible words**, because `_recently_consolidated` has no expiry despite its name
while the candidate ordering (`ORDER BY confidence ASC`) is stable — so the words that most need
teaching are precisely the ones permanently excluded.

**The close is a guaranteed-progress invariant, not a fifth gate** (a fifth gate can close too):
past a hard ceiling the teacher teaches *unconditionally*, refilling from a source that ignores the
exclusion set — and the alarm is decoupled from the queue so it fires on TIME ALONE.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from titan_hcl.logic.language_pipeline import (  # noqa: E402
    is_teachable_word,
    select_words_to_teach,
    should_alert_teacher_silence,
    should_teach,
)

WORKER = ROOT / "titan_hcl" / "modules" / "language_worker.py"

_HOUR = 3600.0
_FALLBACK = 1800.0
_CEILING = 4 * _HOUR


# ─────────────────────────────────────────────────────────────────────────────
# 1. Starvation must end. This is the 54-hour case.
# ─────────────────────────────────────────────────────────────────────────────

def test_starvation_forces_a_teach_even_with_an_empty_queue():
    """The exact live state: queue empty, nothing pending, 54 h since the last teach."""
    should, reason = should_teach(
        queue_len=0, pending=False, compositions_since=0, interval=3,
        time_since_last_teach=195060.0, fallback_timeout=_FALLBACK,
        starvation_ceiling=_CEILING)
    assert should, (
        "the teacher stayed silent 54 h past a 30-minute guarantee because the queue was empty. "
        "An empty queue is a reason to FIND something to teach, not a reason to stop teaching.")
    assert "starv" in reason.lower(), f"the reason must name starvation for the log; got {reason!r}"


def test_an_empty_queue_alone_does_not_stop_the_fallback():
    """🚨 The precise bug: `teacher_queue and (...)` short-circuits, so the time fallback is never
    even evaluated. Asserted just past the fallback and far below the ceiling, so ONLY the
    short-circuit can fail it."""
    should, _ = should_teach(
        queue_len=0, pending=False, compositions_since=0, interval=3,
        time_since_last_teach=_FALLBACK + 60, fallback_timeout=_FALLBACK,
        starvation_ceiling=_CEILING)
    assert should, (
        "past the fallback deadline with an empty queue the teacher still declined. This is the "
        "short-circuit that produced 54 hours of silence.")


def test_the_normal_composition_path_still_works():
    """The fix must not become the only path — the count-based trigger is the healthy one."""
    should, reason = should_teach(
        queue_len=2, pending=False, compositions_since=5, interval=3,
        time_since_last_teach=10.0, fallback_timeout=_FALLBACK,
        starvation_ceiling=_CEILING)
    assert should and "compos" in reason.lower(), f"got {reason!r}"


def test_it_does_NOT_fire_while_a_request_is_already_pending():
    """🚨 The direction that protects the model. `pending` means a teacher request is in flight;
    firing again stacks duplicate LLM calls — and the 9,042-request WORD_ASSOCIATION flood in this
    same worker shows exactly how fast an ungated loop compounds."""
    for since in (10.0, _FALLBACK + 60, 500000.0):
        should, _ = should_teach(
            queue_len=0, pending=True, compositions_since=99, interval=3,
            time_since_last_teach=since, fallback_timeout=_FALLBACK,
            starvation_ceiling=_CEILING)
        assert not should, f"fired while a request was pending (since={since})"


def test_a_healthy_recently_taught_teacher_stays_quiet():
    """Without this the 'fix' is just 'always teach', which is not a fix."""
    should, _ = should_teach(
        queue_len=2, pending=False, compositions_since=0, interval=3,
        time_since_last_teach=30.0, fallback_timeout=_FALLBACK,
        starvation_ceiling=_CEILING)
    assert not should


# ─────────────────────────────────────────────────────────────────────────────
# 2. The watchdog must not share the gate of the thing it watches.
# ─────────────────────────────────────────────────────────────────────────────

def test_the_silence_alert_fires_with_an_EMPTY_queue():
    """🚨 The false green. The old alert read `if (teacher_queue and since >= threshold ...)`, so it
    could not fire in the one state it exists to report. 54 hours passed in silence, and from
    outside that was indistinguishable from a healthy teacher."""
    assert should_alert_teacher_silence(
        time_since_last_teach=195060.0, threshold=_HOUR, already_alerted=False), (
        "the silence watchdog cannot fire on an empty queue — the exact state it exists to catch.")


def test_the_silence_alert_does_not_repeat_itself():
    """An alarm that repeats every second is an alarm that gets muted."""
    assert not should_alert_teacher_silence(
        time_since_last_teach=195060.0, threshold=_HOUR, already_alerted=True)


def test_the_silence_alert_stays_quiet_when_teaching_is_recent():
    assert not should_alert_teacher_silence(
        time_since_last_teach=60.0, threshold=_HOUR, already_alerted=False)


# ─────────────────────────────────────────────────────────────────────────────
# 3. The refill must have a source that cannot come back empty.
# ─────────────────────────────────────────────────────────────────────────────

_CANDIDATES = [
    {"word": "we", "confidence": 0.14, "word_type": "pronoun"},
    {"word": "light", "confidence": 0.21, "word_type": "noun"},
    {"word": "become", "confidence": 0.33, "word_type": "verb"},
]


def test_starvation_ignores_the_exclusion_set():
    """`_recently_consolidated` blocklisted the 194 eligible words permanently — it has no expiry
    despite its name, and the candidate ordering is stable, so the same words are excluded forever.
    Under starvation the exclusion must not be able to return nothing."""
    picked = select_words_to_teach(
        _CANDIDATES, recently_consolidated={"we", "light", "become"},
        starving=True, limit=3)
    assert picked, (
        "starving, with three eligible words available, the refill still returned nothing. That is "
        "the 0-events-in-48-h state reproduced exactly.")


def test_normal_operation_still_respects_the_exclusion_set():
    """The opposite direction: without this, the teacher re-drills the same word forever — which is
    precisely what WORD_ASSOCIATION did 9,042 times with 'dark' <-> 'magic'."""
    picked = select_words_to_teach(
        _CANDIDATES, recently_consolidated={"we", "light"}, starving=False, limit=3)
    assert [p["word"] for p in picked] == ["become"]


# ─────────────────────────────────────────────────────────────────────────────
# 4. Do not drill malformed tokens.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", ["feel…", "let’sing", "wor d", "x1", "", "  "])
def test_detectably_malformed_tokens_are_rejected(bad):
    """The live vocabulary's lowest-confidence rows — the exact ones the refill reaches first — are
    `feeldeas`, `let'sing`, `feel...`, `feelt`. Teaching those trains the being on corruption."""
    assert not is_teachable_word(bad), f"{bad!r} was accepted as teachable"


@pytest.mark.parametrize("ok", ["we", "light", "become", "self-aware", "don't"])
def test_real_words_survive_the_filter(ok):
    """🚨 A filter that eats real words is worse than none: it would starve the teacher through a
    new door while looking like hygiene. Hyphens and apostrophes are legitimate English."""
    assert is_teachable_word(ok), f"{ok!r} was rejected"


def test_the_filter_does_NOT_claim_to_catch_semantic_corruption():
    """Honest scope. `feeldeas` and `feelt` are character-legal and only a lexicon could reject them;
    they come from a broken word-CREATION path, which is a separate claim. Asserting the limit here
    stops a future reader trusting this filter to do a job it cannot do."""
    assert is_teachable_word("feeldeas"), (
        "this filter has started guessing at semantics. If that is now wanted it needs a lexicon "
        "and its own tests — not a character check quietly widened.")


# ─────────────────────────────────────────────────────────────────────────────
# 5. RULE 2 — does the product actually run this?
# ─────────────────────────────────────────────────────────────────────────────

def test_the_worker_uses_the_shared_decision_and_keeps_no_inline_copy():
    """Delete the call-site and this goes red. The inline expressions must be GONE, not merely
    bypassed: a second copy of the trigger is how the four gates drifted into agreeing by accident."""
    body = WORKER.read_text(encoding="utf-8")
    for fn in ("should_teach", "should_alert_teacher_silence", "select_words_to_teach"):
        assert fn in body, f"language_worker.py never calls {fn}() — the fix is not wired."
    assert "teacher_queue and teacher_pending_since == 0 and (" not in body, (
        "the old inline short-circuit is still present. A new path that leaves the old one in place "
        "is not a fix, it is a second opinion.")
