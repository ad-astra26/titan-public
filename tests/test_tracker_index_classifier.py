"""Falsifier: a tracker entry marked ✅ must never be counted as still OPEN.

THE DEFECT (found 2026-08-21). Sampling four "OPEN" bugs found three already
fixed, which read as "the ledger is 75% fiction". It was not. The BODIES were
correct; the INDEX was wrong, and for one reason:

`tracker_indexer.classify()` matches a fixed vocabulary of status keywords —
`✅ FIXED`, `✅ PASSED`, `✅ RESOLVED`, `✅ CLOSED`, `✅ SHIPPED`, `SUPERSEDED`,
`WONTFIX`, … — and **defaults to `OPEN` when nothing matches**. Real entries
were written as `✅ LIVE-VERIFIED on T1` and `✅ DEPLOYED (…)`. Neither phrase
is in the vocabulary, so both fell through to the default and were counted
ACTIVE — with a green check sitting right there in the text.

That default is the whole bug. An unrecognised status does not fail, it
*quietly lies*, and it lies in the direction that wastes the most work: a
future session picks the entry up, re-derives a fixed bug, and concludes the
ledger cannot be trusted. Two sessions did exactly that today.

The fix has two halves, and the second is the load-bearing one:
  1. teach the vocabulary the phrasings actually in use;
  2. make a ✅-marked entry that still classifies OPEN a **hard error**, so the
     next unrecognised phrasing is reported instead of silently defaulting.
     Fail closed — the classifier must not guess about the thing it exists to
     decide.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "scripts" / "tracker_indexer.py"
    spec = importlib.util.spec_from_file_location("_tracker_indexer", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_tracker_indexer"] = mod          # dataclass needs it registered
    spec.loader.exec_module(mod)
    return mod


TI = _load()


def _status(line: str) -> str:
    return TI.classify(line)[0]


def _is_open(line: str) -> bool:
    return _status(line) in TI.OPEN_STATUSES


# ───────────────────────────────────────────────────── the phrasings in use ──
@pytest.mark.parametrize("line", [
    "- **Status:** ✅ LIVE-VERIFIED on T1 2026-06-21 (deployed via restart-module memory)",
    "- **Status:** ✅ DEPLOYED (offline + agno_worker restarted clean, 2026-06-21)",
    "- **Status:** ✅ VERIFIED 2026-08-21",
    "- **Status:** ✅ PASS under load (6h soak 2026-06-25)",
])
def test_checkmark_phrasings_classify_closed(line):
    assert not _is_open(line), (
        f"{line!r} classified {_status(line)!r} — a ✅ entry counted as still "
        "OPEN is the 2026-08-21 index defect")


@pytest.mark.parametrize("line", [
    # Found 2026-08-21 in the synthesis-audit cluster: the vocabulary has
    # "WONTFIX", the humans wrote "WON'T-FIX". One apostrophe and a hyphen, and
    # a deliberately-closed entry sat on the active list for two months.
    "- **Status:** 🚫 WON'T-FIX / NOT-A-BUG — closed 2026-06-22. The audit's fix CONTRADICTS the spec",
    "- **Status:** 🚫 NOT-A-BUG — the behaviour is specified",
    "- **Status:** WONTFIX — superseded by the P3 design",
])
def test_wontfix_phrasings_classify_closed(line):
    assert not _is_open(line), (
        f"{line!r} classified {_status(line)!r} — a deliberately-closed entry "
        "counted ACTIVE is the same silent-default defect as the ✅ case")


def test_the_wontfix_marker_is_also_guarded_against_unknown_phrasings():
    """🚫 is as unambiguous a 'closed' marker as ✅ — guard it the same way."""
    assert TI.contradictions("- **Status:** 🚫 SOME-NEW-WORDING-FOR-DECLINED")
    assert not TI.contradictions("- **Status:** 🚫 WON'T-FIX — spec-contradicting")


# ─────────────────────────────────────────── the guard that must not over-fire ──
@pytest.mark.parametrize("line", [
    "- **Status:** 🆕 OPEN",
    "- **Status:** 🛠 OPEN (part A fix-ready fleet-wide · part B pending)",
    "- **Status:** ⚠️ RE-OPENED — the fix was based on a WRONG HYPOTHESIS",
    "- **Status:** DEFERRED — waiting on the upstream rFP which SHIPPED",
    "- **Status:** INVESTIGATING",
])
def test_genuinely_open_entries_stay_open(line):
    assert _is_open(line), (
        f"{line!r} classified {_status(line)!r} — closing a live bug is far "
        "worse than leaving a dead one open; it disappears from the list")


def test_a_closed_status_that_mentions_open_prose_stays_closed():
    """Earliest-occurrence resolution — the existing behaviour, pinned."""
    assert not _is_open(
        "- **Status:** ✅ FIXED 2026-05-30 — the OPEN follow-up is tracked separately")


# ──────────────────────────────────────────────── the fail-closed invariant ──
def test_an_unrecognised_checkmark_status_is_reported_not_guessed():
    """THE LOAD-BEARING HALF.

    Vocabulary will always lag how people write. What must not happen again is
    an unrecognised phrasing silently defaulting to OPEN. `contradictions()`
    surfaces them.
    """
    assert hasattr(TI, "contradictions"), (
        "tracker_indexer has no contradictions() — nothing stops the next "
        "unrecognised ✅ phrasing from silently reading OPEN again")
    bad = TI.contradictions("- **Status:** ✅ TOTALLY-NEW-PHRASING 2026-09-01")
    assert bad, "a ✅ status that classifies OPEN must be reported, not guessed"
    assert not TI.contradictions("- **Status:** ✅ FIXED 2026-05-30")
    assert not TI.contradictions("- **Status:** 🆕 OPEN")


# ────────────────────────────────────────────────────── the real trackers ──
@pytest.mark.parametrize("tracker", [
    "titan-docs/BUGS.md",
    "titan-docs/OBSERVABLES.md",
    "titan-docs/DEFERRED_ITEMS.md",
])
def test_no_tracker_entry_is_both_checkmarked_and_active(tracker):
    """WIRING TEST — drives the REAL files, which is where the defect lived."""
    path = ROOT / tracker
    if not path.is_file():
        pytest.skip(f"{tracker} not present")
    lines = path.read_text().splitlines()
    offenders = []
    for i, line in enumerate(lines):
        if not line.startswith("### "):
            continue
        status = next((x for x in lines[i:i + 14] if "**Status:**" in x), None)
        if status and TI.contradictions(status):
            offenders.append(f"{line[4:80]}\n        {status.strip()[:110]}")
    assert not offenders, (
        f"{len(offenders)} entry(ies) in {tracker} are marked ✅ but counted "
        "ACTIVE — they will be re-investigated by a future session:\n  "
        + "\n  ".join(offenders))
