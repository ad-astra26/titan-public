"""A periodic gate must ADVANCE when it fires — reading without writing is what floods a bus.

🚨 **Measured on T1, 2026-08-29.** `language_worker`'s WORD_ASSOCIATION discovery is commented
*"every 10 min"*. It fired **9,042 times in 6 hours** — every one of them the identical pair
`'dark' <-> 'magic'` — and 7,244 of the resulting meta-requests came back `rate_limited`.

The mechanism, traced to the line:

    line 812  if (now - _consolidation_last_check >= _consolidation_interval ...):
    line 815      _consolidation_last_check = now          # <- the ONLY writer
    line 1024 if (now - _consolidation_last_check >= _consolidation_interval * 0.5 ...):
                  # reads the same variable, NEVER writes it

So for 300 s of every 600 s cycle the second condition is permanently true and fires on every tick
of a 1 Hz loop. The arithmetic confirms it rather than merely fitting: half of six hours at 1 Hz is
~10,800 ticks, and 9,042 were observed.

**The `rate_limited` responses were a SYMPTOM of the flood, not an independent fault** — worth
stating because it is exactly the kind of nearby-and-plausible thing that gets reported as a cause.

**Why a gate object and not a fixed line.** Fixing the one call site leaves the shape intact:
"read a timestamp someone else owns" is available everywhere, and a borrowed timer is invisible in
review because both halves look correct in isolation. A gate where the CHECK performs the ADVANCE
makes read-without-write unrepresentable — you cannot ask "is it due?" without the answer costing
you the interval.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from titan_hcl.utils.periodic_gate import PeriodicGate  # noqa: E402

WORKER = ROOT / "titan_hcl" / "modules" / "language_worker.py"


def test_it_fires_once_then_holds_for_the_interval():
    g = PeriodicGate(600.0)
    assert g.due(1000.0), "a fresh gate must fire immediately — startup work should not wait a cycle"
    assert not g.due(1001.0)
    assert not g.due(1599.0)
    assert g.due(1600.0), "it never re-opened after a full interval"


def test_a_tight_polling_loop_cannot_make_it_fire_more_than_once_per_interval():
    """🚨 The actual defect, reproduced as a loop. At 1 Hz over one 600 s interval the old code
    fired ~300 times; this must fire exactly once."""
    g = PeriodicGate(600.0)
    fires = sum(1 for t in range(1000, 1600) if g.due(float(t)))
    assert fires == 1, (
        f"fired {fires} times across one interval of 1 Hz polling. That is the 9,042-requests-in-6h "
        f"flood: a gate that answers 'due' without advancing turns every tick into an action.")


def test_the_answer_IS_the_advance():
    """A `due()` that returned True without advancing would be the original bug wearing a class
    name. Two calls at the same instant must not both fire."""
    g = PeriodicGate(600.0)
    assert g.due(5000.0)
    assert not g.due(5000.0), "the same instant fired twice — checking did not advance the gate."


def test_a_long_stall_does_not_bank_up_a_burst():
    """After a 10-interval stall it must fire ONCE, not ten times. Catch-up bursts are how a
    recovering worker DDoSes the very service it was waiting on."""
    g = PeriodicGate(600.0)
    assert g.due(1000.0)
    assert g.due(7000.0)
    assert not g.due(7001.0)


def test_gates_are_independent():
    """The whole defect was one timer serving two consumers. Two gates must not share state."""
    a, b = PeriodicGate(600.0), PeriodicGate(600.0)
    assert a.due(1000.0)
    assert b.due(1000.0), "a second gate was suppressed by the first — shared state, again."


# ─────────────────────────────────────────────────────────────────────────────
# RULE 2 — does the product actually run this?
# ─────────────────────────────────────────────────────────────────────────────

def test_word_association_owns_its_cadence_and_no_longer_borrows_consolidation():
    body = WORKER.read_text(encoding="utf-8")
    assert "PeriodicGate" in body, "language_worker.py does not use PeriodicGate — not wired."
    assert "_consolidation_last_check >= _consolidation_interval * 0.5" not in body, (
        "WORD_ASSOCIATION still reads the consolidation timer it never advances. That single "
        "expression is the 9,042-request flood.")
