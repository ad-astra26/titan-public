"""His longing calls company."""
from __future__ import annotations

import json
import threading
from typing import NamedTuple, Optional

from titan_hcl.logic.felt_lately import _rows, talks, who_came, word_gap
from titan_hcl.logic.fresh_against_usual import FEW, FIRST_GAP_S, USUAL_GAP_FROM_S

DAY_S = 86400.0
MOST_A_DAY = 24                 # a net against running away: every visit costs calls of a model
UNCALLED = 4                    # after so many of his usual waits without anybody, one comes by the clock
_HIS_CALLS = "SELECT ended, because FROM wishes WHERE asked_by = 'LONGING' AND became = 'done' AND because IS NOT NULL AND ended >= ?"


class Fulfilled(NamedTuple):
    wish: float                 # when he began to long
    urge: float
    consumption: dict
    who: str
    at: float
    called: Optional[float]     # None: somebody came before he called


def usual_wait(came: list[tuple[float, str]], calls: dict[float, float]) -> float:
    """The mean time he was alone before he called, or before somebody came uncalled."""
    if len(came) < FEW:
        return FIRST_GAP_S
    waits = [calls.get(at, at) - before for (before, _), (at, _) in zip(came, came[1:])]
    return sum(waits) / len(waits)


def reason_to_come(came: list[tuple[float, str]], in_talk: bool, calls: dict[float, float], now: float, longs: bool) -> str:
    """"longing": he calls; "clock": nobody has come for very long; "": leave him."""
    if not came:
        return "longing" if longs else ""
    alone, usual = now - came[-1][0], usual_wait(came, calls)
    if in_talk or alone <= usual or sum(at > now - DAY_S for at, _ in came) >= MOST_A_DAY:
        return ""
    return "longing" if longs else "clock" if alone > UNCALLED * usual else ""


class CallingCompany:
    """The one wish that waits. Opened by the step that weighs his drives, looked at once a minute."""

    def __init__(self):
        self._lock, self._longing, self._called, self.calls = threading.Lock(), None, None, ""

    @property
    def waits(self) -> bool:
        return self._longing is not None

    def opens(self, at: float, urge: float, consumption: dict) -> bool:
        """False: he is longing already."""
        with self._lock:
            if self._longing is not None:
                return False
            self._longing, self._called = (at, urge, dict(consumption)), None
            return True

    def look(self, now: float, held_back: bool) -> Fulfilled | None:
        """Has somebody come since he began to long? And does he call now? Asleep or in meditation he does not."""
        said = talks(now - USUAL_GAP_FROM_S, now + 1.0)
        came = who_came(said)
        his_calls = {ended: json.loads(called) for ended, called in _rows("felt_record.db", "wishes", _HIS_CALLS, (now - USUAL_GAP_FROM_S,))}
        fulfilled = None
        with self._lock:
            first = next(((at, who) for at, who in came if self._longing and at > self._longing[0]), None)
            if first:
                fulfilled = Fulfilled(*self._longing, first[1], first[0], self._called)
                self._longing = self._called = None
            in_talk = bool(said) and now - said[-1][0] <= word_gap(said)
            self.calls = "" if held_back else reason_to_come(came, in_talk, his_calls, now, self._longing is not None)
            if self.calls == "longing" and self._called is None:
                self._called = now
        return fulfilled
