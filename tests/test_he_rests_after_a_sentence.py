"""After a sentence he rests, and a strong urge ends the rest sooner than a weak one."""
from __future__ import annotations

import json
import queue
import time
from pathlib import Path

import pytest

from titan_hcl import bus
from titan_hcl.modules import expression_worker

RECORDED = json.loads((Path(__file__).parent / "fixtures" / "t1_hormone_levels_20261225.json").read_text())


@pytest.fixture
def live(monkeypatch):
    """Let him live through `levels(second)` for some minutes, one look every 5 s as in the worker. Returns when he
    spoke.
    """
    now = [1_800_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    shipped = expression_worker.get_params("expression_composites")       # read once: without a running Titan every read merges the files
    assert "speak_rest_fade_per_s" in shipped
    monkeypatch.setattr(expression_worker, "get_params", lambda section: dict(shipped))

    def run(levels, minutes, manager=None, overlay=None, others=None):
        manager = manager or expression_worker._init_expression_manager()
        overlay, start, spoke = {} if overlay is None else overlay, now[0], []
        edges = expression_worker._CompositeMetaCgnEdgeHolder()
        while now[0] < start + minutes * 60:
            q = queue.Queue()
            expression_worker._drive_evaluate_all(manager, dict(levels(now[0] - start)), edges, q, "expression_worker",
                                                  consume_overlay=overlay)
            sent = list(q.queue)
            if any(m["type"] == bus.SPEAK_REQUEST_PENDING for m in sent):
                spoke.append(now[0] - start)
            if others is not None:
                others += [m["payload"]["composite"] for m in sent if m["type"] == bus.EXPRESSION_FIRED and m["dst"] == "all"]
            now[0] += 5.0
        return spoke
    return run


def _gaps(spoke):
    return [b - a for a, b in zip(spoke, spoke[1:])]


def _recorded(second):
    second %= RECORDED[-1][0]
    return [levels for at, levels in RECORDED if at <= second][-1]


def _steady(level):
    return lambda _: {"CREATIVITY": level, "REFLECTION": level, "EMPATHY": level}


def test_on_his_real_hormones_he_speaks_neither_in_runs_nor_never(live):
    spoke = live(_recorded, 60)
    assert min(_gaps(spoke)) >= 30
    assert 10 <= len(spoke) <= 20


def test_no_level_a_hormone_can_reach_brings_two_sentences_within_half_a_minute(live):
    assert min(_gaps(live(_steady(6.0), 30))) >= 30    # the highest learned threshold 2.0, the highest ceiling 3 times that


def test_a_strong_urge_ends_the_rest_sooner(live):
    strong, weak = _gaps(live(_steady(1.8), 60)), _gaps(live(_steady(0.7), 60))
    assert max(strong) < min(weak)


def test_a_weak_urge_stays_silent(live):
    assert live(_steady(0.45), 60) == []


def test_how_long_he_rests_is_a_setting_that_acts_at_once(live, monkeypatch):
    manager = expression_worker._init_expression_manager()
    slow = live(_steady(1.8), 30, manager)
    monkeypatch.setattr(expression_worker, "get_params", lambda section: {"speak_rest_fade_per_s": 0.0028})
    fast = live(_steady(1.8), 30, manager)
    assert len(fast) >= 1.7 * len(slow)


def test_his_sentence_is_felt_by_the_hormones_and_does_not_silence_the_others_beyond_that(live):
    """The tally of what is under way belongs to the other five; a sentence never went into it before he spoke again."""
    overlay = {}
    live(_steady(0.52), 0.05, overlay=overlay)
    assert overlay["consumed"] == {}
