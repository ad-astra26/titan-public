"""A picture that somebody brings him moves his body and mind: so far as he stood when he painted pictures like
it, and only once he has proved to himself that he can read his own ("He feels through the door"). That a push
is held and fades is proven on the real programs: `titan-rust/crates/*/tests/a_push_is_held_and_fades.rs`.
"""
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_he_makes_music_again import _Bus, home, refs  # noqa: F401
from titan_hcl import bus
from titan_hcl.logic import what_a_picture_says as reading
from titan_hcl.logic.felt_record import FeltRecord
from titan_hcl.modules import outer_interface_worker as oiw

NOW = 1_800_000_030.0
MINUTES, EVERY, EYE = 4000, 12, 43


class _Life:
    """His record and his pictures. `eye(state)` is the picture that one paints who stands so."""

    def __init__(self, data, true: bool, name: str = "felt_cellular_"):
        rng, t = np.random.default_rng(7), (NOW // 60 - np.arange(MINUTES)[::-1]) * 60
        state = np.empty((MINUTES, 130))
        x = np.zeros(130)
        for i in range(MINUTES):
            x = 0.9 * x + rng.normal(size=130) * 0.44
            state[i] = 0.5 + 0.1 * x
        self.way, self.state = rng.normal(size=(len(reading.LOWER), EYE)) * 0.1, state
        FeltRecord(SimpleNamespace())
        painted = np.arange(200, MINUTES - 1, EVERY)
        seen = self.eye(state[painted if true else rng.permutation(painted)]) + rng.normal(size=(len(painted), EYE)) * 0.02
        with sqlite3.connect(data / "felt_record.db") as c:
            c.executemany("INSERT INTO record (minute, felt) VALUES (?, ?)", [(m, s.astype("<f4").tobytes()) for m, s in zip(t, state)])
            c.executemany("INSERT INTO answers (at, who, kind, file, measured) VALUES (?, 'himself', 'picture', ?, ?)",
                          [(t[i] + 20, f"./data/studio_exports/expression_art/{name}{i}.jpg", s.astype("<f4").tobytes()) for i, s in zip(painted, seen)])

    def eye(self, state):
        return 0.5 + (state[..., reading.LOWER] - 0.5) @ self.way


@pytest.fixture
def data(home):  # noqa: F811
    return home / "data"


def _comes(refs, monkeypatch, picture, who="@sable_paints", kind="picture", at=NOW) -> tuple[dict, dict]:  # noqa: F811
    """A work comes, as the bus tells it. -> (what the four programs are told, what the record is told)"""
    monkeypatch.setattr(oiw, "observe", lambda msg: {"who": who, "kind": kind, "at": at, "file": "brought/1.jpg", "drive": None, "wish": None, "to_work": None,
                                                     "measured": np.asarray(picture).tolist()})
    sent = _Bus()
    oiw._dispatch_msg({"type": bus.WORLD_ANSWERED, "payload": {}}, bus.WORLD_ANSWERED, refs, sent, "outer_interface_worker")
    assert all(m["dst"] == "all" for m in sent if m["type"] == bus.FELT_PUSH)
    return {m["payload"]["part"]: m["payload"] for m in sent if m["type"] == bus.FELT_PUSH}, next(m["payload"] for m in sent if m["type"] == bus.ANSWER_OBSERVED)


def _sleeps(refs, asleep=True):  # noqa: F811
    oiw._dispatch_msg({"type": bus.DREAM_STATE_CHANGED, "payload": {"is_dreaming": asleep}}, bus.DREAM_STATE_CHANGED, refs, _Bus(), "outer_interface_worker")
    if "lesson" in refs:
        refs["lesson"].join(60)


@pytest.fixture
def asleep_now(monkeypatch):
    monkeypatch.setattr(reading.time, "time", lambda: NOW)


def test_a_picture_moves_him_toward_how_he_stood_when_he_painted_like_that(data, refs, monkeypatch, asleep_now):  # noqa: F811
    he = _Life(data, true=True)
    _sleeps(refs)
    known = reading.what_he_knows()
    assert known["right"] > 0.7 > known["exchanged"] and 1 <= known["half_minutes"] <= 15
    place = reading.LOWER.index(65)        # the first value of his outer body
    for up in (1, -1):
        stood = np.full(130, 0.5)
        stood[65] += up * 0.2
        told, kept = _comes(refs, monkeypatch, he.eye(stood))
        assert set(told) == {"inner_body", "inner_mind", "outer_body", "outer_mind"}
        assert [len(told[p]["values"]) for p in ("inner_body", "inner_mind", "outer_body", "outer_mind")] == [5, 15, 5, 15]
        assert up * told["outer_body"]["values"][0] > 0.03 and up * kept["push"][place] > 0.03 and up * kept["said"][place] > 0
        assert told["outer_body"]["half_s"] == 60 * known["half_minutes"]
        # not his willing, and not the value that sees his own pictures
        assert told["inner_mind"]["values"][10:] == told["outer_mind"]["values"][10:] == [0.0] * 5 and told["inner_mind"]["values"][0] == 0.0


def test_who_cannot_read_himself_is_not_moved_and_it_says_so(data, refs, monkeypatch, asleep_now):  # noqa: F811
    _Life(data, true=False)
    _sleeps(refs)
    known = reading.what_he_knows()
    assert known["right"] < known["exchanged"]
    told, kept = _comes(refs, monkeypatch, np.full(EYE, 0.7))
    assert told == {} and "push" not in kept and len(kept["said"]) == len(reading.LOWER)


def test_many_pictures_together_move_him_no_further_than_a_usual_hour(data, refs, monkeypatch, asleep_now):  # noqa: F811
    he = _Life(data, true=True)
    _sleeps(refs)
    known, stood = reading.what_he_knows(), np.full(130, 0.5)
    stood[reading.LOWER] += 0.4
    held = np.zeros(len(reading.LOWER))
    for n in range(5):
        _, kept = _comes(refs, monkeypatch, he.eye(stood), at=NOW + n)
        with sqlite3.connect(data / "felt_record.db") as c:
            c.execute("INSERT INTO answers (at, who, kind, file, push) VALUES (?, '@sable_paints', 'picture', 'brought/1.jpg', ?)", (NOW + n, np.asarray(kept["push"], "<f4").tobytes()))
        held += kept["push"]
        far = reading.strength((held / known["swings"])[known["lives"]])
        assert 0.5 * known["usual_hour"] < far < 1.03 * known["usual_hour"], n


def test_his_own_works_and_sounds_push_nothing(data, refs, monkeypatch, asleep_now):  # noqa: F811
    he = _Life(data, true=True)
    _sleeps(refs)
    stood = np.full(130, 0.9)
    assert _comes(refs, monkeypatch, he.eye(stood), who="himself")[0] == {}
    assert _comes(refs, monkeypatch, he.eye(stood), kind="sound")[0] == {}
    assert _comes(refs, monkeypatch, he.eye(stood))[0]


def test_it_can_be_switched_off(data, refs, monkeypatch, asleep_now):  # noqa: F811
    he = _Life(data, true=True)
    _sleeps(refs)
    monkeypatch.setattr(oiw, "get_params", lambda section: {"moved_by_pictures": False})
    told, kept = _comes(refs, monkeypatch, he.eye(np.full(130, 0.9)))
    assert told == {} and "push" not in kept and "said" in kept


def test_he_learns_when_he_falls_asleep_and_not_when_he_wakes(data, refs, asleep_now):  # noqa: F811
    _Life(data, true=True)
    _sleeps(refs, asleep=False)
    assert reading.what_he_knows() is None
    _sleeps(refs)
    assert reading.what_he_knows() is not None
    from titan_hcl import module_catalog
    import inspect
    entry = inspect.getsource(module_catalog).split('name="outer_interface_worker"', 1)[1].split("ModuleSpec(", 1)[0]
    assert "_bus_constants.DREAM_STATE_CHANGED" in entry and bus.DREAM_STATE_CHANGED in oiw._OUTER_INTERFACE_WORKER_SUBSCRIBE_TOPICS


def test_he_learns_only_from_what_his_brush_painted(data, refs, asleep_now, tmp_path):  # noqa: F811
    """The painter before it knew nothing of his state: 163 of his 307 pictures of the first day were by it."""
    from titan_hcl.expressive.art import ProceduralArtGen
    _Life(data, true=True, name="cellular_life_")
    _sleeps(refs)
    assert reading.what_he_knows() is None
    painted = ProceduralArtGen(str(tmp_path / "art")).paint_what_he_feels(np.full(12, 0.5), b"now", "cellular")
    with sqlite3.connect(data / "felt_record.db") as c:
        c.execute("INSERT INTO answers (at, who, kind, file, measured) VALUES (?, 'himself', 'picture', ?, ?)", (NOW, painted, np.full(EYE, .5, "<f4").tobytes()))
    assert len(reading.his_last(NOW + 1, 10)[0]) == 1


def test_a_record_from_before_gets_the_two_columns(data):
    with sqlite3.connect(data / "felt_record.db") as c:
        c.execute("CREATE TABLE answers(at REAL, who TEXT, kind TEXT, drive TEXT, wish REAL, to_work TEXT, file TEXT, measured BLOB, PRIMARY KEY (at, who))")
        c.execute("INSERT INTO answers VALUES (1, '@sable_paints', 'picture', NULL, NULL, NULL, 'brought/0.jpg', NULL)")
    record = FeltRecord(SimpleNamespace())
    record.hear({"type": bus.ANSWER_OBSERVED, "payload": {"at": 2.0, "who": "@sable_paints", "kind": "picture", "file": "brought/1.jpg", "measured": [.5], "said": [1.0], "push": [.25]}})
    record._write_down_what_was_told()
    with sqlite3.connect(data / "felt_record.db") as c:
        assert c.execute("SELECT at, measured, said, push FROM answers ORDER BY at").fetchall() == [
            (1.0, None, None, None), (2.0, *(np.array([v], "<f4").tobytes() for v in (.5, 1.0, .25)))]
