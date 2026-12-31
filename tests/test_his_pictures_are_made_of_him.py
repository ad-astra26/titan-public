"""His pictures were made of the time and of one number that never moved (richer pictures, b to f)."""
from __future__ import annotations

import asyncio
import sqlite3
import time

import numpy as np
import pytest
from PIL import Image

from titan_hcl.core import state_registry as reg
from titan_hcl.logic import his_ways
from titan_hcl.logic.agency.helpers.art_generate import ArtGenerateHelper
from titan_hcl.logic.felt_record import PARTS

NOW = 1_800_000_000.0


def _life(minutes: int, seed: int = 1, end: float = NOW) -> np.ndarray:
    """Minutes of a life in which 130 values move in a few ways of their own."""
    r = np.random.default_rng(seed)
    t = np.arange(minutes)[:, None]
    ways = np.sin(t * r.uniform(0.004, 0.06, 14) + r.uniform(0, 6, 14)) * np.linspace(1, 0.4, 14)
    return np.clip(0.5 + 0.1 * ways @ r.normal(size=(14, 130)) / 2 + r.normal(scale=0.004, size=(minutes, 130)), 0, 1).astype("<f4")


def _keep(folder, state, end: float = NOW):
    """The minutes of his record; the last one ends at `end`."""
    with sqlite3.connect(folder / "felt_record.db") as c:
        c.execute("DROP TABLE IF EXISTS record")
        c.execute("CREATE TABLE record(minute REAL PRIMARY KEY, felt BLOB)")
        c.executemany("INSERT INTO record VALUES (?, ?)", [(end - 60.0 * (len(state) - i), s.tobytes()) for i, s in enumerate(state)])


def _he_stands(now: np.ndarray):
    """The six slots his lower layers write, as they write them."""
    root, edges = reg.resolve_shm_root(), np.cumsum([0, *PARTS.values()])
    root.mkdir(parents=True, exist_ok=True)
    for slot, a, b in zip((reg.INNER_BODY_5D, reg.INNER_MIND_15D, reg.INNER_SPIRIT_45D, reg.OUTER_BODY_5D, reg.OUTER_MIND_15D, reg.OUTER_SPIRIT_45D), edges, edges[1:]):
        reg.StateRegistryWriter(slot, root).write(np.asarray(now[a:b], np.float32))


def _paint(folder, style: str = "flow_field") -> np.ndarray:
    made = asyncio.run(ArtGenerateHelper(output_dir=str(folder / "studio_exports")).execute({"style": style}))
    assert made["success"], made["error"]
    return np.asarray(Image.open(made["file_path"]).convert("RGB"), float)


def _stands() -> tuple:
    return asyncio.run(his_ways.where_he_stands())


@pytest.fixture
def clock(monkeypatch):
    """The hour is ours, and he need not wait between his looks."""
    at = [NOW]
    monkeypatch.setattr(time, "time", lambda: at[0])
    monkeypatch.setattr(his_ways, "LOOK_S", 0.0)
    return at


STYLES = ("flow_field", "l_system", "fractal", "cellular", "geometric", "noise_landscape")
in_every_style = pytest.mark.parametrize("style", STYLES)


@in_every_style
def test_the_same_moment_painted_at_another_hour_is_the_same_picture(titan_data_dir, clock, style):
    life = _life(2000)
    _keep(titan_data_dir, life)
    _he_stands(life[700])
    first = _paint(titan_data_dir, style)
    clock[0] += 47.0
    assert np.array_equal(first, _paint(titan_data_dir, style)), "nothing in a picture comes from the clock"


@in_every_style
def test_another_state_is_another_picture_to_his_eye(titan_data_dir, clock, style):
    from titan_hcl.logic.spatial_perception import SpatialPerception
    life = _life(2000)
    _keep(titan_data_dir, life)
    low, high = life[np.argmin(life[:, :5].mean(1))], life[np.argmax(life[:, :5].mean(1))]
    seen = []
    for moment in (low, low + np.float32(1e-6), high):
        _he_stands(moment)
        seen.append(SpatialPerception().perceive(_paint(titan_data_dir, style))["whole"])
    details, state = (np.abs(np.subtract(seen[0], other)).mean() for other in seen[1:])
    assert state > 0.02 and state > 2 * details, f"another state {state:.3f}, only other details {details:.3f}"


@in_every_style
def test_two_works_of_nearly_the_same_moment_differ_in_their_details(titan_data_dir, clock, style):
    life = _life(2000)
    _keep(titan_data_dir, life)
    _he_stands(life[700])
    first = _paint(titan_data_dir, style)
    _he_stands(life[700] + np.float32(1e-6))
    assert not np.array_equal(first, _paint(titan_data_dir, style))


@in_every_style
def test_every_picture_shows_its_ground_and_what_stands_on_it(style):
    """A picture of one colour says nothing: five of the twelve levers are colours. Over many states, not one lucky
    one.
    """
    from titan_hcl.expressive import his_brush
    chance, empty = np.random.default_rng(5), 0
    for n in range(24):
        levers = chance.random(12)
        picture = np.asarray(his_brush.paint(style, levers, n), float)
        ground = his_brush._colours(dict(zip(his_brush.LEVERS, levers)))[0]
        empty += not 0.01 < (np.abs(picture - np.array(ground)).max(2) > 40).mean() < 0.99
    assert empty <= 1


def test_his_ways_are_learned_once_and_kept(titan_data_dir, clock):
    life = _life(2000)
    _he_stands(life[700])
    _keep(titan_data_dir, life)
    _stands()
    first = sorted((titan_data_dir / "his_ways").glob("*"))
    assert len(first) == 1 and first[0].suffix == ".npz"
    before = dict(np.load(first[0]))
    clock[0] += 86400
    _keep(titan_data_dir, _life(3000, seed=9), clock[0])
    _stands()
    assert sorted((titan_data_dir / "his_ways").glob("*")) == first and np.array_equal(before["ways"], np.load(first[0])["ways"])


def test_a_newborn_paints_from_the_little_he_has(titan_data_dir, clock, caplog):
    life = _life(2000)
    stand, details = _stands()
    assert (stand == 0.5).all() and details == b"" and "not of his state: 0 looks" in caplog.text
    _keep(titan_data_dir, life[:8])
    _he_stands(life[700])
    stand, details = _stands()
    assert len(stand) == 12 and np.isfinite(stand).all() and stand.std() > 0 and len(details) == his_ways.LOOKS * 130 * 4
    assert not (titan_data_dir / "his_ways").exists(), "a few minutes are not a life: nothing is kept yet"


def test_where_he_stands_is_told_against_his_last_three_days(titan_data_dir, clock):
    life = _life(6000)
    _keep(titan_data_dir, life)
    _he_stands(life[0])
    _stands()
    known = dict(np.load(next((titan_data_dir / "his_ways").glob("*.npz"))))
    for far, expected in ((50, 1.0), (-50, 0.0)):
        _he_stands(known["middle"] + far * known["swing"] * known["ways"][0])
        assert _stands()[0][0] == expected


def test_a_style_nobody_knows_becomes_one_of_his(titan_data_dir, clock):
    _keep(titan_data_dir, _life(2000))
    _he_stands(_life(2000)[700])
    made = asyncio.run(ArtGenerateHelper(output_dir=str(titan_data_dir / "studio_exports")).execute({"style": "abstract"}))
    assert made["success"] and made["art_style"] in STYLES
