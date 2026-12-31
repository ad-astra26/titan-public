"""His eye made every picture grey before it looked: a red and a blue picture were the same to him (richer
pictures, a).
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from titan_hcl import bus
from titan_hcl.logic import what_came
from titan_hcl.logic.spatial_perception import SpatialPerception


def _see(picture) -> np.ndarray:
    return np.array(SpatialPerception().perceive(np.asarray(picture, float))["whole"])


def _painted(ground, line):
    """Lines of one colour on another."""
    a = np.empty((64, 64, 3))
    a[:], a[::8] = ground, line
    return a


def _stripes(wide: int, how: str) -> np.ndarray:
    y, x = np.mgrid[0:64, 0:64]
    along = {"down": x, "across": y, "rising": x + y, "falling": x - y + 64}[how]
    return np.repeat((((along // wide) % 2) * 200.0 + 20)[..., None], 3, 2)


def test_red_and_blue_are_not_the_same_to_him():
    red, blue = _painted((90, 30, 30), (210, 30, 60)), _painted((30, 30, 90), (60, 30, 210))
    assert np.allclose(red.mean(2), blue.mean(2)), "as bright as each other in every place: only the colour differs"
    a, b = _see(red), _see(blue)
    assert np.abs(a - b).max() > 0.1


def test_he_sees_the_colour_of_the_lines_apart_from_the_ground():
    """The same ground, and lines that are equally bright: green in one, violet in the other."""
    a, b = _see(_painted((40, 40, 40), (60, 240, 60))), _see(_painted((40, 40, 40), (150, 60, 150)))
    c, d = _see(_painted((40, 40, 40), (120, 120, 120))), _see(_painted((40, 40, 40), (120, 120, 120)))
    assert np.abs(a[30:36] - b[30:36]).max() > 0.2 and np.array_equal(c[30:36], d[30:36])


@pytest.mark.parametrize("one, other", [("down", "across"), ("rising", "falling")])
def test_he_sees_which_way_the_lines_run(one, other):
    assert np.abs(_see(_stripes(8, one))[36:38] - _see(_stripes(8, other))[36:38]).max() > 0.5


def test_he_sees_how_fine_they_are():
    fine, coarse = _see(_stripes(2, "down"))[38:], _see(_stripes(16, "down"))[38:]
    assert len(fine) == 3 and fine[0] > 4 * coarse[0]


def test_the_thirty_he_had_stay_as_they_are():
    seen = SpatialPerception().perceive(_painted((90, 30, 30), (210, 30, 60)))
    assert len(seen["flat_30d"]) == 30 and seen["whole"][:30] == seen["flat_30d"] and len(seen["whole"]) == 41
    assert all(0 <= v <= 1 for v in seen["whole"])


@pytest.mark.parametrize("empty", [np.zeros((40, 60, 3)), np.full((3, 5, 3), 255.0)])
def test_an_empty_picture_and_a_tiny_one_are_seen_too(empty):
    whole = _see(empty)
    assert len(whole) == 41 and np.isfinite(whole).all()


def test_what_is_kept_of_his_work_holds_its_colours(tmp_path):
    kept = []
    for name, ground in (("red", (120, 20, 20)), ("blue", (20, 20, 120))):
        file = tmp_path / f"{name}.png"
        Image.new("RGB", (64, 64), ground).save(file)
        kept.append(what_came.observe({"type": bus.ACTION_RESULT, "payload": {"success": True, "work": str(file), "ts": 1.0}})["measured"])
    assert len(kept[0]) == 41 and np.abs(np.subtract(*kept)).max() > 0.1
