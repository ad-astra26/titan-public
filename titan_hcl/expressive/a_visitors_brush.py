"""The brush of a visitor: a model writes what it would paint as a list of steps, and this draws them."""
from __future__ import annotations

import json
import logging
import re
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

logger = logging.getLogger(__name__)

SIZE, CANVAS = 1024, 1000.0     # points of the picture; the canvas as the model is told it
MOST_STEPS, MOST_PULLS, MOST_POINTS = 16, 200, 8
STEPS = """ground: the colours at the top and at the bottom. work: 6 to 14 steps, in the order you paint them, large and wide first, fine last, each one of
["pulls", x, y, wide, high, how many (5 to 200), direction in degrees, disorder 0 to 1, length, width of the brush, bend -1 to 1, ["#rrggbb", ...], strength]: many pulls of the brush over an area with its middle at x, y
["blot", x, y, wide, high, "#rrggbb", strength]: one soft area of colour
["line", [[x, y], ... 2 to 7 points], width, "#rrggbb", strength]: one long drawn pull
strength 0.1 to 1. Fill the canvas; use three to six colours that belong together."""


def _num(value, least: float, most: float) -> float:
    value = float(value)
    return least if value != value else min(most, max(least, value))


def _colour(text) -> np.ndarray:
    if not re.fullmatch("#[0-9a-fA-F]{6}", text):
        raise ValueError(f"no colour: {text!r:.40}")
    return np.array([int(text[i:i + 2], 16) for i in (1, 3, 5)], float)


def _pull(pen: ImageDraw.ImageDraw, points: np.ndarray, width: float, fill: tuple) -> None:
    """One pull: thin where the brush is set down and lifted."""
    press = np.sin(np.pi * np.linspace(.08, .92, len(points) - 1)) ** .5
    for (x1, y1), (x2, y2), p in zip(points, points[1:], press):
        w = max(1.0, width * p)
        pen.line([x1, y1, x2, y2], fill=fill, width=int(round(w)))
        pen.ellipse([x2 - w / 2, y2 - w / 2, x2 + w / 2, y2 + w / 2], fill=fill)


def _pulls(pen, step, chance, k: float, strength: float) -> float:
    x, y, wide, high = (_num(v, -300, 1600) for v in step[1:5])
    many, way, disorder = int(_num(step[5], 1, MOST_PULLS)), _num(step[6], -360, 360), _num(step[7], 0, 1)
    length, width, bend, colours = _num(step[8], 10, 900), _num(step[9], 1, 120), _num(step[10], -1, 1), [_colour(c) for c in step[11][:12]]
    for _ in range(many):
        middle = np.array([x + chance.normal() * wide / 3.2, y + chance.normal() * high / 3.2])
        turn = np.radians(way) + chance.normal() * disorder * 1.2 + bend * 2.2 * np.linspace(-.5, .5, 14)
        steps = length * chance.uniform(.6, 1.3) / 13 * np.stack([np.cos(turn), -np.sin(turn)], 1)
        colour = (colours[chance.integers(len(colours))] + chance.normal(0, 9)).clip(0, 255).astype(int)
        _pull(pen, (middle + np.cumsum(steps, 0) - steps.sum(0) / 2) * k, width * k * chance.uniform(.6, 1.2), (*colour, int(255 * strength * chance.uniform(.6, 1))))
    return .8


def _blot(pen, step, chance, k: float, strength: float) -> float:
    (x, y), (wide, high) = (_num(v, -500, 1600) * k for v in step[1:3]), (_num(v, 1, 1600) * k for v in step[3:5])
    pen.ellipse([x - wide / 2, y - high / 2, x + wide / 2, y + high / 2], fill=(*_colour(step[5]).astype(int), int(255 * strength)))
    return max(3.0, min(wide, high) * .12)


def _line(pen, step, chance, k: float, strength: float) -> float:
    """A smooth way through her points (Catmull-Rom)."""
    q = np.array([[_num(x, -200, 1200), _num(y, -200, 1200)] for x, y in step[1][:MOST_POINTS]]) * k
    if len(q) < 2:
        raise ValueError("a line needs two points")
    at = np.linspace(0, 1, 80) * (len(q) - 1)
    i = np.minimum(at.astype(int), len(q) - 2)
    f, p = (at - i)[:, None], np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
    points = .5 * (2 * p[i + 1] + (p[i + 2] - p[i]) * f + (2 * p[i] - 5 * p[i + 1] + 4 * p[i + 2] - p[i + 3]) * f ** 2
                   + (3 * p[i + 1] - p[i] - 3 * p[i + 2] + p[i + 3]) * f ** 3)
    _pull(pen, points, _num(step[2], 1, 150) * k, (*_colour(step[3]).astype(int), int(255 * strength)))
    return 1.0


_HOW = {"pulls": (_pulls, 13), "blot": (_blot, 7), "line": (_line, 5)}


def draw(ground: list, work: list) -> tuple[Image.Image, int]:
    """Her picture, and how many of her steps could be drawn. The same list gives the same picture."""
    top, bottom = (_colour(c) for c in ground[:2])
    chance, k = np.random.default_rng(zlib.crc32(json.dumps([ground, work]).encode())), SIZE / CANVAS
    down = np.linspace(0, 1, SIZE)[:, None, None]
    sheet = np.broadcast_to(top * (1 - down) + bottom * down, (SIZE, SIZE, 3)) + chance.normal(0, 3, (SIZE, SIZE, 1))
    picture, drawn = Image.fromarray(sheet.clip(0, 255).astype("uint8")), 0
    for step in work[:MOST_STEPS]:
        layer = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
        try:
            how, parts = _HOW[step[0]]
            if len(step) != parts:
                raise ValueError(f"{len(step)} parts instead of {parts}")
            soft = how(ImageDraw.Draw(layer), step, chance, k, _num(step[-1], .1, 1))
        except (KeyError, IndexError, TypeError, ValueError) as e:
            logger.info("[visitor's brush] a step was left out: %s: %s", type(e).__name__, str(e)[:120])
            continue
        layer = layer.filter(ImageFilter.GaussianBlur(soft))
        picture.paste(layer, (0, 0), layer)
        drawn += 1
    return picture, drawn
