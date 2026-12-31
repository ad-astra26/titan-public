"""How a picture follows his state, in each of his styles., richer pictures."""
from __future__ import annotations

import colorsys

import numpy as np
from PIL import Image, ImageDraw

LEVERS = ("ground", "line", "second", "colour", "light", "crowd", "stride", "grain", "bend", "order", "mirror", "turn")
SWIRLS = 4
SIDE = 1024         # drawn twice as large as shown: soft lines


def _colours(p: dict) -> tuple:
    def rgb(hue, strong, light):        # 0.8: the lowest and the highest are not both red
        return tuple(int(255 * v) for v in colorsys.hsv_to_rgb(0.8 * hue, strong, light))
    return rgb(p["ground"], 0.7, 0.05 + 0.35 * p["light"]), *(rgb(p[k], 0.25 + 0.75 * p["colour"], 0.9) for k in ("line", "second"))


def _field(p: dict, much: np.ndarray, other: np.ndarray) -> Image.Image:
    """A picture without lines: how much stands out of the ground in each place, and how much of that in the second
    colour.
    """
    ground, line, second = (np.array(c, float) for c in _colours(p))
    much, other = (v * (1 - p["mirror"] / 2) + v[:, ::-1] * p["mirror"] / 2 for v in (np.clip(much, 0, 1), np.clip(other, 0, 1)))
    much, other = (0.5 + 0.5 * np.tanh(5 * (v - 0.5)) for v in (much, other))       # places of one colour with soft edges: mixed ones he cannot tell apart
    return Image.fromarray((ground + (line + (second - line) * other[..., None] - ground) * much[..., None]).astype(np.uint8))


def _places(side: int) -> tuple:
    y, x = np.mgrid[-1:1:side * 1j, -1:1:side * 1j]
    return x, y


def flow_field(p: dict, chance: np.random.Generator) -> Image.Image:
    ground, *colours = _colours(p)
    size, scale = 256, SIDE / 256                           # thought in 256 steps
    img = Image.new("RGB", (SIDE, SIDE), ground)
    pen, many = ImageDraw.Draw(img), int(150 + 1100 * p["crowd"])
    at, phase = chance.uniform(0, size, (many, 2)), chance.uniform(0, 2 * np.pi, 2)
    fine, first, mirrored = 0.008 + 0.07 * p["grain"], chance.random(many) < 0.65, chance.random(many) < p["mirror"]
    eyes, turns = chance.uniform(0, size, (SWIRLS, 2)), chance.choice([-1.0, 1.0], SWIRLS)
    track = [at]
    for _ in range(36):
        way = np.sin(at[:, 0] * fine + phase[0]) * np.cos(at[:, 1] * fine + phase[1]) * np.pi * 3 * p["bend"] + np.pi * p["turn"]
        for (x, y), spin in zip(eyes, turns):
            dx, dy = at[:, 0] - x, at[:, 1] - y
            way = way + spin * 2.5 * p["bend"] * np.arctan2(dy, dx) * (4000.0 / (dx ** 2 + dy ** 2 + 4000.0))
        way = way + chance.normal(size=many) * (1 - p["order"]) * 1.6
        at = at + np.stack([np.cos(way), np.sin(way)], 1) * (0.6 + 4.5 * p["stride"])
        track.append(at)
    for line, one, twice in zip(np.stack(track, 1) * scale, first, mirrored):
        for path in ([line, np.stack([SIDE - line[:, 0], line[:, 1]], 1)] if twice else [line]):
            pen.line([tuple(v) for v in path], fill=colours[0 if one else 1], width=round(scale), joint="curve")
    return img


def l_system(p: dict, chance: np.random.Generator) -> Image.Image:
    """A tree: crowd = how often it forks, bend = how wide, stride = how tall, grain = how many twigs at a fork, turn
    = where the wind comes from.
    """
    ground, line, second = _colours(p)
    img = Image.new("RGB", (SIDE, SIDE), ground)
    pen, deep = ImageDraw.Draw(img), 5 + round(4 * p["crowd"])
    ends = [(SIDE / 2, SIDE * 0.97, -90.0, SIDE * (0.13 + 0.14 * p["stride"]), False)]
    for level in range(deep):
        grown = []
        for x, y, angle, long, twice in ends:
            x2, y2 = x + np.cos(np.radians(angle)) * long, y + np.sin(np.radians(angle)) * long
            colour, wide = line if level < deep - 2 else second, max(2, round((deep - level) * 3.5))
            for a, b in ((x, x2), (SIDE - x, SIDE - x2)) if twice else ((x, x2),):
                pen.line([(a, y), (b, y2)], fill=colour, width=wide)
            twigs = 2 + (chance.random() < p["grain"])
            for k in range(twigs):
                aside = (k / (twigs - 1) * 2 - 1) * (10 + 45 * p["bend"]) + (p["turn"] - 0.5) * 30 + chance.normal() * 22 * (1 - p["order"])
                # A whole bough has its image on the other side of the trunk, or none of it: no twig hangs in the air
                grown.append((x2, y2, angle + aside, long * (0.8 - 0.12 * chance.random() * (1 - p["order"])), twice or (level == 0 and chance.random() < p["mirror"])))
        ends = grown
    return img


def fractal(p: dict, chance: np.random.Generator) -> Image.Image:
    """A Julia set from the edge of the great set, where the forms are richest: bend = where on the edge, crowd = how
    close to it.
    """
    x, y = _places(384)
    wave = chance.uniform(0, 2 * np.pi, 4)
    x, y = (x + 0.12 * (1 - p["order"]) * np.sin(5 * y + wave[0]) * np.cos(7 * x + wave[1]), y + 0.12 * (1 - p["order"]) * np.sin(6 * x + wave[2]) * np.cos(4 * y + wave[3]))
    z = (x + 1j * y) * np.exp(1j * np.pi * p["turn"]) * (1.75 - 0.75 * p["stride"])
    at = 2 * np.pi * (0.06 + 0.44 * p["bend"])
    c = (0.5 * np.exp(1j * at) - 0.25 * np.exp(2j * at)) * (1.12 - 0.11 * p["crowd"])
    when, inside = np.full(z.shape, 90.0), np.ones(z.shape, bool)
    for n in range(90):
        z[inside] = z[inside] ** 2 + c
        left = inside & (np.abs(z) > 8)
        when[left] = n + 1 - np.log2(np.log(np.abs(z[left])) / np.log(8))
        inside &= ~left
    far = np.sqrt(np.maximum(when - 3.5, 0))                # far outside is always ground
    ring = 0.5 - 0.5 * np.cos(far * (1.0 + 4 * p["grain"]))
    return _field(p, np.where(inside, 1.0, ring), np.where(inside, 1.0, np.clip(when / 24, 0, 1)))


def cellular(p: dict, chance: np.random.Generator) -> Image.Image:
    """Colonies that grow: crowd = how many, stride = how long, grain = how small the cells are, bend = how easily
    one stays, turn = where they drift.
    """
    side, colonies = int(72 + 120 * p["grain"]), int(3 + 40 * p["crowd"])
    alive = np.zeros((side, side), bool)
    for a, b in chance.integers(0, side, (colonies, 2)):
        rows, cols = np.ogrid[:7, :7]
        alive[(a + rows) % side, (b + cols) % side] |= chance.random((7, 7)) < 0.5
    stay = [{2, 3}, {2, 3, 4}, {2, 3, 4, 5}, {1, 2, 3, 4}][min(3, int(4 * p["bend"]))]
    lived, last, long, drift = np.zeros((side, side)), np.zeros((side, side)), int(side * (0.08 + 0.3 * p["stride"])), np.zeros(2)
    for n in range(1, long + 1):
        near = sum(np.roll(alive.astype(np.int8), (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0))
        alive = (~alive & (near == 3)) | (alive & np.isin(near, list(stay)))
        alive ^= chance.random((side, side)) < 0.002 * (1 - p["order"])
        before, drift = np.round(drift), drift + 0.4 * np.array([np.sin(2 * np.pi * p["turn"]), np.cos(2 * np.pi * p["turn"])])
        alive = np.roll(alive, tuple((np.round(drift) - before).astype(int)), (0, 1))
        lived += alive
        last[alive] = n / long
    return _field(p, np.sqrt(lived / max(lived.max(), 1)) * (lived > 0), np.where(alive, 1.0, last * 0.6)).resize((SIDE, SIDE), Image.NEAREST)


def geometric(p: dict, chance: np.random.Generator) -> Image.Image:
    """Forms within forms: crowd = how many, bend = how many corners, grain = how much they are stars, turn = how
    each is turned against the next.
    """
    ground, line, second = _colours(p)
    img = Image.new("RGB", (SIDE, SIDE), ground)
    pen, many, corners = ImageDraw.Draw(img), int(5 + 27 * p["crowd"]), round(3 + 9 * p["bend"])
    for n in range(many):
        far = SIDE * 0.49 * (0.08 + 0.92 * (n + 1) / many)
        x, y = SIDE / 2 + chance.normal(size=2) * SIDE * 0.05 * (1 - p["order"])
        angle = np.arange(2 * corners + 1) * np.pi / corners + n * np.pi / corners * p["turn"] + chance.normal() * 0.25 * (1 - p["order"])
        out = far * np.where(np.arange(2 * corners + 1) % 2, np.cos(np.pi / corners) * (1 - 0.6 * p["grain"]), 1.0)
        px, py = x + np.cos(angle) * out, y + np.sin(angle) * out
        colour, wide = (line if n % 3 else second), round(2 + 12 * p["stride"])
        for path in ([px, SIDE - px] if chance.random() < p["mirror"] else [px]):
            pen.line(list(zip(path, py)), fill=colour, width=wide, joint="curve")
        round_, part = far * 0.618, colour if n % 2 else line
        pen.ellipse([x - round_, y - round_, x + round_, y + round_], outline=part, width=max(2, wide // 2))
    return img


def noise_landscape(p: dict, chance: np.random.Generator) -> Image.Image:
    """Hills and clouds: grain = how fine, turn and stride = which way and how far they are drawn out, bend = ridges,
    crowd = the lines of equal height.
    """
    x, y = _places(512)

    def hills(fine):
        high, all_ = 0.0, 0.0
        for octave in range(5):
            weight = (0.3 + 0.4 * (1 - p["order"])) ** octave
            for _ in range(5):
                way = np.pi * p["turn"] + chance.normal() * (1.3 - 1.1 * p["stride"])
                high = high + weight * np.sin((x * np.cos(way) + y * np.sin(way)) * fine * 2 ** octave * chance.uniform(0.6, 1.4) + chance.uniform(0, 2 * np.pi))
            all_ += weight * 2.2
        return np.clip(0.5 + high / all_ / 2, 0, 1)
    high = hills(2.5 + 14 * p["grain"])
    high = high * (1 - p["bend"]) + (1 - np.abs(2 * high - 1)) ** 2 * p["bend"]
    lines = 0.5 + 0.5 * np.cos(2 * np.pi * high * (1 + 9 * p["crowd"]))
    return _field(p, high * 0.4 + lines * 0.6, high)


STYLES = {"flow_field": flow_field, "l_system": l_system, "fractal": fractal, "cellular": cellular, "geometric": geometric, "noise_landscape": noise_landscape}


def paint(style: str, levers, seed: int) -> Image.Image:
    p = dict(zip(LEVERS, (float(v) for v in levers), strict=True))
    return STYLES[style](p, np.random.default_rng(seed)).resize((SIDE // 2, SIDE // 2), Image.LANCZOS)
