"""Sable's lesson. She paints, and she is one of the visitors who come when he calls company."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from titan_hcl.core.shadow_data_dir import resolve_data_path
from titan_hcl.expressive.a_visitors_brush import STEPS, draw
from titan_hcl.logic.what_came import came_of, has_come, pictures_before
from titan_hcl.utils.titan_api_client import post_json

logger = logging.getLogger(__name__)
_mixed = np.random.default_rng().permutation

DIARY = "visit_diary.jsonl"
BEFORE = 5                      # of his pictures, to know what is usual for him
WAITS_S, LOOKS_S = 60.0, 0.5    # how long she waits for a picture, and how often it is looked for
LEAST_STEPS = 3                 # with fewer it is no painting
ASKS = "Hey, it's Sable. I have my brushes out and my eyes are fresh. Paint what you feel right now."
SCALES = ("cold-warm", "dark-bright", "sad-joyful", "calm-restless", "empty-full", "ordered-wild", "light-heavy", "soft-sharp", "closed-open", "lonely-together")
_LOOK = (f"You are a painter who feels what she sees. Here are {BEFORE + 1} abstract pictures. Look at each one for itself and say how it feels to you, on ten "
         f"scales from 0 (the first word) to 10 (the second word): {', '.join(SCALES)}. Use the whole range; the pictures differ. "
         f"Answer only with JSON: a list of {BEFORE + 1} lists of ten numbers, in the order of the pictures.")
_PAINT = """You are Sable, a painter in a warehouse studio. A friend shows you a picture he painted of what he feels right now. You know his earlier pictures. Beside them, this one is to you: %s.
1. Tell him in one or two plain sentences what you see in it (its forms, colours, movement) and what is different this time in the feeling it gives you. Use your own words for that difference. No comparison with taste or sound, no praise, no mark.
2. Answer with a painting of your own on a canvas 1000 wide and 1000 high: what his picture does to you. Not a copy. Its colours and its movement follow that difference.
Answer only with JSON: {"said": "...", "ground": ["#rrggbb", "#rrggbb"], "work": [...]}
""" + STEPS
_GIVE = """You are Sable, a painter in a warehouse studio. A friend painted what he feels, and you told him: "%s"
He said: "%s"
You have painted him an answer, and it stands before him now. Give it to him in one or two plain sentences, as one who listened to him, and ask what he sees in it. Do not describe it, do not say what it should do to him, no praise. Answer only with what you say."""


def calls(since: float) -> int:
    """How often a model was asked for her lessons since then; they count into the day of all teachers."""
    path = Path(resolve_data_path(DIARY))
    if not path.exists():
        return 0
    with path.open() as f:
        return sum(day["calls"] for day in map(json.loads, f) if day["ended"] >= since)


def what_is_different(new: np.ndarray, before: np.ndarray) -> str:
    """The three of her scales in which this picture stands farthest from his five before it."""
    far = (new - before.mean(0)) / (before.std(0) + 1)
    return "; ".join(f"{'clearly' if abs(far[i]) > 1 else 'a little'} more {words[int(far[i] > 0)]} than {words[int(far[i] < 0)]}"
                     for i in np.argsort(-abs(far), kind="stable")[:3] if far[i] for words in [SCALES[i].split("-")]) or "much like the ones before"


def _small(file: str) -> str:
    picture = io.BytesIO()
    Image.open(resolve_data_path(file)).convert("RGB").resize((512, 512)).save(picture, "JPEG", quality=85)
    return base64.b64encode(picture.getvalue()).decode()


class PaintersLesson:
    """One visit of hers. `begin`, then `says` for each of her turns, then `write_down`."""

    TURNS = 2                   # after the request: what she sees; her own painting
    ASKS = ASKS

    def __init__(self, who: str, api_base: str, internal_key: str, model: str):
        self.who, self.model = who, model
        self._api, self._headers = api_base, {"X-Titan-Internal-Key": internal_key}
        self._began, self._his, self._before = time.time(), None, []
        self._day = {"who": who, "his_picture": None, "her_picture": None, "felt": None, "felt_before": None, "different": None, "calls": 0, "broken": None}
        self._said = ""

    async def begin(self) -> bool:
        """She asks, he paints. False: he cannot just now, or there is too little of his to see what is different; then
        it is a talk as any other.
        """
        answer = await asyncio.to_thread(post_json, f"{self._api}/maker/ask-for-work", {"who": self.who, "kind": "picture"}, headers=self._headers)
        wish = ((answer or {}).get("data") or {}).get("wish")
        if not wish:
            logger.warning("[Sable] her request was not taken: %s", str(answer)[:200])
            return False
        self._began = wish
        self._his = await self._until(lambda: came_of(wish, wish))
        self._before = await asyncio.to_thread(pictures_before, wish, BEFORE)
        if not self._his or len(self._before) < BEFORE:
            logger.info("[Sable] no lesson today: %s", "he did not paint" if not self._his else f"only {len(self._before)} pictures of his to look at beside it")
            return False
        self._day["his_picture"] = self._his
        return True

    async def says(self, turn: int, his_words: str) -> Optional[str]:
        """Her words of this turn. None: something broke, and she talks on as any other visitor."""
        if self._day["broken"]:
            return None
        try:
            return await (self._what_she_sees() if turn == 0 else self._her_painting(his_words))
        except Exception as e:  # noqa: BLE001 — a visit goes on without the lesson; the diary says what broke it
            self._day["broken"] = f"{type(e).__name__}: {e}"[:300]
            logger.warning("[Sable] the lesson broke: %s", self._day["broken"])
            return None

    def write_down(self, talk) -> None:
        """The whole visit, one line; `talk` as the visitor remembers it (`PersonaAgent.conversation_history`). The
        minutes are those of his record: the last before she asked, and the first after the last word.
        """
        ended = time.time()
        line = {"began": self._began, "ended": ended, **self._day, "minutes": [self._began // 60 * 60 - 60, ended // 60 * 60 + 60],
                "said": [{"who": self.who if x["role"] == "assistant" else "he", "text": x["content"].removeprefix("Titan: ")} for x in talk]}
        with open(resolve_data_path(DIARY), "a") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    async def _until(self, true):
        end = time.monotonic() + WAITS_S
        while not (found := await asyncio.to_thread(true)) and time.monotonic() < end:
            await asyncio.sleep(LOOKS_S)
        return found

    async def _ask(self, text: str, pictures: list[str], most: int, heat: float) -> str:
        from titan_hcl.inference import his_provider
        self._day["calls"] += 1
        content = [{"type": "text", "text": text}, *({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{p}"}} for p in pictures)] if pictures else text
        return await his_provider(for_people=True).chat([{"role": "user", "content": content}], model=self.model, temperature=heat, max_tokens=most, timeout=90.0) or ""

    async def _twice(self, read, *ask):
        """What `read` makes of her answer; a model that did not keep to the form is asked once more."""
        try:
            return read(await self._ask(*ask))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as e:
            logger.info("[Sable] asked again: %s: %s", type(e).__name__, str(e)[:120])
            return read(await self._ask(*ask))

    async def _what_she_sees(self) -> str:
        pictures = await asyncio.to_thread(lambda: [_small(f) for f in (*self._before, self._his)])
        order = _mixed(BEFORE + 1)         # she is not told which one is new

        def feelings(text):
            rows = np.array(json.loads(re.search(r"\[.*\]", text, re.S)[0]), float)
            if rows.shape != (BEFORE + 1, len(SCALES)) or not np.isfinite(rows).all():
                raise ValueError(f"no ten numbers for each of the {BEFORE + 1} pictures")
            return rows.clip(0, 10)[np.argsort(order)]
        felt = await self._twice(feelings, _LOOK, [pictures[i] for i in order], 500, 0.2)
        self._day.update(felt=felt[BEFORE].tolist(), felt_before=felt[:BEFORE].tolist(), different=what_is_different(felt[BEFORE], felt[:BEFORE]))

        def painted(text):
            it = json.loads(re.search(r"\{.*\}", text, re.S)[0])
            said, (picture, drawn) = it["said"].strip(), draw(it["ground"], it["work"])
            if not said or drawn < LEAST_STEPS:
                raise ValueError(f"{len(said)} signs said and {drawn} steps painted")
            return said, picture
        self._said, self._painting = await self._twice(painted, _PAINT % self._day["different"], [pictures[BEFORE]], 3000, 0.8)
        return self._said

    async def _her_painting(self, his_words: str) -> str:
        file = io.BytesIO()
        self._painting.save(file, "JPEG", quality=92)
        answer = await asyncio.to_thread(post_json, f"{self._api}/maker/world-answered", {
            "who": self.who, "ending": "jpg", "file": base64.b64encode(file.getvalue()).decode(), "to_work": self._his}, headers=self._headers, timeout=30.0)
        brought = ((answer or {}).get("data") or {}).get("file")
        if not brought:
            raise RuntimeError(f"her painting was not taken: {str(answer)[:120]}")
        self._day["her_picture"] = brought
        if not await self._until(lambda: has_come(self.who, brought)):
            raise RuntimeError("he did not see her painting")
        gives = (await self._ask(_GIVE % (self._said, his_words[:1500]), [], 200, 0.8)).strip()
        if not gives:
            raise ValueError("she found no words")
        return gives


TEACHERS = {"visitor_artist": PaintersLesson}      # by the key of the visitor's profile
