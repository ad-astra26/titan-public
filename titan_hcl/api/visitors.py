""""""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Optional

logger = logging.getLogger(__name__)

PER_DAY = 20            # messages of one visitor
ALL_PER_DAY = 200       # messages of all visitors together: each one is several model calls
LONGEST = 2000          # characters; the website's input field ends there too
RESETS_AT = "00:00 UTC"

_talking: set[str] = set()      # he answers these now; one message at a time


def _now() -> float:
    return time.time()


def _path() -> str:
    return os.path.join(os.environ.get("TITAN_DATA_DIR", "data"), "chat_visitors.json")


def _today() -> dict:
    """The day's count: {"day", "all", "of": {visitor's fingerprint: messages}}. Read from the file each time: a
    reload of the API forgets nothing.
    """
    day = time.strftime("%Y-%m-%d", time.gmtime(_now()))
    try:
        with open(_path(), encoding="utf-8") as f:
            count = json.load(f)
        if count["day"] == day:
            return count
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning("[Visitors] the day's count is unreadable, counting from 0: %s", e)
    return {"day": day, "all": 0, "of": {}}


def _keep(count: dict) -> None:
    path = _path()
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(count, f)
    os.replace(path + ".tmp", path)


def _who(claims: dict) -> str:
    return hashlib.sha256(str(claims.get("sub")).encode()).hexdigest()[:24]


def is_visitor(claims: Optional[dict], is_maker: bool) -> bool:
    return not is_maker and (claims or {}).get("iss") != "titan-internal"


def conversation_of(claims: Optional[dict], number: str) -> str:
    """The page chooses a conversation's number; whoever guesses or finds another's gets an empty one of his own."""
    if (claims or {}).get("iss") == "titan-internal":
        return number
    return "web_" + hashlib.sha256(f"{(claims or {}).get('sub')}|{number}".encode()).hexdigest()[:24]


def limit(claims: Optional[dict], is_maker: bool = False) -> dict:
    """What the website shows. `left` is None as long as nobody has logged in."""
    left = None
    if claims:
        count = _today()
        left = max(0, min(PER_DAY - count["of"].get(_who(claims), 0), ALL_PER_DAY - count["all"]))
    return {"per_day": PER_DAY, "left": left, "resets_at": RESETS_AT, "no_limit": bool(claims) and not is_visitor(claims, is_maker)}


def admit(claims: dict, message: str) -> Optional[tuple[int, str]]:
    """Count this message and let it in (None), or say why not. Every admitted one is ended with `done`."""
    who, count = _who(claims), _today()
    if len(message) > LONGEST:
        return 413, f"This message is too long: {LONGEST} characters at most."
    if who in _talking:
        return 429, "Titan is still answering your last message."
    if count["of"].get(who, 0) >= PER_DAY:
        return 429, f"You have used your {PER_DAY} messages of today. A new day starts at {RESETS_AT}."
    if count["all"] >= ALL_PER_DAY:
        return 429, f"Titan has talked with so many visitors today that he needs a rest. A new day starts at {RESETS_AT}."
    count["of"][who] = count["of"].get(who, 0) + 1
    count["all"] += 1
    _keep(count)
    _talking.add(who)
    return None


def done(claims: dict, answered: bool) -> None:
    """The turn is over. One he could not answer is given back."""
    who = _who(claims)
    _talking.discard(who)
    if answered:
        return
    count = _today()
    if count["of"].get(who, 0) > 0:
        count["of"][who] -= 1
        count["all"] -= 1
        _keep(count)
