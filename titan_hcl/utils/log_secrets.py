"""Keep keys, tokens and passwords out of the log."""
from __future__ import annotations

import logging
import re
import tomllib
from pathlib import Path
from typing import Iterator

_SECRETS = (
    # a secret as part of an address: ?api-key=…  &token=…
    (re.compile(r"([?&](?:api[-_]?key|key|(?:access[-_]?|auth[-_]?)?token|secret|password|signature)=)[^&\s\"'<>)\]]+", re.I), r"\1***"),
    (re.compile(r"(/bot\d+:)[\w-]+"), r"\1***"),
    (re.compile(r"(://)[^/\s:@\"']+:[^/\s@\"']+@"), r"\1***@"),
)


_SHORTEST = 16     # shorter values are names and words
_his: list[re.Pattern] = []


def _values(settings: dict) -> Iterator[str]:
    """What must not be read in the log: each value as it is; of an address only the long parts with a digit, so that
    the server's name stays.
    """
    for value in settings.values():
        if isinstance(value, dict):
            yield from _values(value)
        elif isinstance(value, str) and "://" in value:
            yield from (part for part in re.findall(r"[\w-]+", value) if len(part) >= _SHORTEST and re.search(r"\d", part))
        elif isinstance(value, str) and len(value) >= _SHORTEST:
            yield value


def _learn_his_secrets() -> None:
    from titan_hcl.params import _SECRETS_PATH
    file = Path(_SECRETS_PATH)
    try:
        found = sorted(set(_values(tomllib.loads(file.read_text("utf-8")))), key=len, reverse=True) if file.exists() else []
    except (OSError, ValueError) as e:
        logging.getLogger(__name__).warning("the file of secrets cannot be read (%s): only the usual forms are masked in the log", type(e).__name__)
        return
    _his[:] = [re.compile("|".join(map(re.escape, found)))] if found else []


def mask(line: str) -> str:
    for what in _his:
        line = what.sub("***", line)
    for what, instead in _SECRETS:
        line = what.sub(instead, line)
    return line


class MaskingFormatter(logging.Formatter):
    """The handler's own formatter, its result masked."""

    def __init__(self, inner: logging.Formatter):
        super().__init__()
        self.inner = inner

    def format(self, record: logging.LogRecord) -> str:
        return mask(self.inner.format(record))


def install() -> None:
    """Mask what every handler of the root logger writes. Call after `logging.basicConfig`; calling it twice changes
    nothing.
    """
    _learn_his_secrets()
    for handler in logging.getLogger().handlers:
        if not isinstance(handler.formatter, MaskingFormatter):
            handler.setFormatter(MaskingFormatter(handler.formatter or logging.Formatter()))
