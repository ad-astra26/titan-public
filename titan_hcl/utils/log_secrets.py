"""Keep keys, tokens and passwords out of the log."""
from __future__ import annotations

import logging
import re

_SECRETS = (
    # a secret as part of an address: ?api-key=…  &token=…
    (re.compile(r"([?&](?:api[-_]?key|key|(?:access[-_]?|auth[-_]?)?token|secret|password|signature)=)[^&\s\"'<>)\]]+", re.I), r"\1***"),
    (re.compile(r"(/bot\d+:)[\w-]+"), r"\1***"),
    (re.compile(r"(://)[^/\s:@\"']+:[^/\s@\"']+@"), r"\1***@"),
)


def mask(line: str) -> str:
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
    for handler in logging.getLogger().handlers:
        if not isinstance(handler.formatter, MaskingFormatter):
            handler.setFormatter(MaskingFormatter(handler.formatter or logging.Formatter()))
