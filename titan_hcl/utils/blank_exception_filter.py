"""Make it impossible to log an exception that renders as nothing."""
from __future__ import annotations

import logging

# What to render instead of "". Includes the type name (the only information
# such an exception actually carries) and says why the message is absent, so a
# reader does not mistake it for a truncation bug.
_NO_MESSAGE_SUFFIX = "(no message)"


def describe_exception(exc: BaseException) -> str:
    """Render `exc` so it is never empty. Public — safe to use at a call site."""
    text = str(exc)
    if text:
        return f"{type(exc).__name__}: {text}"
    return f"{type(exc).__name__} {_NO_MESSAGE_SUFFIX}"


def _substitute(arg):
    """Replace only blank-rendering exceptions; pass everything else through."""
    if isinstance(arg, BaseException) and not str(arg):
        return describe_exception(arg)
    return arg


class BlankExceptionFilter(logging.Filter):
    """Rewrite log args so no exception can render as an empty string."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        args = record.args
        if not args:
            return True
        try:
            if isinstance(args, tuple):
                if any(isinstance(a, BaseException) and not str(a) for a in args):
                    record.args = tuple(_substitute(a) for a in args)
            elif isinstance(args, dict):
                if any(isinstance(v, BaseException) and not str(v) for v in args.values()):
                    record.args = {k: _substitute(v) for k, v in args.items()}
            elif isinstance(args, BaseException) and not str(args):
                # logging collapses a 1-tuple to the bare value.
                record.args = (describe_exception(args),)
        except Exception:  # noqa: BLE001
            # A logging filter must NEVER break the emitting call. If anything
            # here misbehaves, let the original record through unchanged.
            return True
        return True


def install(logger: logging.Logger | None = None) -> BlankExceptionFilter:
    """Install on every HANDLER of `logger` (root by default). Idempotent."""
    target = logger if logger is not None else logging.getLogger()
    installed: BlankExceptionFilter | None = None
    for handler in target.handlers:
        existing = next(
            (f for f in handler.filters if isinstance(f, BlankExceptionFilter)),
            None,
        )
        if existing is not None:
            installed = existing
            continue
        f = BlankExceptionFilter()
        handler.addFilter(f)
        installed = f
    return installed if installed is not None else BlankExceptionFilter()
