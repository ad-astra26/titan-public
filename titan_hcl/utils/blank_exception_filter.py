"""Make it impossible to log an exception that renders as nothing.

**The defect this closes.** The codebase logs caught exceptions the obvious
way, in ~1,125 places::

    logger.warning("[presence_rollup] fold read failed (%s)", e)

If ``str(e)`` is empty — which is true for every exception raised with no
arguments, and for several stdlib/3rd-party errors — that renders as::

    [presence_rollup] fold read failed ()

A failure that prints nothing is indistinguishable from no failure at all. It
survives every log search, every grep, every dashboard. On T1 2026-08-16 five
separate synthesis subsystems were failing simultaneously and *all five* were
invisible this way::

    [ConsolidationPass] population groundedness recompute failed:
    [presence_rollup] fold read failed ()
    [autobiography_seal] recall snapshot read failed ()
    [synthesis_worker] fork_gc sweep crashed:
    [oracle_snapshot] build_payload failed

**Why a filter and not 1,125 edits.** Editing every call site is a change
whose blast radius is the whole codebase, and it fixes only the sites that
exist today — the 1,126th would reintroduce the defect. A logging filter
changes the *shape*: a blank exception can no longer reach a formatter, at any
call site, now or later. `swallow_warn` already gets this right
(``f"{type(exc).__name__}: {exc}"``); this extends the same guarantee to plain
`logger.*` calls that do not route through it.

Deliberately conservative: it touches ONLY arguments that are exceptions whose
``str()`` is empty. Every other argument — including exceptions that do have a
message — is passed through untouched, so no existing log line changes.
"""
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
    """Rewrite log args so no exception can render as an empty string.

    Installed on the root logger, so it applies to every module's logger.
    Returns True always — this filter never drops a record; it only makes one
    legible.
    """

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
    """Install on every HANDLER of `logger` (root by default). Idempotent.

    ⚠️ On the HANDLERS, deliberately — not on the logger.

    A filter attached to a *logger* runs only for records logged directly on
    that logger. Records propagated up from child loggers bypass ancestor
    logger-filters entirely and are matched only against each *handler's*
    filters (`Logger.callHandlers`). Every real call site uses a child logger
    (`logging.getLogger("titan.synthesis...")`), so attaching to the root
    logger looks right, passes a naive test, and silently does nothing in
    production. Guarded by `test_child_logger_records_are_fixed`.
    """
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
