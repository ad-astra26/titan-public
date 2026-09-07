"""titan_hcl/core/module_error_handler.py — decorator."""
from __future__ import annotations

import functools
import inspect
import logging
from typing import Any, Callable, Optional

from ..bus import publish_module_error
from ..errors import ModuleError, ModuleErrorCode, Severity

logger = logging.getLogger(__name__)


def _resolve_sender(
    fn: Callable[..., Any],
    args: tuple,
    kwargs: dict,
    sender_arg: str,
) -> Optional[Any]:
    """Find the sender object in the wrapped fn's call arguments."""
    if sender_arg in kwargs:
        return kwargs[sender_arg]
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    params = list(sig.parameters)
    if sender_arg in params:
        idx = params.index(sender_arg)
        if idx < len(args):
            return args[idx]
    return None


def with_error_envelope(
    *,
    module_name: str,
    subsystem: str,
    severity: Severity = Severity.ERROR,
    error_code: str | ModuleErrorCode = ModuleErrorCode.UNCAUGHT_EXCEPTION,
    sender_arg: str = "send_queue",
    suggested_remediation: Optional[str] = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Wrap a worker entry-fn or helper so its exceptions surface a typed ModuleError envelope on the bus before re-
    raising.
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*args: Any, **kwargs: Any) -> Any:
                try:
                    return await fn(*args, **kwargs)
                except Exception as exc:
                    _publish_envelope_safely(
                        fn=fn,
                        args=args,
                        kwargs=kwargs,
                        exc=exc,
                        module_name=module_name,
                        subsystem=subsystem,
                        severity=severity,
                        error_code=error_code,
                        sender_arg=sender_arg,
                        suggested_remediation=suggested_remediation,
                    )
                    raise
            return awrapper

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                _publish_envelope_safely(
                    fn=fn,
                    args=args,
                    kwargs=kwargs,
                    exc=exc,
                    module_name=module_name,
                    subsystem=subsystem,
                    severity=severity,
                    error_code=error_code,
                    sender_arg=sender_arg,
                    suggested_remediation=suggested_remediation,
                )
                raise

        return wrapper

    return decorator


def _publish_envelope_safely(
    *,
    fn: Callable[..., Any],
    args: tuple,
    kwargs: dict,
    exc: BaseException,
    module_name: str,
    subsystem: str,
    severity: Severity,
    error_code: str | ModuleErrorCode,
    sender_arg: str,
    suggested_remediation: Optional[str],
) -> None:
    """Build + publish the envelope. Never raises — any failure inside the envelope-publish path is swallowed and
    logged so the original exception propagates unimpeded.
    """
    try:
        sender = _resolve_sender(fn, args, kwargs, sender_arg)
        if sender is None:
            # No sender available — supervision watcher (titan_hcl) will
            # catch the propagating exception and emit MODULE_CRASHED
            # with FATAL UNCAUGHT_EXCEPTION per Nothing to do.
            return
        err = ModuleError.from_exception(
            exc,
            module_name=module_name,
            subsystem=subsystem,
            error_code=error_code,
            severity=severity,
            suggested_remediation=suggested_remediation,
        )
        publish_module_error(sender, err)
    except Exception as inner:
        # Double-fault: never let envelope-publish-failure mask the real exception.
        try:
            logger.error(
                "[with_error_envelope] envelope-publish failed for "
                "module=%s subsystem=%s code=%r: %s",
                module_name, subsystem, error_code, inner,
            )
        except Exception:
            pass  # logger broken — give up, propagate original exception
