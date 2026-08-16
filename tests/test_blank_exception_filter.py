"""Falsifier: an exception must never log as an empty string.

Observed on T1 2026-08-16 — five synthesis subsystems failing at once, all
five invisible because `str(e)` was empty:

    [presence_rollup] fold read failed ()
    [autobiography_seal] recall snapshot read failed ()
    [synthesis_worker] fork_gc sweep crashed:
    [ConsolidationPass] population groundedness recompute failed:
    [oracle_snapshot] build_payload failed

The trap these tests exist to catch: a `logging.Filter` attached to a LOGGER is
not applied to records propagated up from CHILD loggers — only handler filters
are. Installing on the root logger therefore looks correct and silently does
nothing for `logging.getLogger("titan.synthesis")`, which is how every real
call site logs. `test_child_logger_records_are_fixed` is the wiring test that
catches exactly that.
"""
import logging

import pytest

from titan_hcl.utils.blank_exception_filter import (
    BlankExceptionFilter,
    describe_exception,
    install,
)


class _Silent(Exception):
    """An exception that renders as an empty string — the whole problem."""


class _CapturingHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture
def root_with_handler():
    """A real root logger + handler, restored afterwards."""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_filters = root.filters[:]
    saved_level = root.level
    cap = _CapturingHandler()
    root.handlers = [cap]
    root.filters = []
    root.setLevel(logging.DEBUG)
    try:
        yield root, cap
    finally:
        root.handlers = saved_handlers
        root.filters = saved_filters
        root.setLevel(saved_level)


def test_bare_exception_renders_empty_without_the_filter(root_with_handler):
    """Establish the defect exists — otherwise the fix proves nothing."""
    root, cap = root_with_handler
    logging.getLogger("titan.demo").warning("fold read failed (%s)", _Silent())
    assert cap.lines == ["fold read failed ()"], (
        f"expected the blank rendering that motivated this fix, got {cap.lines}"
    )


def test_child_logger_records_are_fixed(root_with_handler):
    """THE WIRING TEST — real call sites use child loggers, not the root.

    Fails if the filter is attached somewhere that child records bypass.
    """
    root, cap = root_with_handler
    install()

    logging.getLogger("titan.synthesis.presence_rollup").warning(
        "fold read failed (%s)", _Silent())

    assert cap.lines, "no record captured"
    line = cap.lines[-1]
    assert line != "fold read failed ()", (
        "a child logger's record was NOT fixed — the filter is installed "
        "somewhere propagated records never pass through"
    )
    assert "_Silent" in line, f"the exception TYPE must survive: {line!r}"


def test_exceptions_with_a_message_are_left_alone(root_with_handler):
    """Conservative by design: don't churn existing, working log lines."""
    root, cap = root_with_handler
    install()
    logging.getLogger("titan.demo").warning("boom (%s)", ValueError("real detail"))
    assert cap.lines[-1] == "boom (real detail)", cap.lines


def test_non_exception_args_untouched(root_with_handler):
    root, cap = root_with_handler
    install()
    logging.getLogger("titan.demo").warning("a=%s b=%s c=%s", 1, None, "x")
    assert cap.lines[-1] == "a=1 b=None c=x", cap.lines


def test_install_is_idempotent(root_with_handler):
    root, cap = root_with_handler
    install()
    install()
    install()
    logging.getLogger("titan.demo").warning("x (%s)", _Silent())
    # Exactly one substitution, not three nested ones.
    assert cap.lines[-1].count("_Silent") == 1, cap.lines


def test_describe_exception_never_returns_empty():
    assert describe_exception(_Silent()) != ""
    assert "_Silent" in describe_exception(_Silent())
    assert "real detail" in describe_exception(ValueError("real detail"))


def test_product_setup_logging_installs_it(root_with_handler):
    """WIRING TEST (RULE 2) — the PRODUCT must install this, not just the test.

    Drives `scripts/titan_hcl.setup_logging()` (the real entrypoint's logging
    setup) and asserts a handler carries the filter. Delete the install call
    there and this goes RED. Without it, everything above passes while
    production stays exactly as broken as it was.
    """
    import importlib.util
    import pathlib

    root, _cap = root_with_handler
    for h in root.handlers:
        h.filters = [f for f in h.filters if not isinstance(f, BlankExceptionFilter)]

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "titan_hcl.py"
    spec = importlib.util.spec_from_file_location("_titan_hcl_entry", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.setup_logging()

    installed = any(
        isinstance(f, BlankExceptionFilter)
        for h in logging.getLogger().handlers
        for f in h.filters
    )
    assert installed, (
        "scripts/titan_hcl.py setup_logging() does not install the filter — "
        "production logs blank exceptions no matter what the unit tests say"
    )


def test_worker_subprocess_path_installs_it():
    """The workers are where the blank failures were actually observed.

    `orchestrator/core.py::_module_wrapper` configures logging per worker
    process; assert the install call is present on that path.
    """
    import pathlib

    src = (pathlib.Path(__file__).resolve().parents[1]
           / "titan_hcl" / "orchestrator" / "core.py").read_text()
    assert "blank_exception_filter" in src, (
        "worker subprocesses configure their OWN logging; without the install "
        "there, every worker keeps logging blank exceptions"
    )


def test_filter_never_drops_a_record():
    """A logging filter that returns False would SILENCE errors — far worse
    than the blank rendering it replaces."""
    f = BlankExceptionFilter()
    rec = logging.LogRecord("n", logging.ERROR, __file__, 1, "m (%s)",
                            (_Silent(),), None)
    assert f.filter(rec) is True
    weird = logging.LogRecord("n", logging.ERROR, __file__, 1, "m", None, None)
    assert f.filter(weird) is True
