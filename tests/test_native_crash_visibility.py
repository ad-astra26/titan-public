"""Regression guard for native-crash visibility ( error cascade)."""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def _src(rel: str) -> str:
    return (_ROOT / rel).read_text()


def test_every_python_entrypoint_enables_faulthandler():
    """Workers (_module_wrapper) + all 3 peers must enable faulthandler."""
    entrypoints = {
        "titan_hcl/orchestrator/core.py": "_module_wrapper (workers, incl. cgn)",
        "scripts/titan_hcl.py": "orchestrator peer",
        "scripts/guardian_hcl.py": "supervisor peer",
        "titan_hcl/api/api_main.py": "api peer",
    }
    for rel, who in entrypoints.items():
        src = _src(rel)
        assert "faulthandler" in src and ".enable()" in src, (
            f"{rel} ({who}) must enable faulthandler — otherwise a native "
            f"crash (SIGSEGV/SIGABRT/SIGBUS) dies silently with no journal log")


def test_module_wrapper_enables_faulthandler_before_entry():
    """The worker wrapper must enable faulthandler inside the child process (so it covers the whole worker lifetime,
    before heavy imports).
    """
    src = _src("titan_hcl/orchestrator/core.py")
    wi = src.index("def _module_wrapper")
    # Must be enabled BEFORE the worker does any real work — use the logging
    # setup as the stable "work begins" marker (robust to other first-I/O
    # blocks like identity landing alongside it).
    prefix = src[wi:src.index("Configure logging for child process", wi)]
    assert "_faulthandler.enable()" in prefix, (
        "_module_wrapper must enable faulthandler before the worker begins work")


def test_orchestrator_stop_logs_dead_worker_exit_code():
    """stop() must read + log the dead worker's exit code/signal (the SIGKILL path faulthandler can't catch) — was
    previously always logged as None.
    """
    src = _src("titan_hcl/orchestrator/core.py")
    si = src.index("def stop(")
    _next = src.find("\n    def ", si + 1)
    body = src[si:_next if _next != -1 else len(src)]
    assert "info.process.exitcode" in body, (
        "stop() must read info.process.exitcode to surface the death cause")
    assert "DIED by signal" in body or "DIED —" in body, (
        "stop() must log the dead worker's exit code/signal at ERROR")


def test_systemd_template_sets_pythonfaulthandler():
    """Fresh installs must inherit PYTHONFAULTHANDLER=1 (belt-and-braces for any Python process incl. ones that crash
    before their entry code runs).
    """
    assert "PYTHONFAULTHANDLER=1" in _src("scripts/setup_titan/systemd_runner.py")
