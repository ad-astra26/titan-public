"""Project-wide pytest configuration."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

import titan_hcl as _titan_hcl_pkg  # noqa: F401  (import for its side effect on sys.modules)


def _main_checkout() -> str:
    """The shared checkout this worktree belongs to (where gitignored runtime files live)."""
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, timeout=5,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ).stdout.strip()
        if common:
            return os.path.dirname(os.path.abspath(common))
    except Exception:  # noqa: BLE001 — a diagnostic may never break collection
        pass
    return ""


def _missing_config_banner():
    """"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = os.path.join(root, "titan_hcl", "config.toml")
    if os.path.exists(cfg):
        return []
    main = _main_checkout()
    src = os.path.join(main, "titan_hcl", "config.toml") if main else \
        "<shared-checkout>/titan_hcl/config.toml"
    have_src = os.path.exists(src)
    return [
        "",
        "\u26a0\ufe0f  titan_hcl/config.toml is ABSENT from this worktree (it is gitignored).",
        "   Config-dependent tests will fail here with misleading assertion errors",
        "   (measured: 4x `assert 0 == 1` that look like a broken daily-gate).",
        "   Fix:  cp %s %s" % (src, cfg) + ("" if have_src else "   [source NOT found]"),
        "",
    ]


def pytest_report_header(config):
    return _missing_config_banner()


def pytest_configure(config):
    """Also write the banner straight to stderr."""
    lines = _missing_config_banner()
    if lines:
        sys.stderr.write("\n".join(lines) + "\n")
        sys.stderr.flush()


@pytest.fixture(autouse=True)
def _disable_live_shm_config_reads(monkeypatch):
    """Force tests onto the config bootstrap path."""
    monkeypatch.setenv("TITAN_CONFIG_SHM_READ", "0")
    import titan_hcl.params as _params
    # Drop any SHM reader/root state a prior test may have cached.
    _params._shm_readers.clear()
    _params._shm_root = None
    _params._shm_unavailable = False
    yield


@pytest.fixture(autouse=True)
def _disable_imw_for_tests(monkeypatch):
    from titan_hcl.persistence.config import IMWConfig
    from titan_hcl.persistence import writer_client as _wc

    def _disabled(cls):
        return cls(enabled=False, mode="disabled")

    monkeypatch.setattr(
        IMWConfig, "from_titan_config", classmethod(_disabled)
    )
    _wc.reset_client()
    yield
    _wc.reset_client()
