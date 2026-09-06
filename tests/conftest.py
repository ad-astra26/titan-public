"""Project-wide pytest configuration.

Auto-disables the IMW (writer-service) production-default config path
for every test. Without this, any test that touches code which calls
`get_client()` / `IMWConfig.from_titan_config()` (e.g. ReasoningEngine,
NeuralNervousSystem, language_worker, spirit_worker) ends up trying to
connect to the IMW Unix socket — which doesn't exist in a fresh test
process — and times out after 5s with `WriterError: IMW client loop
thread failed to start`.

Scope of patch (intentionally narrow):
  * `IMWConfig.from_titan_config()` returns a disabled config.

NOT patched:
  * `IMWConfig.from_dict(...)` — used by IMW tests (test_imw_chaos,
    test_imw_end_to_end, test_observatory_canonical_e2e) that spawn
    their own daemon.
  * `IMWConfig.from_titan_config_section(...)` — used by
    test_observatory_singleton + test_universal_sqlite_writer_bundle
    with explicit config dicts.

Net effect: production callers go through `from_titan_config` and now
get a disabled client (safe no-op writes); IMW tests bypass via the
other constructors and exercise the real client against their own
spawned daemon.

Lifted from the local fixture in test_titan_vm_v2_supervision.py which
codified the pattern after the same WriterError cascade was hit during
NNS Phase 3 testing.

Closes the missing-test-services bucket of BUG-PYTEST-SUITE-HYGIENE-20260427.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

# 🚨 Pin the `titan_hcl` PACKAGE into sys.modules before any test module is imported.
#
# `scripts/titan_hcl.py` is a MODULE with the same name as the `titan_hcl/` PACKAGE. 45 test
# files do `sys.path.insert(0, <repo>/scripts)` at import time to reach `arch_map*` helpers —
# which puts `scripts/` FIRST on the path, so every later `import titan_hcl.<sub>` resolves to
# that script and dies with `'titan_hcl' is not a package`. The failure surfaces in an unrelated
# conftest fixture (`from titan_hcl.persistence.config import IMWConfig`), so it reads as 7
# collection ERRORS in a test about bus literals — nowhere near its cause.
#
# Importing the package HERE, at conftest import time, resolves it before any test module runs
# its `sys.path` insert. Python then serves every later `import titan_hcl.*` from sys.modules and
# the shadow can never bite. One line, at the only point that is guaranteed to run first —
# rather than editing the `sys.path` line in 45 files and hoping the 46th remembers.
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
    """🚨 Say it ONCE, at the top, when the worktree is missing its runtime config.

    `titan_hcl/config.toml` is **gitignored** (`.gitignore:145`), so it exists in the shared
    checkout and in NO session worktree. The mandated workflow is one-worktree-per-session, so
    config-dependent tests fail **in exactly the place all work happens** and pass only in the
    checkout the workflow forbids working in.

    The damage is not the failures — it is what they look like. Measured 2026-09-06 on
    `test_backup_phase1_paths_and_cas.py`: **4 failures reading `assert 0 == 1`**, i.e. a broken
    daily-gate, when the real cause was a missing file. Copy the config in and the same file is
    `1 failed, 37 passed`, identical to the shared checkout. *A missing environment file that
    presents as a logic regression costs a session before anyone suspects the environment* — and
    it also builds a standing red baseline, which trains a reader to stop counting failures. That
    is how a real regression walks through unnoticed.

    Deliberately a HEADER, not an error: most tests do not need this file, and hard-failing would
    make worktrees untestable — a worse cure than the disease. It is loud, once, and carries the
    exact command.
    """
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
    """Also write the banner straight to stderr.

    `pytest_report_header` is silenced by `-q` and by `--no-header` — and those are exactly the
    flags a batch regression run uses, which is how the warning would be absent from the one run
    that most needs it. A diagnostic that is suppressed by the caller's normal flags is not a
    diagnostic. stderr survives both.
    """
    lines = _missing_config_banner()
    if lines:
        sys.stderr.write("\n".join(lines) + "\n")
        sys.stderr.flush()


@pytest.fixture(autouse=True)
def _disable_live_shm_config_reads(monkeypatch):
    """Force tests onto the config bootstrap path (RFP_config_as_shm_state §7.C).

    Phase C / C.4 flipped ``params._config_shm_enabled()`` to default-ON: on a
    live box ``get_params``/``load_titan_params`` read the in-kernel daemon's SHM
    slots. But a test process on a box where a Titan is running resolves
    ``titan_id`` to that Titan and would read its LIVE ``/dev/shm/titan_<id>/config``
    slots — non-hermetic (e.g. mainnet T1). Setting ``TITAN_CONFIG_SHM_READ=0``
    routes every test through ``_bootstrap_merge`` (the documented no-daemon path:
    titan_params.toml ⊎ config.toml + secrets), reading repo files, not live SHM.

    Tests that specifically exercise the SHM read path (test_config_phaseb_get_params's
    ``shm`` fixture) re-enable it with an ISOLATED temp ``_shm_root`` — their
    function-scoped ``monkeypatch.setenv(..., "1")`` runs after this autouse and wins."""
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
