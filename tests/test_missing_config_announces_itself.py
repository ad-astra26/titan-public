"""A worktree missing its gitignored runtime config must SAY SO, not fail as broken logic.

`titan_hcl/config.toml` is gitignored (`.gitignore:145`), so it exists in the shared checkout and
in **no session worktree**. The mandated workflow is one-worktree-per-session — so config-dependent
tests fail in exactly the place all work happens, and pass only in the checkout the workflow
forbids working in.

Measured 2026-09-06 on `test_backup_phase1_paths_and_cas.py`: without the file, **4 failures
reading `assert 0 == 1`** — a broken daily-gate, apparently. Copy the file in and the same file is
`1 failed, 37 passed`, identical to the shared checkout. *The failures were never the damage; what
they LOOKED like was.* A missing environment file presenting as a logic regression costs a session
before anyone suspects the environment, and it leaves a standing red baseline that trains a reader
to stop counting failures — which is how a real regression walks through unnoticed.
"""
import os

from tests.conftest import _missing_config_banner


def _cfg_path():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "titan_hcl", "config.toml")


def test_banner_is_silent_when_the_config_is_present(monkeypatch):
    monkeypatch.setattr(os.path, "exists", lambda p: True)
    assert _missing_config_banner() == [], (
        "the banner fired with the config present — a diagnostic that cries wolf gets muted")


def test_banner_fires_and_carries_the_exact_fix_when_absent(monkeypatch):
    """THE CLAIM: one unmissable line naming the cause AND the command."""
    real_exists = os.path.exists
    cfg = _cfg_path()
    monkeypatch.setattr(os.path, "exists", lambda p: False if p == cfg else real_exists(p))

    lines = _missing_config_banner()
    assert lines, "the config was absent and the banner said NOTHING"
    blob = "\n".join(lines)
    assert "config.toml" in blob
    assert "ABSENT" in blob
    assert "cp " in blob, "the banner must carry the runnable fix, not just the diagnosis"
    assert cfg in blob, "the banner must name THIS worktree's destination path"


def test_the_banner_names_the_shared_checkout_as_the_source(monkeypatch):
    """The source path is derived from git, so it is right on any box and any worktree."""
    real_exists = os.path.exists
    cfg = _cfg_path()
    monkeypatch.setattr(os.path, "exists", lambda p: False if p == cfg else real_exists(p))
    blob = "\n".join(_missing_config_banner())
    src = blob.split("cp ")[1].split(" ")[0]
    assert src.endswith("titan_hcl/config.toml")
    assert src != cfg, "source and destination are the same path — the fix would be a no-op"
