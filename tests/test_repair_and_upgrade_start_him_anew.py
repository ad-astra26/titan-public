"""`systemctl enable --now` does nothing for a service that already runs. `repair` wrote a corrected service and
the old one ran on; after an upgrade the console did too. Found in the trial installation.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from setup_titan import channels, console, manage, systemd_runner  # noqa: E402
from setup_titan.preflight import Result  # noqa: E402


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """An installed Titan whose service and console run. `sudo` writes down what it is asked."""
    root = tmp_path / "titan"
    for f in ("bin/titan-kernel-rs", "scripts/titan_phase_c_cleanup.sh", "data/titan_identity_keypair.json", "titan_hcl/config.toml"):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("")
    asked: list[str] = []

    def sudo(cmd, *, explain):
        asked.append(" ".join(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    for m in (systemd_runner, channels, manage):
        monkeypatch.setattr(m, "_sudo", sudo)
    monkeypatch.setattr(console, "_sudo", lambda cmd, *, explain: sudo(cmd, explain=explain).returncode)
    for m in (console, channels):
        monkeypatch.setattr(m, "UNIT_DEST", tmp_path / m.UNIT_NAME)
    ok = Result("x", "ok", "")
    for name in ("ensure_token", "ensure_tls_cert"):
        monkeypatch.setattr(console, name, lambda: ok)
    monkeypatch.setattr(console, "ensure_bundle", lambda _r: ok)
    monkeypatch.setattr(console, "wait_for_console", lambda _p: True)
    monkeypatch.setattr(console, "_titan_api_ok", lambda _a: True)
    monkeypatch.setattr(systemd_runner, "bring_up_to_date", lambda _r: ok)
    monkeypatch.setattr(systemd_runner, "first_start_result", lambda _p: ok)
    monkeypatch.setattr(manage, "resolve_install_root", lambda: root)
    monkeypatch.setattr(manage.install_state, "load", dict)
    for name in ("run_binaries_phase", "fetch_release_binaries"):
        monkeypatch.setattr(manage, name, lambda *_a, **_k: [ok])
    monkeypatch.setattr(channels, "switched_on", lambda _r: [])
    return tmp_path, asked


@pytest.mark.parametrize("do", [lambda: manage.run_repair(), lambda: manage.run_upgrade(tag=None, build_rust=False)], ids=["repair", "upgrade"])
def test_he_and_his_console_run_what_was_just_installed(machine, do):
    tmp_path, asked = machine
    (tmp_path / console.UNIT_NAME).write_text("")
    assert do() == 0
    for unit in ("titan.service", "titan-console.service"):
        assert f"systemctl restart {unit}" in asked, asked
        assert asked.index("systemctl daemon-reload") < asked.index(f"systemctl restart {unit}")


def test_a_console_that_was_not_wanted_is_not_installed_by_a_repair(machine):
    _tmp, asked = machine
    assert manage.run_repair() == 0
    assert not [a for a in asked if console.UNIT_NAME in a]
