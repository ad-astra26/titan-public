"""`systemctl enable --now` does nothing for a service that already runs. `repair` wrote a corrected service and
the old one ran on; after an upgrade the console did too. Found in the trial installation. An upgrade ends
with the `repair` of the new version.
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
    monkeypatch.setattr(manage, "run_binaries_phase", lambda *_a, **_k: [ok])
    monkeypatch.setattr(channels, "switched_on", lambda _r: [])
    return tmp_path, asked


def test_he_and_his_console_run_what_was_just_installed(machine):
    tmp_path, asked = machine
    (tmp_path / console.UNIT_NAME).write_text("")
    assert manage.run_repair() == 0
    for unit in ("titan.service", "titan-console.service"):
        assert f"systemctl restart {unit}" in asked, asked
        assert asked.index("systemctl daemon-reload") < asked.index(f"systemctl restart {unit}")


def test_after_an_uninstall_a_repair_brings_back_his_console_too(machine):
    """Every installation has one. In the trial the repair said "all well", and his console was gone."""
    _tmp, asked = machine                         # an uninstall removed the unit file
    assert manage.run_repair() == 0
    assert f"systemctl restart {console.UNIT_NAME}" in asked


def test_he_keeps_his_inner_state_when_his_owner_logs_out(machine):
    """Ubuntu deletes the shared memory of a user who logs out, that of their services too, unless the account may go
    on without a login. Seen in the trial of: Titan ran on without his inner state. Installation, repair and
    upgrade all go this way.
    """
    _tmp, asked = machine
    assert manage.run_repair() == 0
    keep = f"loginctl enable-linger {systemd_runner.getpass.getuser()}"
    assert keep in asked, asked
    assert asked.index(keep) < asked.index("systemctl restart titan.service")


def test_a_machine_that_cannot_promise_it_says_so_and_he_still_starts(machine, monkeypatch):
    _tmp, asked = machine
    was = systemd_runner._sudo
    monkeypatch.setattr(systemd_runner, "_sudo", lambda cmd, *, explain: subprocess.CompletedProcess(cmd, 1) if cmd[0] == "loginctl" else was(cmd, explain=explain))
    done = systemd_runner.run_systemd_phase({}, manage.resolve_install_root(), manage.Mode.LOCAL, default=True)
    assert "systemctl restart titan.service" in asked
    assert [r.severity for r in done if r.name == "logout"] == ["warn"]
