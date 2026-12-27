"""After an installation with a bot token, the bot answers, and he knows who writes to him."""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from setup_titan import channels, comms, manage, phases  # noqa: E402
from setup_titan.modes import Mode  # noqa: E402
from setup_titan.prompts import ScriptedPrompter  # noqa: E402

TOKEN = "123456789:" + "A" * 35


class _Done:
    returncode = 0


@pytest.fixture
def box(tmp_path, monkeypatch):
    """An installation folder with the shipped settings; what would run as root is recorded, not run."""
    (tmp_path / "titan_hcl").mkdir()
    (tmp_path / "titan_hcl" / "config.toml").write_text((ROOT / "titan_hcl" / "config.toml.example").read_text())
    (tmp_path / "data").mkdir()
    ran, secrets = [], []
    unit = tmp_path / "etc" / channels.UNIT_NAME
    unit.parent.mkdir()

    def sudo(cmd, *, explain):
        ran.append(cmd)
        if cmd[0] == "cp":
            Path(cmd[2]).write_text(Path(cmd[1]).read_text())
        if cmd[0] == "rm":
            Path(cmd[-1]).unlink(missing_ok=True)
        return _Done()

    monkeypatch.setattr(channels, "UNIT_DEST", unit)
    monkeypatch.setattr(channels, "_sudo", sudo)
    monkeypatch.setattr(comms, "upsert_secret", lambda *a, **k: secrets.append(a))
    return _Box(tmp_path, ran, secrets, unit)


class _Box:
    def __init__(self, root, ran, secrets, unit):
        self.root, self.ran, self.secrets, self.unit = root, ran, secrets, unit

    def settings(self) -> dict:
        return tomllib.loads((self.root / "titan_hcl" / "config.toml").read_text())["channels"]


def test_with_a_token_the_listener_is_installed_and_started(box):
    comms.run_comms_phase(install_root=box.root, prompter=ScriptedPrompter({"enable_telegram": True, "telegram_bot_token": TOKEN}))
    assert ("channels", "telegram_bot_token", TOKEN) in box.secrets
    assert box.settings()["telegram_enabled"] is True
    channels.run_channels_phase(box.root, user="me")
    unit = box.unit.read_text()
    assert f"ExecStart={box.root}/test_env/bin/python {box.root}/scripts/start_channels.py" in unit and "User=me" in unit
    assert "Restart=always" in unit, "a token typed wrong, or no network at start, must not end it for good"
    assert ["systemctl", "enable", channels.UNIT_NAME] in box.ran and ["systemctl", "restart", channels.UNIT_NAME] in box.ran
    assert (ROOT / "scripts" / "start_channels.py").is_file()


def test_without_a_token_the_installation_goes_on_and_nothing_listens(box):
    results = comms.run_comms_phase(install_root=box.root, prompter=ScriptedPrompter({"enable_telegram": False}))
    assert not box.secrets and box.settings()["telegram_enabled"] is False
    results += channels.run_channels_phase(box.root, user="me")
    assert not box.unit.exists() and not box.ran and {r.severity for r in results} == {"ok"}


def test_default_asks_nothing(box):
    """`--default` is for a machine without a keyboard: a question there ended the installation."""
    comms.run_comms_phase(default=True, install_root=box.root, prompter=ScriptedPrompter({}))
    assert box.settings()["telegram_enabled"] is False


def test_a_channel_switched_off_later_stops_listening(box):
    box.unit.write_text("old")
    channels.run_channels_phase(box.root, user="me")
    assert not box.unit.exists() and ["systemctl", "disable", "--now", channels.UNIT_NAME] in box.ran


@pytest.mark.parametrize("resurrect", [False, True])
def test_the_installer_runs_it_after_he_is_started(monkeypatch, tmp_path, resurrect):
    walked = []
    monkeypatch.setattr(phases, "_walk", lambda ps, *_a, **_k: walked.extend(p.id for p, _ in ps) or 0)
    phases.run_phases(state={}, mode=Mode.MAINNET, install_root=tmp_path, default=True, minimal=True, skip_genesis=False,
                      prompter=ScriptedPrompter({}), resurrect=resurrect)
    assert walked.index("phase_channels") > walked.index("phase_7")


def test_repair_keeps_it_running(monkeypatch, tmp_path):
    """An upgrade ends with the repair of the new version (`test_an_upgrade_never_leaves_him_off.py`)."""
    seen = []
    (tmp_path / "bin").mkdir()
    monkeypatch.setattr(manage, "resolve_install_root", lambda: tmp_path)
    monkeypatch.setattr(manage.install_state, "load", lambda: {"mode": "local"})
    monkeypatch.setattr(manage, "_sudo", lambda *a, **k: _Done())
    for name in ("run_binaries_phase", "run_systemd_phase"):
        monkeypatch.setattr(manage, name, lambda *a, **k: [])
    monkeypatch.setattr(manage, "run_channels_phase", lambda root, *, user: seen.append(root) or [])
    monkeypatch.setattr(manage.console, "run_console_phase", lambda *a, **k: [])      # not the console of this machine
    manage.run_repair()
    assert seen == [tmp_path]


def test_uninstall_takes_it_away_too(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(manage, "resolve_install_root", lambda: tmp_path)
    monkeypatch.setattr(manage, "_sudo", lambda cmd, **k: ran.append(cmd) or _Done())
    monkeypatch.setattr(manage, "remove_search", lambda _root: False)                # nor its docker
    manage.run_uninstall(purge=False)
    for unit in (channels.UNIT_NAME, "titan-console.service", "titan.service"):
        assert ["systemctl", "disable", "--now", unit] in ran, unit


def test_he_is_told_who_writes(monkeypatch):
    """Against a real HTTP server: the header is what he goes by (`api/auth.py`), the name in the body is not."""
    from titan_hcl import channels as bridge
    got = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(self.headers.get("X-Titan-User-Id"))
            body = json.dumps({"response": "hi"}).encode()
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(bridge, "_cached_internal_key", "a-key-of-this-test")
    try:
        for who in ("tg_1", "tg_2"):
            answer = asyncio.run(bridge.forward_to_titan("hello", "s", who, base_url=f"http://127.0.0.1:{server.server_port}"))
            assert answer == {"response": "hi"}
    finally:
        server.shutdown()
    assert got == ["tg_1", "tg_2"]
