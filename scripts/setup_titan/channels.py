"""Channels phase — the program that listens where people write to him (Telegram, Discord, Slack, WhatsApp)."""
from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path

from .preflight import Result
from .ui import cprint

UNIT_NAME = "titan-channels.service"
UNIT_DEST = Path("/etc/systemd/system") / UNIT_NAME
CHANNELS = ("telegram", "discord", "slack", "whatsapp")


def switched_on(install_root: Path) -> list[str]:
    """The channels his settings switch on."""
    try:
        settings = tomllib.loads((install_root / "titan_hcl" / "config.toml").read_text()).get("channels", {})
    except (OSError, tomllib.TOMLDecodeError):
        return []
    return [c for c in CHANNELS if settings.get(f"{c}_enabled") is True]


def render_unit(*, install_root: Path, user: str) -> str:
    return f"""# Written by setup_titan. Carries messages between the channels in [channels] and Titan's /chat.
# Change titan_hcl/config.toml, then: sudo systemctl restart {UNIT_NAME}
[Unit]
Description=Titan — messages from Telegram, Discord, Slack and WhatsApp
After=network-online.target titan.service
Wants=network-online.target

[Service]
Type=simple
User={user}
WorkingDirectory={install_root}
Environment=PYTHONPATH={install_root}
Environment=PYTHONUNBUFFERED=1
ExecStart={install_root}/test_env/bin/python {install_root}/scripts/start_channels.py
# It ends when a service refuses the token or the network is away: it tries again.
Restart=always
RestartSec=30

[Install]
WantedBy=multi-user.target
"""


def _sudo(cmd: list[str], *, explain: str) -> subprocess.CompletedProcess:
    cprint(f"  [sudo] {explain}", role="warning")
    cprint(f"        $ sudo {' '.join(cmd)}", role="text_muted")
    return subprocess.run(["sudo", *cmd], text=True)


def run_channels_phase(install_root: Path, *, user: str) -> list[Result]:
    on = switched_on(install_root)
    if not on:
        if UNIT_DEST.exists():
            _sudo(["systemctl", "disable", "--now", UNIT_NAME], explain="no channel is switched on: stop listening")
            _sudo(["rm", "-f", str(UNIT_DEST)], explain=f"remove {UNIT_DEST}")
            _sudo(["systemctl", "daemon-reload"], explain="reload systemd")
        return [Result("channels", "ok", "none switched on — talk to him in the console")]

    staged = install_root / "data" / f".{UNIT_NAME}.staged"
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_text(render_unit(install_root=install_root, user=user))
    try:
        for cmd, explain in (
            (["cp", str(staged), str(UNIT_DEST)], f"install {UNIT_NAME}"),
            (["chmod", "644", str(UNIT_DEST)], "set unit perms 0644"),
            (["systemctl", "daemon-reload"], "reload systemd"),
            (["systemctl", "enable", UNIT_NAME], f"start it with the machine: {', '.join(on)}"),
            (["systemctl", "restart", UNIT_NAME], "start listening now"),
        ):
            if _sudo(cmd, explain=explain).returncode != 0:
                return [Result("channels", "warn", f"`sudo {' '.join(cmd)}` failed — he does not hear {', '.join(on)} yet",
                               f"Look: journalctl -u {UNIT_NAME} -n 50 --no-pager, then: python3 -m scripts.setup_titan repair")]
    finally:
        staged.unlink(missing_ok=True)
    return [Result("channels", "ok", f"listening on {', '.join(on)} ({UNIT_NAME})")]
