"""systemd install + first start + health gate."""
from __future__ import annotations

import getpass
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config_update import bring_up_to_date
from .modes import Mode
from .preflight import Result
from .ui import cprint

UNIT_NAME = "titan.service"
UNIT_DEST = Path("/etc/systemd/system") / UNIT_NAME
DEFAULT_API_PORT = 7777
VOICE = "agno_worker"       # the module that answers people
HEALTH_TIMEOUT_S = 300
HEALTH_INTERVAL_S = 5


# ── id / path resolution ────────────────────────────────────────────────────


def resolve_install_titan_id(install_root: Path) -> str:
    """"""
    identity = install_root / "data" / "titan_identity.json"
    try:
        if identity.exists():
            tid = json.loads(identity.read_text()).get("titan_id")
            if tid:
                return str(tid)
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    return "T1"


def kernel_binary(install_root: Path) -> Path:
    return install_root / "bin" / "titan-kernel-rs"


def keypair_path(install_root: Path) -> Path:
    return install_root / "data" / "titan_identity_keypair.json"


def cleanup_script(install_root: Path) -> Path:
    return install_root / "scripts" / "titan_phase_c_cleanup.sh"


# ── unit rendering ──────────────────────────────────────────────────────────


def render_unit(*, install_root: Path, titan_id: str, user: str) -> str:
    """Produce the titan.service text — generalized titan-tN.service."""
    root = str(install_root)
    bin_dir = f"{root}/bin"
    venv_py = f"{root}/test_env/bin/python"
    cleanup = str(cleanup_script(install_root))
    return f"""\
# {UNIT_NAME}: Titan {titan_id}, one service of the whole machine, so he is there after a restart of it.
# Made by setup_titan. Do not change this file: change titan_hcl/config.toml, then `setup_titan repair` writes it anew.

[Unit]
Description=Titan {titan_id}
After=network.target
ConditionPathExists={keypair_path(install_root)}
# On a small machine his nine Rust programs can be ready before the bus is; his kernel repairs that by itself. So systemd is patient:
# ten starts in ten minutes.
StartLimitIntervalSec=600
StartLimitBurst=10

[Service]
Type=simple
User={user}
WorkingDirectory={root}
EnvironmentFile=-{root}/.titan_env
Environment=MALLOC_ARENA_MAX=2
Environment=TITAN_ID={titan_id}
Environment=TITAN_ROOT={root}
Environment=TITAN_KERNEL_LOG_LEVEL=info
Environment=TITAN_DAEMON_BINARY_DIR={bin_dir}
Environment=PYTHONPATH={root}/scripts:{root}
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONFAULTHANDLER=1
Environment=PYTHON={venv_py}

# Idempotent cleanup before each start (and after each stop).
ExecStartPre={cleanup}
ExecStart={bin_dir}/titan-kernel-rs --titan-id {titan_id} --data-dir {root}/data
ExecStop=/bin/kill -TERM $MAINPID
ExecStopPost={cleanup}

# He stops in order: only his kernel is told, it tells the others, they save over the living bus, then it ends. The kernel gives them 60 s;
# systemd must wait longer than that, or it kills them while they save.
KillMode=mixed
KillSignal=SIGTERM
TimeoutStopSec=90
Restart=on-failure
# Give the bus broker room to bind its socket before daemons redial on a restart
# (longer than the 5s default to damp the cold-boot connect race on min-tier).
RestartSec=10s
RestartPreventExitStatus=2 3 4 5 6
# When the machine runs out of memory, other programs are ended first: one of Titan's (all inherit
# this) counts as 30 % of the machine's memory smaller than it is. Not less: a leak of his own must still end.
OOMScoreAdjust=-300
# He runs about 1,800 threads and has hundreds of files open. Some machines allow a service 600 threads or 1,024 files: then parts of him end
# without a word.
TasksMax=16384
LimitNOFILE=65536
# His guardian may set the memory limit of each part of him.
Delegate=yes

StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
"""


# ── sudo helper (explicit, minimal footprint) ───────────────────────────────


def _sudo(cmd: list[str], *, explain: str) -> subprocess.CompletedProcess:
    """Run a privileged command, printing exactly what runs as root first."""
    cprint(f"  [sudo] {explain}", role="warning")
    cprint(f"        $ sudo {' '.join(cmd)}", role="text_muted")
    return subprocess.run(["sudo", *cmd], text=True)


# ── health gate ─────────────────────────────────────────────────────────────


def _health_ok(port: int, timeout_s: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout_s) as r:
            return r.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def why_he_cannot_talk(port: int) -> str:
    """What is missing until he can answer somebody; empty when nothing is. His web page alone proves little: it runs
    by itself.
    """
    if not _health_ok(port):
        return f"he does not answer at :{port}"
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v6/readiness", timeout=5) as r:
            modules = json.load(r).get("modules") or []
    except (OSError, ValueError) as e:
        return f"he does not say how far he is ({e})"
    voice = next((m for m in modules if m.get("name") == VOICE), None)
    if voice is None:
        return "the part that talks has not started"
    if voice.get("state") != "running":
        return f"the part that talks is {voice.get('state')}" + (f": {voice['last_error']}" if voice.get("last_error") else "")
    if time.time() - float(voice.get("last_heartbeat") or 0) > 60:
        return "the part that talks gives no sign of life"
    return ""


def wait_until_he_can_talk(port: int, *, deadline_s: float = HEALTH_TIMEOUT_S) -> str:
    """Empty when he can, otherwise what was still missing at the end."""
    start = said = time.monotonic()
    while (why := why_he_cannot_talk(port)) and time.monotonic() - start < deadline_s:
        if time.monotonic() - said >= 10:
            said = time.monotonic()
            cprint(f"  …he is waking up ({said - start:.0f} s): {why}", role="text_muted")
        time.sleep(HEALTH_INTERVAL_S)
    return why


def first_start_result(port: int) -> Result:
    if why := wait_until_he_can_talk(port):
        return Result("health", "fail", f"after {HEALTH_TIMEOUT_S // 60} minutes {why}",
                      "Look into his log: `journalctl -u titan.service -n 100 --no-pager`. Then `python3 -m scripts.setup_titan repair`.")
    return Result("health", "ok", f"he is awake and can talk (:{port})")


def stay_after_logout(user: str) -> list[Result]:
    """systemd-logind deletes the shared memory of a user whose last login ends (RemoveIPC, on by default), also that
    of services running under the name. His inner state lives there. An account that may go on without a login
    (linger) is spared.
    """
    if _sudo(["loginctl", "enable-linger", user], explain="keep his inner state when you log out of this machine").returncode == 0:
        return []
    return [Result("logout", "warn", "this machine could not promise to keep his inner state when you log out",
                   f"Try: sudo loginctl enable-linger {user}. A machine without systemd-logind does not need it.")]




def lock_his_part_away(install_root: Path) -> list[Result]:
    """A birth record from an earlier version carries his part of the key in clear; his own Python locks it into its
    own file.
    """
    record = install_root / "data" / "genesis_record.json"
    if not record.exists() or "shard2_hex" not in record.read_text():
        return []
    p = subprocess.run([str(install_root / "test_env" / "bin" / "python"), "-m", "titan_hcl.utils.own_key_part", str(record.parent)],
                       cwd=install_root, capture_output=True, text=True)
    if p.returncode:
        return [Result("key_part", "fail", "his part of the key could not be moved out of data/genesis_record.json",
                       (p.stderr.strip().splitlines() or ["no message"])[-1])]
    return [Result("key_part", "ok", "his part of the key is now in its own locked file, data/own_key_part.enc")]


def run_systemd_phase(state: dict, install_root: Path, mode: Mode, *,
                      default: bool, prompter=None,
                      api_port: int = DEFAULT_API_PORT) -> list[Result]:
    """Install the systemd unit, ask the user whether to start now, then (if yes) first-start + health-gate. The unit
    is ALWAYS installed by the installer — a normal user can't hand-roll a system-supervised service — only the
    *start* is the user's choice.
    """
    results: list[Result] = []
    titan_id = resolve_install_titan_id(install_root)
    user = getpass.getuser()

    binary = kernel_binary(install_root)
    if not binary.exists():
        return [Result("systemd", "fail", f"kernel binary missing: {binary}",
                       "Fetch the prebuilt Rust binaries (GitHub Release for this tag) into "
                       "bin/, or build from titan-rust/ — then re-run `setup_titan repair`.")]
    if not cleanup_script(install_root).exists():
        return [Result("systemd", "fail",
                       f"cleanup script missing: {cleanup_script(install_root)}",
                       "Re-clone the repo at the release tag (incomplete checkout).")]

    keypair = keypair_path(install_root)
    if not keypair.exists():
        results.append(Result("identity", "warn", f"no keypair at {keypair}",
                              "The unit installs but will not start until genesis runs "
                              "(re-run without --skip-genesis, or `setup_titan repair`)."))

    # Make sure the cleanup script is executable (git preserves the bit, but a
    # zip-download of the release would not).
    cleanup_script(install_root).chmod(0o755)

    # His settings fit the version that is about to start: the kernel refuses an unknown one.
    results.append(bring_up_to_date(install_root))
    if results[-1].severity == "fail":
        return results

    results += lock_his_part_away(install_root)
    if results[-1].severity == "fail":
        return results

    unit_text = render_unit(install_root=install_root, titan_id=titan_id, user=user)
    cprint(f"  Installing {UNIT_NAME} (Titan {titan_id}, user {user}) → {UNIT_DEST}",
           role="text_strong")

    results += stay_after_logout(user)

    # Write to a user-owned temp first, then sudo-install (avoids a root-owned
    # tee heredoc; keeps the privileged surface to cp + chmod + systemctl).
    tmp = install_root / "data" / f".{UNIT_NAME}.staged"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(unit_text)

    # Ask whether to start now (interactive only; --default auto-starts). The unit
    # is enabled either way (boot-start). "Start now" is a restart: `enable --now` leaves a running Titan as he is, with the old
    # service and the old code.
    start_now = True
    if prompter is not None and not default and keypair.exists():
        start_now = prompter.confirm(
            "start_titan_now", "Your Titan is ready — start it now?", default_yes=True)

    steps = [
        (["cp", str(tmp), str(UNIT_DEST)], f"install the unit file to {UNIT_DEST}"),
        (["chmod", "644", str(UNIT_DEST)], "set unit perms to 0644"),
        (["systemctl", "daemon-reload"], "reload systemd so it sees the new unit"),
        (["systemctl", "enable", UNIT_NAME], "start Titan with the machine"),
        *([(["systemctl", "restart", UNIT_NAME], "start Titan now")] if start_now else []),
    ]
    for cmd, explain in steps:
        rc = _sudo(cmd, explain=explain).returncode
        if rc != 0:
            tmp.unlink(missing_ok=True)
            return results + [Result("systemd", "fail",
                                     f"`sudo {' '.join(cmd)}` exited {rc}",
                                     "Inspect the error above; ensure your user has sudo "
                                     "and systemd is the init system.")]
    tmp.unlink(missing_ok=True)

    if not keypair.exists():
        results.append(Result("systemd", "ok", f"{UNIT_NAME} installed + enabled (boot-start)"))
        results.append(Result("health", "warn",
                              "skipping start/health — no identity yet (unit will not start).",
                              "Run genesis, then `sudo systemctl start titan.service`."))
        return results

    if not start_now:
        results.append(Result("systemd", "ok",
                              f"{UNIT_NAME} installed + enabled (starts on boot); not started now"))
        results.append(Result("start", "warn",
                              "Titan not started (your choice) — start it anytime:",
                              f"sudo systemctl start {UNIT_NAME}"))
        return results

    results.append(Result("systemd", "ok", f"{UNIT_NAME} installed + enabled + started"))
    cprint(f"  Waiting until he is awake and can talk (one or two minutes, at most {HEALTH_TIMEOUT_S // 60})…", role="text_strong")
    results.append(first_start_result(api_port))
    return results
