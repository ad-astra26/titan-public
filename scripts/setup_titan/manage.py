"""Lifecycle management commands — diagnostic / upgrade / repair / uninstall."""
from __future__ import annotations

import getpass
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from . import state as install_state
from .binaries import build_release_binaries, fetch_release_binaries, run_binaries_phase
from . import channels, console
from .channels import run_channels_phase
from .modes import Mode
from .preflight import PYTHON, Result
from .services import remove_search
from .systemd_runner import (
    UNIT_DEST,
    UNIT_NAME,
    DEFAULT_API_PORT,
    why_he_cannot_talk,
    _sudo,
    cleanup_script,
    resolve_install_titan_id,
    run_systemd_phase,
)
from .ui import cprint, section


RELEASES_PAGE = "https://github.com/ad-astra26/titan-public/releases"
RELEASES_API = "https://api.github.com/repos/ad-astra26/titan-public/releases?per_page=1"


def resolve_install_root() -> Path:
    """Install root from state, else the repo this package lives in."""
    st = install_state.load()
    root = st.get("install_root")
    if root and Path(root).exists():
        return Path(root)
    return Path(__file__).resolve().parents[2]


def _venv_python(root: Path) -> Path:
    return root / "test_env" / "bin" / "python"


def pip_install_titan(pip: Path, root: Path, *, look_only: bool = False) -> int:
    """Everything he has to the tested state: the research packages too, when they are installed."""
    from .phases import pip_install_titan as install
    has_research = any((pip.parents[1] / "lib").glob("python3*/site-packages/unstructured"))
    return install(pip, root, extra="[research]" if has_research else "", look_only=look_only)


def _render(results: list[Result]) -> int:
    from .phases import render
    return render(results)


# ── diagnostic ───────────────────────────────────────────────────────────────


def run_diagnostic(*, api_port: int = DEFAULT_API_PORT) -> int:
    root = resolve_install_root()
    titan_id = resolve_install_titan_id(root)
    section(f"Diagnostic — Titan {titan_id}")

    # 1. systemd unit state (friendly)
    active = subprocess.run(["systemctl", "is-active", UNIT_NAME],
                            capture_output=True, text=True).stdout.strip()
    enabled = subprocess.run(["systemctl", "is-enabled", UNIT_NAME],
                             capture_output=True, text=True).stdout.strip()
    if active == "active":
        cprint(f"  ● Service: running (and {enabled or 'unknown'} on boot)", role="success")
    else:
        cprint(f"  ○ Service: {active or 'not installed'} ({enabled or 'unknown'} on boot)",
               role="warning")

    # 2. liveness (friendly)
    if not (why := why_he_cannot_talk(api_port)):
        cprint(f"  ● Titan is awake and can talk (:{api_port})", role="success")
    else:
        cprint(f"  ○ Titan cannot talk now: {why}", role="warning")
        cprint("    Recent logs:", role="text_muted")
        logs = subprocess.run(["journalctl", "-u", UNIT_NAME, "-n", "15", "--no-pager"],
                              capture_output=True, text=True)
        for line in (logs.stdout or logs.stderr or "(no journal access)").splitlines()[-15:]:
            print(f"      {line}")

    # 3. for his developers: the deep view of a tool that an installation does not have
    py = _venv_python(root)
    arch_map = root / "scripts" / "arch_map.py"
    if py.exists() and arch_map.exists():
        cprint("\n  Advanced (arch_map health) ─────────────────────────────", role="text_muted")
        subprocess.run([str(py), str(arch_map), "health", "--titan", titan_id], cwd=str(root))
    return 0


# ── upgrade ──────────────────────────────────────────────────────────────────


def _start_anew(st: dict, root: Path, mode: Mode, api_port: int) -> int:
    """His services as this version writes them, each started again: Titan, his console, his channels."""
    user = getpass.getuser()
    done = run_systemd_phase(st, root, mode, default=False, api_port=api_port) + console.run_console_phase(st, root, user=user)
    return 1 if _render(done + run_channels_phase(root, user=user)) else 0


def _get_ready(root: Path, tag: str, build_rust: bool) -> tuple[Path | None, list[Result]]:
    """The version `tag`, whole, in a folder beside him: code, tested programs, and packages that can be had. He is
    not touched.
    """
    def no(why: str, then: str) -> tuple[None, list[Result]]:
        return None, [Result("upgrade", "fail", f"{why}. Nothing was changed; he runs on.", then)]

    def git(*args: str, **how) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(root), *args], **how)

    if not (root / ".git").exists():
        return no(f"{root} was not made with git, so no other version can be fetched into it", "Install him again beside it and restore his data: docs/operating/backup-recovery.md")
    if git("diff", "--quiet", "HEAD").returncode:
        return no("the code has changes of your own", f"See them: git -C {root} diff. Put them into a branch, then run the upgrade again.")
    if git("fetch", "--depth", "1", "origin", tag).returncode:
        return no(f"the version {tag} could not be fetched", f"Is it there? {RELEASES_PAGE}")
    ready = root / ".next"
    shutil.rmtree(ready, ignore_errors=True)
    ready.mkdir()
    code = git("archive", "FETCH_HEAD", stdout=subprocess.PIPE)
    if code.returncode or subprocess.run(["tar", "-x", "-C", str(ready)], input=code.stdout).returncode:
        return no("the new code could not be unpacked", "Is the disk full? df -h")
    got = build_release_binaries(ready) if build_rust else fetch_release_binaries(ready, tag)
    if any(r.severity == "fail" for r in got):
        return None, got + no("his programs of that version are not complete", "Try again, or build them: --build-rust")[1]
    pip = root / "test_env" / "bin" / "pip"
    if pip.exists() and pip_install_titan(pip, ready, look_only=True):
        return no("the Python packages of that version cannot be had", "Look at what pip says above, then try again.")
    return ready, got


def _swap(root: Path, ready: Path) -> bool:
    """From the version that ran to the one in `ready`. If it cannot be finished, the old one is put back; False
    then. He is stopped before and after.
    """
    before = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    pip, done = root / "test_env" / "bin" / "pip", False
    try:
        if subprocess.run(["git", "-C", str(root), "checkout", "-q", "FETCH_HEAD"]).returncode == 0 and not (pip.exists() and pip_install_titan(pip, root)):
            (root / "bin").mkdir(exist_ok=True)
            for program in (ready / "bin").iterdir():
                program.replace(root / "bin" / program.name)
            done = True
    finally:                                            # also when somebody presses Ctrl+C
        if not done:
            subprocess.run(["git", "-C", str(root), "checkout", "-q", before])
            _sudo(["systemctl", "start", UNIT_NAME], explain="start Titan again as he was")
    return done


def newest_release() -> str | None:
    """The tag of the newest release, the way `setup_titan.sh` finds it. None: nobody answered."""
    try:
        with urllib.request.urlopen(RELEASES_API, timeout=20) as r:
            return json.load(r)[0]["tag_name"]
    except (OSError, ValueError, LookupError):
        return None


def run_upgrade(*, tag: str | None, build_rust: bool) -> int:
    """To the version `tag`, or to the newest. What can fail is done while he runs; he is away only while the
    versions are swapped.
    """
    root = resolve_install_root()
    section(f"Upgrade — {root}")

    env = root / "test_env"
    if env.exists() and not (env / "lib" / "python{}.{}".format(*PYTHON)).exists():
        return _render([Result("upgrade", "fail", "his packages are tested with Python 3.12, and test_env was made with another. Nothing was changed; he runs on.",
                               f"On Ubuntu 24.04 move {env} away and run the installer again: it makes a new one and keeps his data and identity.")])
    tag = tag or newest_release()
    if not tag:
        return _render([Result("upgrade", "fail", "GitHub did not say which version is the newest. Nothing was changed; he runs on.",
                               f"Look at {RELEASES_PAGE} and name it: upgrade --tag vX.Y.Z")])

    cprint(f"  Getting {tag} ready. He runs on meanwhile…", role="text_strong")
    ready, said = _get_ready(root, tag, build_rust)
    if not ready:
        _render(said)
        return 1
    _sudo(["systemctl", "stop", UNIT_NAME], explain="stop Titan; he saves himself")
    if not _swap(root, ready):
        return _render([Result("upgrade", "fail", f"{tag} could not be put in place. The version before is back, and he was started again.", "Look at the messages above.")])
    shutil.rmtree(ready, ignore_errors=True)
    install_state.save({**install_state.load(), "tag": tag})
    # The new version finishes the work: it knows its own settings and services; this command is still the old one.
    return subprocess.run([sys.executable, "-m", "scripts.setup_titan", "repair"], cwd=str(root)).returncode


# ── repair ───────────────────────────────────────────────────────────────────


def run_repair(*, api_port: int = DEFAULT_API_PORT) -> int:
    root = resolve_install_root()
    st = install_state.load()
    mode = Mode(st["mode"]) if st.get("mode") else Mode.LOCAL
    section(f"Repair — {root}")

    # ensure the cleanup script is executable (zip-download loses the bit)
    cs = cleanup_script(root)
    if cs.exists():
        cs.chmod(0o755)
        cprint(f"  ✓ cleanup script executable ({cs})", role="success")
    else:
        cprint(f"  ⚠ cleanup script missing ({cs}) — re-clone the repo.", role="warning")

    # ensure the binaries are present (idempotent — skips if already there)
    bres = run_binaries_phase(root, tag=st.get("tag") or "main", build_rust=False)
    # a fetch-fail here is non-fatal for repair if binaries already exist
    if any(r.severity == "fail" for r in bres) and (root / "bin" / "titan-kernel-rs").exists():
        cprint("  (binaries already present — skipping re-fetch)", role="text_muted")
    else:
        _render(bres)

    # regenerate + re-enable + restart the units + health-gate
    return _start_anew(st, root, mode, api_port)


# ── uninstall ────────────────────────────────────────────────────────────────


def run_uninstall(*, purge: bool, assume_yes: bool = False) -> int:
    root = resolve_install_root()
    titan_id = resolve_install_titan_id(root)
    section(f"Uninstall — Titan {titan_id}")

    if purge:
        cprint("  ⚠ --purge will DELETE data/ AND ~/.titan/ — your identity, soul, and",
               role="error", bold=True)
        cprint("    Shamir shard. This is IRREVERSIBLE without your offline backup shard.",
               role="error", bold=True)
        if not assume_yes:
            try:
                ans = input("  Type the Titan id to confirm purge (or anything else to abort): ").strip()
            except EOFError:
                ans = ""
            if ans != titan_id:
                cprint("  Aborted — nothing deleted.", role="success")
                return 1

    # 1. disable + stop his three services, remove them
    for unit, dest in ((channels.UNIT_NAME, channels.UNIT_DEST), (console.UNIT_NAME, console.UNIT_DEST), (UNIT_NAME, UNIT_DEST)):
        _sudo(["systemctl", "disable", "--now", unit], explain=f"stop + disable {unit}")
        _sudo(["rm", "-f", str(dest)], explain=f"remove the unit file {dest}")
    _sudo(["systemctl", "daemon-reload"], explain="reload systemd after removing the unit")

    cprint(f"  Your account may still run programs while you are not logged in; he needed that. To end it: sudo loginctl disable-linger {getpass.getuser()}", role="text_muted")

    # 2. runtime cleanup (shm, sockets, pid) via the generic cleanup script
    cs = cleanup_script(root)
    if cs.exists():
        subprocess.run(["bash", str(cs)],
                       env={"TITAN_ID": titan_id, "TITAN_ROOT": str(root), "PATH": "/usr/bin:/bin"})

    try:
        if remove_search(root):
            cprint("  ✓ his search service is gone too", role="success")
    except (OSError, subprocess.CalledProcessError) as e:
        cprint(f"  ⚠ his search service still runs ({e}). Remove it: sudo docker rm -f searxng", role="warning")

    # 3. data
    if purge:
        for victim in (root / "data", Path.home() / ".titan"):
            if victim.exists():
                shutil.rmtree(victim, ignore_errors=True)
                cprint(f"  ✗ removed {victim}", role="warning")
        cprint(f"  Purge complete. The program itself is still in {root}; delete the folder if you do not want it.", role="text_strong")
    else:
        cprint(f"  Service removed. Your data/ + ~/.titan/ were KEPT (use --purge to delete). He comes back with: bash {root}/setup_titan.sh",
               role="success")
    return 0
