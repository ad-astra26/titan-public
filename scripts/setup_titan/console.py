"""Console phase — install the TC² Console Agent + its prebuilt SPA."""
from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .preflight import Result
from .ui import cprint

UNIT_NAME = "titan-console.service"
UNIT_DEST = Path("/etc/systemd/system") / UNIT_NAME
TEMPLATE = Path(__file__).resolve().parents[2] / "titan_console" / "titan-console.service.template"
SPA_DIR = "titan-console"
DEFAULT_PORT = 7799
CONSOLE_WAIT_S = 30          # it answers a few seconds after its start
TOKEN_PATH = Path(os.path.expanduser("~/.titan/console_token"))


def dist_dir(install_root: Path) -> Path:
    return install_root / SPA_DIR / "dist"


def ensure_token() -> Result:
    """Generate ~/.titan/console_token (0600) if absent — gates mutations."""
    try:
        TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(TOKEN_PATH.parent, 0o700)
    except OSError:
        pass
    if TOKEN_PATH.exists() and TOKEN_PATH.read_text().strip():
        return Result("console", "ok", "console token present")
    try:
        TOKEN_PATH.write_text(secrets.token_urlsafe(32))
        os.chmod(TOKEN_PATH, 0o600)
    except OSError as e:
        return Result("console", "warn", f"could not write console token: {e}",
                      "Mutations stay open on localhost; set ~/.titan/console_token to lock them.")
    return Result("console", "ok", f"console token generated → {TOKEN_PATH}")


def ensure_tls_cert() -> Result:
    """Mint the self-signed TLS cert the agent serves + the app pins (AD-9): ~/.titan/console_tls_{cert,key}.pem via
    openssl, one-time, off the agent hot path. Reuses titan_console.tls so the installer + agent never drift on
    the openssl call.
    """
    import sys
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        from titan_console import tls
    except ImportError as e:
        return Result("console", "warn", f"TLS module import failed: {e}",
                      "Agent runs on plain HTTP; phones can't pin until the cert exists.")
    titan_dir = Path(os.path.expanduser("~/.titan"))
    try:
        cert, _ = tls.ensure_console_tls(titan_dir)
        return Result("console", "ok",
                      f"self-signed TLS cert ready → {cert} (pin {tls.cert_pin(cert)[:16]}…)")
    except (OSError, subprocess.CalledProcessError) as e:
        return Result("console", "warn", f"could not mint TLS cert: {e}",
                      "Install openssl; until then the agent serves plain HTTP (no pinning).")


def ensure_bundle(install_root: Path) -> Result:
    """Prefer the committed prebuilt dist; on-box build only as a fallback."""
    dist = dist_dir(install_root)
    if (dist / "index.html").exists():
        return Result("console", "ok", f"prebuilt SPA bundle present → {dist}")
    spa = install_root / SPA_DIR
    if not shutil.which("npm"):
        return Result("console", "warn", "SPA bundle missing and npm not installed",
                      "The agent runs fine (JSON/ops routes work); for the web UI, "
                      "install Node and run `npm ci && npm run build` in titan-console/.")
    cprint("  Building the console's pages (once)…", role="text_strong")
    for cmd in (["npm", "ci", "--no-audit", "--no-fund"], ["npm", "run", "build"]):
        if subprocess.run(cmd, cwd=spa).returncode != 0:
            return Result("console", "warn", f"`{' '.join(cmd)}` failed in titan-console/",
                          "Agent still runs; build the SPA later for the web UI.")
    return Result("console", "ok", f"SPA bundle built → {dist}")


def render_unit(*, install_root: Path, user: str, venv_python: str,
                port: int, api_base: str, bind_host: str) -> str:
    tmpl = TEMPLATE.read_text()
    return (tmpl
            .replace("{{USER}}", user)
            .replace("{{INSTALL_ROOT}}", str(install_root))
            .replace("{{VENV_PYTHON}}", venv_python)
            .replace("{{BIND_HOST}}", bind_host)
            .replace("{{PORT}}", str(port))
            .replace("{{API_BASE}}", api_base)
            .replace("{{DIST_DIR}}", str(dist_dir(install_root))))


def _primary_ip() -> str:
    """Best-effort primary outbound IPv4 (for the app-pairing hint). No traffic is sent — connecting a UDP socket
    just selects the kernel's default route source address. Returns "" if it can't be determined.
    """
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return ""
    finally:
        s.close()


def _sudo(cmd: list[str], *, explain: str) -> int:
    cprint(f"  [sudo] {explain}", role="warning")
    cprint(f"        $ sudo {' '.join(cmd)}", role="text_muted")
    return subprocess.run(["sudo", *cmd]).returncode


def _health_ok(port: int) -> bool:
    # The agent serves HTTPS (self-signed) by default; accept it on loopback. Fall back
    # to http for --no-tls deployments.
    import ssl as _ssl
    noverify = _ssl.create_default_context()
    noverify.check_hostname = False
    noverify.verify_mode = _ssl.CERT_NONE
    for url in (f"https://127.0.0.1:{port}/console/health",
                f"http://127.0.0.1:{port}/console/health"):
        try:
            kw = {"context": noverify} if url.startswith("https") else {}
            with urllib.request.urlopen(url, timeout=5, **kw) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            continue
    return False


def wait_for_console(port: int) -> bool:
    start = time.monotonic()
    while not (up := _health_ok(port)) and time.monotonic() - start < CONSOLE_WAIT_S:
        time.sleep(0.5)
    return up


def run_console_phase(state: dict, install_root: Path, *, user: str,
                      port: int = DEFAULT_PORT, api_base: str = "http://127.0.0.1:7777",
                      bind_host: str = "0.0.0.0") -> list[Result]:
    """Install + start the Console Agent. Default UI — always installed."""
    results: list[Result] = [ensure_token(), ensure_tls_cert(), ensure_bundle(install_root)]

    sys_python = shutil.which("python3") or "/usr/bin/python3"
    unit = render_unit(install_root=install_root, user=user, venv_python=sys_python,
                       port=port, api_base=api_base, bind_host=bind_host)
    tmp = install_root / "data" / f".{UNIT_NAME}.staged"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(unit)
    steps = [
        (["cp", str(tmp), str(UNIT_DEST)], f"install {UNIT_NAME}"),
        (["chmod", "644", str(UNIT_DEST)], "set unit perms 0644"),
        (["systemctl", "daemon-reload"], "reload systemd"),
        (["systemctl", "enable", UNIT_NAME], "start the console with the machine"),
        (["systemctl", "restart", UNIT_NAME], "start the console now"),
    ]
    for cmd, explain in steps:
        if _sudo(cmd, explain=explain) != 0:
            tmp.unlink(missing_ok=True)
            return results + [Result("console", "fail", f"`sudo {' '.join(cmd)}` failed",
                                     f"Check: journalctl -u {UNIT_NAME} -n 50 --no-pager")]
    tmp.unlink(missing_ok=True)
    state["console_enabled"] = True

    # A wildcard bind isn't a browsable URL — show loopback for the local browser,
    # and (below) the LAN/public IP for pairing the mobile app.
    exposed = bind_host in ("0.0.0.0", "::", "")
    display_host = "127.0.0.1" if exposed else bind_host

    if wait_for_console(port):
        results.append(Result("console", "ok",
                              f"Console Agent live at https://{display_host}:{port} "
                              f"(pinned TLS; stays up even if the Titan is down)"))
    else:
        results.append(Result("console", "warn",
                              f"unit started but :{port}/console/health not 200 yet",
                              f"Check: journalctl -u {UNIT_NAME} -n 50 --no-pager"))

    # Chat-path connectivity: TC² talks to the Titan API (:7777). Verify the chat
    # backend is reachable so the user can actually chat — not just load the UI.
    # (A full LLM round-trip needs inference configured + the Titan running.)
    if _titan_api_ok(api_base):
        results.append(Result("console_chat", "ok",
                              "chat backend reachable — the console can talk to your Titan"))
    else:
        results.append(Result("console_chat", "warn",
                              f"Titan API ({api_base}) not answering yet — chat works once the Titan is up",
                              "If you chose not to start it now: sudo systemctl start titan.service"))

    # Final guidance — where the user goes next to meet their Titan.
    cprint("", role="text")
    cprint("  ✔ Your Titan's console is ready.", role="success", bold=True)
    cprint(f"     Open it →  https://{display_host}:{port}  (self-signed — your browser will ask once)",
           role="text_strong")
    cprint("     Chat with your Titan there, and watch its identity, memory, and",
           role="text_muted")
    cprint("     growth. That console is your window into your sovereign Titan.",
           role="text_muted")
    if exposed:
        net_ip = _primary_ip()
        reach = f"https://{net_ip}:{port}" if net_ip else f"https://<this-VPS-IP>:{port}"
        cprint("", role="text")
        cprint(f"     📱 To pair the mobile app, open the console over the network at  {reach}",
               role="text_strong")
        cprint(f"        (open :{port} in your firewall / cloud security-group; the channel is",
               role="text_muted")
        cprint("         pinned TLS and every remote request needs your device key.)",
               role="text_muted")
    return results


def _titan_api_ok(api_base: str) -> bool:
    """True if the Titan API (the chat backend TC² talks to) answers /health."""
    try:
        with urllib.request.urlopen(f"{api_base}/health", timeout=5) as r:
            return r.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False
