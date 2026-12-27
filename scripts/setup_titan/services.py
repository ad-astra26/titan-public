"""research runtime services: OCR system deps + the SearXNG search service (9)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from .preflight import Result
from .ui import cprint

SEARXNG_IMAGE = "searxng/searxng:latest"
SEARXNG_CONTAINER = "searxng"
SEARXNG_PORT = 8080
#: With sudo: whoever installs is not in the `docker` group, and joining it would need a new login (and is as good as root).
DOCKER = ("sudo", "docker")
OCR_APT_DEPS = ("libmagic1", "poppler-utils", "tesseract-ocr")
# docker.io = the container runtime for SearXNG.
RUNTIME_APT_DEPS = ("docker.io",)


def _run(cmd, *, shell: bool = False) -> None:
    """Streamed (never capture-and-hang); raises CalledProcessError on failure."""
    subprocess.run(cmd, shell=shell, check=True)


def _capture(cmd) -> str:
    """Run a read-only probe; return stdout, or '' on any failure."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout if out.returncode == 0 else ""


def remove_search(install_root: Path) -> bool:
    """Take away his search service. Only his own: another program on this machine may have a container of the same
    name.
    """
    try:
        mounts = json.loads(_capture([*DOCKER, "inspect", "--format", "{{json .Mounts}}", SEARXNG_CONTAINER]) or "[]")
    except ValueError:
        return False
    if str(install_root / "searxng") not in [m.get("Source") for m in mounts]:
        return False
    _run([*DOCKER, "rm", "-f", SEARXNG_CONTAINER])
    return True


def _container_state(name: str) -> str:
    """'running' | 'stopped' | 'absent' for a docker container by name."""
    if name in _capture([*DOCKER, "ps", "--format", "{{.Names}}"]).split():
        return "running"
    if name in _capture([*DOCKER, "ps", "-a", "--format", "{{.Names}}"]).split():
        return "stopped"
    return "absent"


def _ensure_searxng_settings(install_root: Path) -> Path:
    """Write the SearXNG settings.yml (JSON format ON) once; keep the secret stable across re-runs (regenerating
    would needlessly churn CSRF tokens).
    """
    cfg_dir = install_root / "searxng"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    settings = cfg_dir / "settings.yml"
    if not settings.exists():
        # The ONE generator, run with Titan's own Python: it needs PyYAML, which the system's Python (this process) has not got. A
        # fresh install has no proxy credential, so the route is `reference`: the engines that answer a server address directly, and the
        # file holds nothing but the service's own key: the container may read it as its own user.
        env = {k: v for k, v in os.environ.items() if not k.endswith("PROXY_CREDENTIAL")}
        subprocess.run([str(install_root / "test_env" / "bin" / "python"), "-m", "scripts.setup_titan.searxng_settings",
                        "--out", str(settings), "--port", str(SEARXNG_PORT), "--readable"],
                       check=True, cwd=str(install_root), env=env)
    return cfg_dir


def run_services_phase(install_root: Path, *, minimal: bool = False) -> list[Result]:
    """Provision the research services. `--minimal` skips entirely (returns a warn, not a fail — the Titan still
    boots, web-search is just inert until set up). A real failure returns a 'fail' Result → the walker halts
    (resumable).
    """
    if minimal:
        return [Result("services", "warn",
                       "--minimal: research services (SearXNG + OCR deps) skipped — "
                       "knowledge_worker web-search stays inert until provisioned.",
                       "Re-run without --minimal (or set up SearXNG + pip install -e .[research] by hand).")]

    results: list[Result] = []

    # 1. OCR system deps + the docker runtime (explicit sudo).
    pkgs = (*OCR_APT_DEPS, *RUNTIME_APT_DEPS)
    cprint(f"  Installing OCR system deps + docker runtime (sudo apt-get): {', '.join(pkgs)}…",
           role="text_strong")
    try:
        _run(["sudo", "apt-get", "install", "-y", *pkgs])
    except subprocess.CalledProcessError as e:
        return [Result("services", "fail", f"apt install exited {e.returncode}",
                       f"Install manually: sudo apt-get install -y {' '.join(pkgs)}. Then re-run with --resume.")]
    results.append(Result("ocr+docker", "ok", f"installed {', '.join(pkgs)}"))

    if shutil.which("docker") is None:
        return results + [Result("searxng", "fail", "docker not on PATH after install",
                                 "Install it: sudo apt-get install -y docker.io. Then re-run with --resume.")]

    # 2. SearXNG settings (JSON format on) + idempotent container.
    try:
        cfg_dir = _ensure_searxng_settings(install_root)
    except (OSError, subprocess.CalledProcessError) as e:
        return results + [Result("searxng", "fail", f"its settings could not be written: {e}", "Then re-run with --resume.")]
    state = _container_state(SEARXNG_CONTAINER)
    if state == "running":
        results.append(Result("searxng", "ok",
                              f"already running ({SEARXNG_IMAGE}, :{SEARXNG_PORT})"))
        return results

    cprint(f"  Starting SearXNG ({SEARXNG_IMAGE}) on :{SEARXNG_PORT}…", role="text_strong")
    try:
        if state == "stopped":
            _run([*DOCKER, "start", SEARXNG_CONTAINER])
        else:
            _run([*DOCKER, "run", "-d", "--name", SEARXNG_CONTAINER,
                  "--restart=unless-stopped", "-p", f"127.0.0.1:{SEARXNG_PORT}:{SEARXNG_PORT}",
                  "-v", f"{cfg_dir}:/etc/searxng", SEARXNG_IMAGE])
    except subprocess.CalledProcessError as e:
        verb = "start" if state == "stopped" else "run"
        return results + [Result("searxng", "fail", f"docker {verb} exited {e.returncode}",
                                 f"Inspect docker output; check :{SEARXNG_PORT} is free + the image is "
                                 "pullable. Then re-run with --resume.")]
    results.append(Result("searxng", "ok",
                          f"SearXNG up ({SEARXNG_IMAGE}, :{SEARXNG_PORT}, JSON format on)"))
    return results
