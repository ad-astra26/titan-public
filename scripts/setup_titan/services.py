"""research runtime services: OCR system deps + the SearXNG search service (9)."""
from __future__ import annotations

import secrets
import shutil
import subprocess
from pathlib import Path

from .preflight import Result
from .ui import cprint

SEARXNG_IMAGE = "searxng/searxng:latest"
SEARXNG_CONTAINER = "searxng"
SEARXNG_PORT = 8080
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


def _container_state(name: str) -> str:
    """'running' | 'stopped' | 'absent' for a docker container by name."""
    if name in _capture(["docker", "ps", "--format", "{{.Names}}"]).split():
        return "running"
    if name in _capture(["docker", "ps", "-a", "--format", "{{.Names}}"]).split():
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
        # The ONE generator (scripts/setup_titan/searxng_settings.py). A fresh install has no proxy credential, so the
        # route is `reference`: the engines that answer a server address directly. World-readable on purpose: the
        # container reads it as its own user, and without a credential it holds nothing but the service's own key.
        from scripts.setup_titan import searxng_settings as _render
        _render.write(settings, _render.settings(secret_key=secrets.token_hex(32), credential=None,
                                                 port=SEARXNG_PORT), mode=0o644)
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
                                 "Ensure docker.io installed + your user can run docker "
                                 "(sudo usermod -aG docker $USER; re-login). Then re-run with --resume.")]

    # 2. SearXNG settings (JSON format on) + idempotent container.
    cfg_dir = _ensure_searxng_settings(install_root)
    state = _container_state(SEARXNG_CONTAINER)
    if state == "running":
        results.append(Result("searxng", "ok",
                              f"already running ({SEARXNG_IMAGE}, :{SEARXNG_PORT})"))
        return results

    cprint(f"  Starting SearXNG ({SEARXNG_IMAGE}) on :{SEARXNG_PORT}…", role="text_strong")
    try:
        if state == "stopped":
            _run(["docker", "start", SEARXNG_CONTAINER])
        else:
            _run(["docker", "run", "-d", "--name", SEARXNG_CONTAINER,
                  "--restart=unless-stopped", "-p", f"{SEARXNG_PORT}:{SEARXNG_PORT}",
                  "-v", f"{cfg_dir}:/etc/searxng", SEARXNG_IMAGE])
    except subprocess.CalledProcessError as e:
        verb = "start" if state == "stopped" else "run"
        return results + [Result("searxng", "fail", f"docker {verb} exited {e.returncode}",
                                 f"Inspect docker output; check :{SEARXNG_PORT} is free + the image is "
                                 "pullable. Then re-run with --resume.")]
    results.append(Result("searxng", "ok",
                          f"SearXNG up ({SEARXNG_IMAGE}, :{SEARXNG_PORT}, JSON format on)"))
    return results
