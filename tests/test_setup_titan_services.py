"""tests — research services (services.py) + the [research] pip install (phases._pip_install_research). Gates /
(offline). Every shell-out is mocked; the live SearXNG/health check is.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.setup_titan import phases
from scripts.setup_titan import services as svc
from scripts.setup_titan.modes import Mode


# ── run_services_phase: SearXNG + OCR ───────────────────────────

def _wire(monkeypatch, *, state="absent", apt_ok=True, docker=True, run_ok=True):
    """Fake host: container `state`, apt success, docker presence, docker-run success."""
    calls: list[list[str]] = []

    def fake_run(cmd, *, shell=False):
        calls.append(list(cmd))
        if cmd[:2] == ["sudo", "apt-get"] and not apt_ok:
            raise subprocess.CalledProcessError(1, cmd)
        if cmd[:2] == ["sudo", "docker"] and not run_ok:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(svc, "_run", fake_run)
    monkeypatch.setattr(svc, "_container_state", lambda name: state)
    monkeypatch.setattr(svc.shutil, "which",
                        lambda n: "/usr/bin/docker" if (n == "docker" and docker) else None)
    monkeypatch.setattr(svc, "_ensure_searxng_settings", lambda root: root / "searxng")
    return calls


def test_minimal_skips_services(tmp_path):
    out = svc.run_services_phase(tmp_path, minimal=True)
    assert len(out) == 1 and out[0].severity == "warn" and "minimal" in out[0].detail.lower()


def test_absent_installs_ocr_docker_and_runs_searxng(monkeypatch, tmp_path):
    calls = _wire(monkeypatch, state="absent")
    out = svc.run_services_phase(tmp_path)
    assert all(r.severity != "fail" for r in out)
    apt = [c for c in calls if c[:2] == ["sudo", "apt-get"]][0]
    for p in (*svc.OCR_APT_DEPS, "docker.io"):
        assert p in apt
    run = [c for c in calls if c[:3] == ["sudo", "docker", "run"]][0]      # nobody is in the docker group on a clean machine
    assert svc.SEARXNG_IMAGE in run and "127.0.0.1:8080:8080" in run        # docker opens a port past the firewall
    assert "--restart=unless-stopped" in run


def test_stopped_container_is_started_not_rerun(monkeypatch, tmp_path):
    calls = _wire(monkeypatch, state="stopped")
    svc.run_services_phase(tmp_path)
    docker = [c for c in calls if c[:2] == ["sudo", "docker"]]
    assert ["sudo", "docker", "start", svc.SEARXNG_CONTAINER] in docker
    assert not any("run" in c for c in docker)


def test_running_container_is_noop(monkeypatch, tmp_path):
    calls = _wire(monkeypatch, state="running")
    out = svc.run_services_phase(tmp_path)
    assert not any(c[:2] == ["sudo", "docker"] and ("run" in c or "start" in c) for c in calls)
    assert any(r.name == "searxng" and r.severity == "ok" and "already running" in r.detail for r in out)


def test_apt_failure_hard_blocks_before_docker(monkeypatch, tmp_path):
    calls = _wire(monkeypatch, state="absent", apt_ok=False)
    out = svc.run_services_phase(tmp_path)
    fail = [r for r in out if r.severity == "fail"]
    assert fail and fail[0].name == "services" and "--resume" in fail[0].remediation
    assert not any(c[:2] == ["sudo", "docker"] for c in calls)


def test_docker_missing_after_apt_blocks(monkeypatch, tmp_path):
    _wire(monkeypatch, state="absent", docker=False)
    out = svc.run_services_phase(tmp_path)
    fail = [r for r in out if r.severity == "fail"]
    assert fail and fail[-1].name == "searxng" and "docker not on PATH" in fail[-1].detail


def _with_titans_python(root):
    """The installation folder as the step before leaves it: his own Python, and the code."""
    (root / "test_env" / "bin").mkdir(parents=True)
    (root / "test_env" / "bin" / "python").symlink_to(sys.executable)
    (root / "scripts").symlink_to(Path(svc.__file__).resolve().parents[1])


def test_searxng_settings_json_format_and_stable_secret(tmp_path):
    _with_titans_python(tmp_path)
    cfg = svc._ensure_searxng_settings(tmp_path)
    body = (cfg / "settings.yml").read_text()
    assert "- json" in body and "secret_key" in body
    assert "base_url: http://localhost:8080/" in body
    first = body
    svc._ensure_searxng_settings(tmp_path)          # idempotent — secret unchanged
    assert (cfg / "settings.yml").read_text() == first


# ── _pip_install_research: [research] extra, CPU-only, --minimal-gated ─

def test_research_install_minimal_skips(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(phases, "pip_install_titan", lambda *a, **k: called.append(a) or 0)
    out = phases._pip_install_research(tmp_path / "pip", tmp_path, minimal=True)
    assert out[0].severity == "warn" and not called


def test_research_install_uses_cpu_index_and_extra(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(phases.subprocess, "run", lambda cmd, **k: captured.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    out = phases._pip_install_research(tmp_path / "pip", tmp_path, minimal=False)
    cmd = captured[0]
    assert "--extra-index-url" in cmd and phases.TORCH_CPU_INDEX in cmd   # never CUDA
    assert f"{tmp_path}[research]" in cmd                                  # the extra, editable
    assert out[0].severity == "ok"


def test_research_install_failure_is_fail_result(monkeypatch, tmp_path):
    monkeypatch.setattr(phases, "pip_install_titan", lambda *a, **k: 1)
    out = phases._pip_install_research(tmp_path / "pip", tmp_path, minimal=False)
    assert out[0].severity == "fail" and "[research]" in out[0].detail


# ── pyproject pin-drift guard (gate offline) ─────────────────

def test_research_pyproject_pins_match_t1_set():
    """"""
    import tomllib
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    with open(root / "pyproject.toml", "rb") as fh:
        cfg = tomllib.load(fh)
    base = cfg["project"]["dependencies"]
    research = cfg["project"]["optional-dependencies"]["research"]

    assert "html2text==2025.4.15" in base
    assert not any("html2text" in r for r in research)   # moved out of the extra
    assert "trafilatura==2.1.0" in base
    everything = base + [r for extra in cfg["project"]["optional-dependencies"].values() for r in extra]
    assert not [r for r in everything if "crawl4ai" in r or "playwright" in r]
    assert set(research) == {
        "unstructured[pdf,docx,pptx,xlsx]==0.21.5",
        "unstructured-inference==1.5.2",
        "onnxruntime==1.22.1",
        "nltk==3.9.3",
        "ollama==0.6.1",
    }


def test_research_pins_are_what_this_venv_actually_runs():
    """"""
    import importlib.metadata as md
    import re
    import tomllib
    from pathlib import Path
    with open(Path(__file__).resolve().parents[1] / "pyproject.toml", "rb") as fh:
        cfg = tomllib.load(fh)
    pins = list(cfg["project"]["optional-dependencies"]["research"])
    pins += [d for d in cfg["project"]["dependencies"] if d.startswith(("trafilatura==", "html2text=="))]
    assert len(pins) == 7
    installed = {}
    for spec in pins:
        name = re.split(r"[=\[]", spec)[0]
        try:
            installed[name] = md.version(name)
        except md.PackageNotFoundError:
            installed[name] = None
    if not any(installed.values()):
        pytest.skip("none of the [research] stack is installed in this environment (a --minimal install)")
    drift = {re.split(r"[=\[]", spec)[0]: (spec.split("==")[1], installed[re.split(r"[=\[]", spec)[0]])
             for spec in pins if installed[re.split(r"[=\[]", spec)[0]] != spec.split("==")[1]}
    assert not drift, f"pinned vs installed (None = missing): {drift}"
