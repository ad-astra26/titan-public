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
    assert str(tmp_path / "requirements" / "research.lock") in cmd
    assert out[0].severity == "ok"


def test_research_install_failure_is_fail_result(monkeypatch, tmp_path):
    monkeypatch.setattr(phases, "pip_install_titan", lambda *a, **k: 1)
    out = phases._pip_install_research(tmp_path / "pip", tmp_path, minimal=False)
    assert out[0].severity == "fail" and "[research]" in out[0].detail


# ── which packages the research extra is made of; their exact versions: tests/test_a_new_titan_gets_tested_packages.py ──

def test_research_extra_holds_the_document_readers_and_no_browser():
    """html2text is in BASE (load-bearing for the default fast scrape, not behind --minimal), beside trafilatura."""
    import re
    import tomllib
    from pathlib import Path
    with open(Path(__file__).resolve().parents[1] / "pyproject.toml", "rb") as fh:
        project = tomllib.load(fh)["project"]
    names = lambda specs: {re.split(r"[=<>\[~ ]", s)[0] for s in specs}
    extras = project["optional-dependencies"]
    assert names(extras["research"]) == {"unstructured", "unstructured-inference", "onnxruntime", "nltk", "ollama"}
    assert {"html2text", "trafilatura"} <= names(project["dependencies"])
    everything = names(project["dependencies"] + [r for e in extras.values() for r in e])
    assert not [n for n in everything if "crawl4ai" in n or "playwright" in n]
