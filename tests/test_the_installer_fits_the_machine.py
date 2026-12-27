"""What the first script installs is what the checks after it require, and the build takes no more memory than
the machine has.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from setup_titan import manage, phases, preflight  # noqa: E402


def test_every_program_the_checks_require_is_installed_by_the_first_script(monkeypatch):
    """"""
    required = []
    monkeypatch.setattr(preflight, "check_cmd", lambda name, hint, **k: required.append(name) or preflight.Result(name, "ok", ""))
    preflight.run_preflight(ROOT, phases.Mode.LOCAL)
    assert {"git", "rsync"} <= set(required), required
    script = (ROOT / "setup_titan.sh").read_text()
    installed = re.search(r"_root apt-get install -y (.*?)\n\s*\|\|", script, re.S)[1].replace("\\\n", " ").split()
    assert set(required) <= set(installed), sorted(set(required) - set(installed))


@pytest.mark.parametrize("cores, free_gb, jobs", [(16, 5, 5), (2, 3, 2), (4, 0, 1), (8, 30, 8)])
def test_no_more_compilers_than_the_memory_carries(tmp_path, cores, free_gb, jobs):
    (tmp_path / "meminfo").write_text(f"MemTotal: 99999999 kB\nMemAvailable: {free_gb * 1024 * 1024 + 10} kB\n")
    assert phases.compile_jobs(tmp_path / "meminfo", cores) == jobs


def test_a_machine_that_does_not_say_its_memory_gets_one_compiler(tmp_path):
    assert phases.compile_jobs(tmp_path / "none", 16) == 1


def test_first_installation_and_upgrade_install_the_same_way(monkeypatch, tmp_path):
    seen = []

    class Done:
        returncode = 0
    monkeypatch.setattr(phases.subprocess, "run", lambda cmd, **k: seen.append((cmd, k.get("env", {}))) or Done())
    phases.pip_install_titan(tmp_path / "pip", tmp_path)
    manage.pip_install_titan(tmp_path / "pip", tmp_path)
    first, upgrade = seen[:2], seen[2:]
    assert first == upgrade and phases.TORCH_CPU_INDEX in first[0][0]
    env, env2 = first[0][1], upgrade[0][1]
    assert env["CMAKE_BUILD_PARALLEL_LEVEL"] == env2["CMAKE_BUILD_PARALLEL_LEVEL"] == str(phases.compile_jobs())


#: These two run with Titan's own Python, after it is there: the question screen (the installer goes on without it) and the search settings.
WITH_TITANS_PYTHON = {"tui", "searxng_settings"}


@pytest.mark.parametrize("module", sorted(p.stem for p in (ROOT / "scripts" / "setup_titan").glob("*.py")))
def test_the_installer_needs_nothing_but_the_systems_python(module):
    """It runs before anything of his is installed. `-S`: Python without any installed package."""
    if module in WITH_TITANS_PYTHON:
        pytest.skip("runs with Titan's own Python")
    import subprocess
    r = subprocess.run([sys.executable, "-S", "-c", f"import importlib; importlib.import_module('scripts.setup_titan.{module}')"
                        if module != "__main__" else "import scripts.setup_titan.__main__"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-600:]


def test_nobody_calls_these_two_in_the_installers_own_process():
    callers = {}
    for path in (ROOT / "scripts" / "setup_titan").glob("*.py"):
        for name in re.findall(r"^\s*(?:from \.(\w+) import|from (?:\.|scripts\.setup_titan|setup_titan) import (\w+))", path.read_text(), re.M):
            hit = next(n for n in name if n)
            if hit in WITH_TITANS_PYTHON:
                callers.setdefault(hit, []).append(path.name)
    assert callers == {"tui": ["__main__.py"]}, callers


def test_without_questions_he_is_born_at_home(tmp_path):
    """`--default` chose the test network, where the maker's wallet is asked for: with nobody to answer, it could
    never succeed.
    """
    r = subprocess.run([sys.executable, "-m", "scripts.setup_titan", "install", "--default", "--dry-run"], cwd=ROOT, capture_output=True, text=True, timeout=120,
                       env={**os.environ, "HOME": str(tmp_path)})
    assert "LOCAL" in r.stdout and "DEVNET" not in r.stdout, r.stdout[-600:] + r.stderr[-300:]


def test_his_service_may_use_what_he_needs():
    """He runs about 1,800 threads and hundreds of open files. A machine's own default was 614 threads on the trial
    machine: parts of him ended with a KeyboardInterrupt in numpy and nothing said why.
    """
    from setup_titan.systemd_runner import render_unit
    unit = render_unit(install_root=Path("/home/somebody/titan"), titan_id="Nova", user="somebody")
    service = unit.split("[Service]")[1]
    assert int(re.search(r"^TasksMax=(\d+)$", service, re.M)[1]) >= 4096
    assert int(re.search(r"^LimitNOFILE=(\d+)$", service, re.M)[1]) >= 65536
    assert re.search(r"^Delegate=yes$", service, re.M), "the guardian brakes one part's memory in its own group"
    assert not re.search(r"\bSPEC\b|\bRFP|rFP|§|\bPhase [A-Z]\b|\bT[123]\b|titan-tN|\(W1", unit), "this file stands on a stranger's machine"
