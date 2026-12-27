"""What the first script installs is what the checks after it require, and the build takes no more memory than
the machine has.
"""
from __future__ import annotations

import re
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
    (first, env), (upgrade, env2) = seen
    assert first == upgrade and phases.TORCH_CPU_INDEX in first
    assert env["CMAKE_BUILD_PARALLEL_LEVEL"] == env2["CMAKE_BUILD_PARALLEL_LEVEL"] == str(phases.compile_jobs())
