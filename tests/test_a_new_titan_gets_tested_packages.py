"""A Titan is installed with exactly the packages that were tested, whenever that is."""
from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from scripts import lock_packages as lp
from scripts.setup_titan import manage, phases, preflight

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ran(monkeypatch):
    calls = []

    def run(cmd, **kw):
        calls.append([str(c) for c in cmd])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    return calls


@pytest.mark.parametrize("extra, lock", [("", "base"), ("[research]", "research")])
def test_the_installer_takes_the_list_and_nothing_else(ran, extra, lock):
    assert phases.pip_install_titan(Path("pip"), ROOT, extra=extra) == 0
    packages, titan = ran
    assert packages[packages.index("-r") + 1] == str(ROOT / "requirements" / f"{lock}.lock") and "--require-hashes" in packages
    assert "--no-deps" in titan and titan[titan.index("-e") + 1] == str(ROOT), "he himself, without looking for packages again"


def test_a_failed_list_is_a_failed_installation(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1 if "-r" in cmd else 0))
    assert phases.pip_install_titan(Path("pip"), ROOT) == 1


@pytest.mark.parametrize("there, lock", [(True, "research"), (False, "base")])
def test_an_upgrade_brings_what_is_installed_to_the_tested_state(ran, tmp_path, there, lock):
    """The research packages too, when he has them: half of a list is not the tested one."""
    site = tmp_path / "test_env" / "lib" / "python3.12" / "site-packages"
    (site / "unstructured").mkdir(parents=True) if there else site.mkdir(parents=True)
    manage.pip_install_titan(tmp_path / "test_env" / "bin" / "pip", tmp_path)
    assert any(c.endswith(f"requirements/{lock}.lock") for c in ran[0])


@pytest.mark.parametrize("lock, extras", lp.LOCKS.items())
def test_the_list_holds_everything_he_asks_for(lock, extras):
    from packaging.requirements import Requirement
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    text = (ROOT / "requirements" / f"{lock}.lock").read_text()
    have = lp.versions(text)
    wanted = [Requirement(r) for r in project["dependencies"] + [r for e in extras for r in project["optional-dependencies"][e]]]
    wrong = [str(r) for r in wanted if (not r.marker or r.marker.evaluate({"python_version": lp.PYTHON, "python_full_version": f"{lp.PYTHON}.3"}))
             and (lp.name(r.name) not in have or not r.specifier.contains(have[lp.name(r.name)], prereleases=True))]
    assert not wrong, f"run scripts/lock_packages.py: {wrong}"
    assert "greenlet" in have and have["torch"].endswith("+cpu")
    entries = re.split(r"\n(?=[A-Za-z0-9])", text.split("\n", 1)[1].strip())
    assert len(entries) == len(have) and all("--hash=sha256:" in e for e in entries), "each with its checksum"


def test_both_lists_say_the_same():
    base, research = (lp.versions((ROOT / "requirements" / f"{n}.lock").read_text()) for n in ("base", "research"))
    assert {n: v for n, v in base.items() if research.get(n) != v} == {}


@pytest.mark.parametrize("version, fine", [((3, 11), False), ((3, 12), True), ((3, 13), False)])
def test_only_the_python_the_list_is_for_is_let_in(monkeypatch, version, fine):
    from types import SimpleNamespace
    monkeypatch.setattr(preflight.sys, "version_info", SimpleNamespace(major=version[0], minor=version[1], micro=3))
    assert (preflight.check_python().severity == "ok") is fine
    assert re.search(rf'^PY_WANTED="{re.escape(lp.PYTHON)}"', (ROOT / "setup_titan.sh").read_text(), re.M)


def test_an_upgrade_on_another_python_touches_nothing(monkeypatch, tmp_path, capsys):
    (tmp_path / "test_env" / "lib" / "python3.11").mkdir(parents=True)
    touched = []
    monkeypatch.setattr(manage, "resolve_install_root", lambda: tmp_path)
    monkeypatch.setattr(manage, "_sudo", lambda *a, **k: touched.append(a))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: touched.append(a))
    assert manage.run_upgrade(tag="v9", build_rust=False) == 1 and not touched
    assert "3.12" in capsys.readouterr().out


@pytest.mark.parametrize("gb, says", [(4, "fail"), (6, "warn"), (8, "ok")])
def test_the_memory_he_needs(monkeypatch, tmp_path, gb, says):
    import builtins
    import io
    real = builtins.open
    monkeypatch.setattr(builtins, "open", lambda p, *a, **k: io.StringIO(f"MemTotal: {gb * 1024 * 1024 - 200000} kB\n") if p == "/proc/meminfo" else real(p, *a, **k))
    assert next(r for r in preflight.check_resources(tmp_path) if r.name == "ram").severity == says


#: Imported by his code, in no list, and why that is right.
NOT_IN_THE_LIST = {
    "arcengine": "the puzzle games are an extra of their own", "arc_agi": "the same", "tomli": "for Pythons older than ours",
    "pywa": "BUG-WHATSAPP-CAN-NEVER-START-20261227",
    "textual": "a nicer screen for the questions, for whoever installs it; the installer asks in plain text without it",
    "base58": "BUG-THE-KEY-OF-HIS-SAFETY-VERDICT-IS-HIS-NAME-20261227",
    "setup_titan": "ours, found by its folder", "resurrection": "ours, found by its folder",
}
#: What a package is called in the list, where this environment cannot tell because it is not installed.
CALLED = {"discord": "discord-py", "slack_bolt": "slack-bolt"}


def test_everything_his_code_imports_is_in_the_list():
    """Two that he needs (`pyarrow`, `based58`) were declared nowhere. On our machines they had come with something
    else; on a clean one which memories are awake was never written down, and only the log knew.
    """
    import ast
    import sys
    from importlib.metadata import packages_distributions
    belongs = packages_distributions()
    have = {n for lock in lp.LOCKS for n in lp.versions((ROOT / "requirements" / f"{lock}.lock").read_text())}
    files = [f for d in ("titan_hcl", "titan_console", "scripts/setup_titan") for f in (ROOT / d).rglob("*.py")]
    files += [ROOT / "scripts" / f"{n}.py" for n in ("titan_hcl", "titan_hcl_api", "guardian_hcl", "start_channels")]
    asked = {}
    for f in files:
        for n in ast.walk(ast.parse(f.read_text())):
            for module in [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module] if isinstance(n, ast.ImportFrom) and not n.level else []:
                asked.setdefault(module.split(".")[0], f"{f.relative_to(ROOT)}:{n.lineno}")
    asked = {m: where for m, where in asked.items() if m not in sys.stdlib_module_names and m not in {"titan_hcl", "titan_console", "scripts"}}
    assert len(asked) > 40
    missing = {m: where for m, where in asked.items() if m not in NOT_IN_THE_LIST
               and not have & {lp.name(d) for d in [*belongs.get(m, []), CALLED.get(m, m)]}}
    assert not missing, f"declare it in pyproject.toml, then scripts/lock_packages.py: {missing}"
    assert not set(NOT_IN_THE_LIST) - set(asked), "no longer imported: take it out"
