"""No test may change the machine it runs on: its services, its containers, its files as root."""
import pytest

from tests.test_no_test_reaches_a_live_titans_api_or_bus import _blamed, _run_probe

INNOCENT = "\ndef test_an_innocent_test_after_it():\n    assert True\n"
#: Every one is harmless if it gets through: the names belong to nobody.
CHANGES = {
    "sudo": 'subprocess.run(["sudo", "-n", "id"])',
    "sudo by its path": 'subprocess.run(["/usr/bin/sudo", "-n", "id"])',
    "a service": 'subprocess.run(["systemctl", "restart", "nobodys-9f3a.service"])',
    "a service after options": 'subprocess.run(["systemctl", "--no-ask-password", "stop", "nobodys-9f3a.service"])',
    "a container": 'subprocess.run(["docker", "rm", "-f", "nobodys-9f3a"])',
    "a line for the shell": 'subprocess.run("true && sudo -n id", shell=True)',
    "a script": 'subprocess.run(["bash", "-c", "cd / && sudo -n id"])',
    "a python child": 'subprocess.run([sys.executable, "-c", "import subprocess; subprocess.run([\'sudo\', \'-n\', \'id\'])"])',
}


@pytest.mark.parametrize("what", CHANGES)
def test_it_is_refused_and_the_test_is_named(tmp_path, what):
    probe = f"import subprocess, sys\n\ndef test_changes_it():\n    try:\n        {CHANGES[what]}\n    except Exception:\n        pass\n{INNOCENT}"
    out = _run_probe(tmp_path, probe)
    assert len(_blamed(out)) == 1 and "::test_changes_it" in _blamed(out)[0], out[-2500:]
    assert "would have changed this machine" in out


def test_looking_is_allowed_and_so_is_a_sudo_of_the_tests_own(tmp_path):
    out = _run_probe(tmp_path, '''import os, subprocess

def test_looks():
    subprocess.run(["sudo", "-n", "true"])
    subprocess.run(["bash", "-c", "sudo -n true"])
    subprocess.run(["systemctl", "is-active", "nobodys-9f3a.service"])
    subprocess.run(["systemctl", "--no-pager", "show", "nobodys-9f3a.service"], capture_output=True)

def test_brings_its_own(tmp_path):
    (tmp_path / "sudo").write_text("#!/bin/bash\\necho mine\\n"); (tmp_path / "sudo").chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    assert subprocess.run(["bash", "-c", "sudo x"], env=env, capture_output=True, text=True).stdout == "mine\\n"
''')
    assert _blamed(out) == [], out
