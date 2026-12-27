"""After `uninstall`, and even after `--purge`, his search service ran on and came back with every start of the
machine. A container of the same name that belongs to somebody else is not touched.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from setup_titan import manage, services  # noqa: E402


@pytest.fixture
def uninstall(tmp_path, monkeypatch):
    """uninstall(folder of the container's settings, or None for no container) → what docker was asked to do"""
    root = tmp_path / "titan"
    (root / "data").mkdir(parents=True)
    monkeypatch.setattr(manage, "resolve_install_root", lambda: root)
    monkeypatch.setattr(manage, "resolve_install_titan_id", lambda _r: "titan")
    monkeypatch.setattr(manage, "_sudo", lambda cmd, **_k: subprocess.CompletedProcess(cmd, 0))

    def run(settings):
        done = []
        monkeypatch.setattr(services, "_capture", lambda cmd: "" if settings is None else json.dumps([{"Source": str(settings), "Destination": "/etc/searxng"}]))
        monkeypatch.setattr(services, "_run", lambda cmd, **_k: done.append(" ".join(cmd)))
        assert manage.run_uninstall(purge=False) == 0
        return done
    run.root = root
    return run


def test_his_search_service_goes_with_him(uninstall):
    assert uninstall(uninstall.root / "searxng") == ["sudo docker rm -f searxng"]


def test_somebody_elses_search_service_stays(uninstall):
    assert uninstall("/srv/other/searxng") == []


def test_without_one_nothing_is_asked(uninstall):
    assert uninstall(None) == []


def test_what_he_says_comes_in_the_order_it_happened():
    """Into a file or a pipe Python keeps its own lines back, and those of the programs it calls overtake them: a log
    ended with "stop Titan".
    """
    code = ("import sys, subprocess; sys.path.insert(0, 'scripts'); from setup_titan import __main__ as m; m.build_parser = lambda: type('P', (), {'parse_args': "
            "lambda s, a: type('A', (), {'func': staticmethod(lambda a: print('first') or subprocess.call(['echo', 'second']))})()})(); m.main([])")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True).stdout.split() == ["first", "second"]
