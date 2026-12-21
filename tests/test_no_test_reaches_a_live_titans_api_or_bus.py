"""No test may dial a LIVE Titan — not its API port, not its bus or kernel socket."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DIALS_THE_API = ("import socket\n\n"
                 "def test_asks_the_titan_on_this_box():\n"
                 "    try:\n"
                 "        socket.create_connection(('127.0.0.1', 7777), timeout=2).close()   # clients swallow this too\n"
                 "    except Exception:\n"
                 "        pass\n\n"
                 "def test_an_innocent_test_after_it():\n    assert True\n")

DIALS_THE_API_BY_NAME = ("import socket\n\n"
                         "def test_asks_the_titan_on_this_box():\n"
                         "    s = socket.socket()\n"
                         "    s.settimeout(2)\n"
                         "    try:\n"
                         "        s.connect(('localhost', 7777))\n"
                         "    except Exception:\n"
                         "        pass\n"
                         "    finally:\n"
                         "        s.close()\n")

DIALS_THE_BUS = ("import socket\n\n"
                 "def test_joins_the_live_bus():\n"
                 "    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
                 "    try:\n"
                 "        s.connect('/tmp/titan_bus_T1.sock')\n"
                 "    except Exception:\n"
                 "        pass\n"
                 "    finally:\n"
                 "        s.close()\n\n"
                 "def test_an_innocent_test_after_it():\n    assert True\n")

DIALS_THE_KERNEL = DIALS_THE_BUS.replace("titan_bus_T1", "titan_kernel_T1")

TALKS_TO_ITS_OWN = ("import os, socket, tempfile\n\n"
                    "def test_serves_and_dials_a_port_of_its_own():\n"
                    "    srv = socket.socket(); srv.bind(('127.0.0.1', 0)); srv.listen(1)\n"
                    "    c = socket.create_connection(srv.getsockname(), timeout=2)\n"
                    "    c.close(); srv.close()\n\n"
                    "def test_serves_and_dials_a_bus_socket_of_its_own():\n"
                    "    path = os.path.join(tempfile.mkdtemp(), 'titan_bus_probe.sock')\n"
                    "    srv = socket.socket(socket.AF_UNIX); srv.bind(path); srv.listen(1)\n"
                    "    c = socket.socket(socket.AF_UNIX); c.connect(path)\n"
                    "    c.close(); srv.close()\n")


def _run_probe(tmp_path, source: str) -> str:
    proj = tmp_path / "proj"
    (proj / "tests").mkdir(parents=True)
    (proj / "titan_hcl").mkdir()
    (proj / "data").mkdir()
    (proj / "titan_hcl" / "config.toml").write_text("")
    shutil.copy(ROOT / "tests" / "conftest.py", proj / "tests" / "conftest.py")
    shutil.copy(ROOT / "pyproject.toml", proj / "pyproject.toml")
    (proj / "tests" / "test_probe.py").write_text(source)
    env = {k: v for k, v in os.environ.items() if k not in ("TITAN_SHM_ROOT", "TITAN_ID")}
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly", "tests/test_probe.py"],
        cwd=proj, capture_output=True, text=True, timeout=300, env={**env, "PYTHONPATH": str(ROOT)})
    return r.stdout + r.stderr


def _blamed(out: str) -> list:
    return [ln for ln in out.splitlines() if ln.startswith(("ERROR ", "FAILED "))]


def test_a_test_that_dials_the_live_api_port_FAILS_and_is_named(tmp_path):
    out = _run_probe(tmp_path, DIALS_THE_API)
    blamed = _blamed(out)
    assert len(blamed) == 1 and "::test_asks_the_titan_on_this_box" in blamed[0], out[-2500:]
    assert "a LIVE Titan's API port" in out and "127.0.0.1:7777" in out, out[-2500:]
    assert "2 passed, 1 error" in out, out[-1500:]              # the body ran, the teardown named it; the innocent is clean


def test_the_port_is_refused_under_the_name_localhost_too(tmp_path):
    out = _run_probe(tmp_path, DIALS_THE_API_BY_NAME)
    blamed = _blamed(out)
    assert len(blamed) == 1 and "::test_asks_the_titan_on_this_box" in blamed[0], out[-2500:]
    assert "a LIVE Titan's API port (localhost:7777)" in out, out[-2500:]


def test_a_test_that_dials_the_live_bus_socket_FAILS_and_is_named(tmp_path):
    out = _run_probe(tmp_path, DIALS_THE_BUS)
    blamed = _blamed(out)
    assert len(blamed) == 1 and "::test_joins_the_live_bus" in blamed[0], out[-2500:]
    assert "a LIVE Titan's bus or kernel socket" in out and "/tmp/titan_bus_T1.sock" in out, out[-2500:]
    assert "2 passed, 1 error" in out, out[-1500:]


def test_a_test_that_dials_the_live_kernel_socket_FAILS_and_is_named(tmp_path):
    out = _run_probe(tmp_path, DIALS_THE_KERNEL)
    blamed = _blamed(out)
    assert len(blamed) == 1 and "::test_joins_the_live_bus" in blamed[0], out[-2500:]
    assert "/tmp/titan_kernel_T1.sock" in out, out[-2500:]


def test_a_test_that_serves_and_dials_its_OWN_port_and_socket_is_left_alone(tmp_path):
    out = _run_probe(tmp_path, TALKS_TO_ITS_OWN)
    assert not _blamed(out) and "2 passed" in out, out[-2500:]


# ── a check MEANT for a running Titan is asked for, never stumbled into ──────────────────────────────────────

LIVE_CHECK = ("import socket\nimport pytest\n\n"
              "pytestmark = pytest.mark.live_titan\n\n"
              "def test_probes_the_running_titan():\n"
              "    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
              "    try:\n"
              "        s.connect('/tmp/titan_kernel_T1.sock')\n"
              "    except ConnectionRefusedError as e:\n"
              "        assert 'refused, nothing was sent' not in str(e), 'the guard refused an operator-requested check'\n"
              "    except OSError:\n"
              "        pass                       # no Titan on this box: that is fine, the guard let it try\n"
              "    finally:\n"
              "        s.close()\n")


def test_a_live_check_is_SKIPPED_unless_the_operator_asks_for_it(tmp_path, monkeypatch):
    monkeypatch.delenv("TITAN_LIVE_CHECK", raising=False)
    out = _run_probe(tmp_path, LIVE_CHECK)
    assert "1 skipped" in out and not _blamed(out), out[-2500:]


def test_a_live_check_RUNS_and_may_dial_when_the_operator_asks_for_it(tmp_path, monkeypatch):
    monkeypatch.setenv("TITAN_LIVE_CHECK", "1")
    out = _run_probe(tmp_path, LIVE_CHECK)
    assert "1 passed" in out and not _blamed(out), out[-2500:]


def test_the_two_modules_that_reached_T1_are_live_checks():
    """Both carry the marker; neither writes under data/."""
    for name in ("test_sovereignty.py", "test_dashboard_concurrency.py"):
        src = (ROOT / "tests" / name).read_text(encoding="utf-8")
        # the module-level ASSIGNMENT, not a mention in the docstring (the sabotage gate caught that reading)
        assert re.search(r"^pytestmark = .*pytest\.mark\.live_titan", src, re.M), (
            f"{name} would run against whatever Titan answers")
    assert '"data", "endurance_reports"' not in (ROOT / "tests" / "test_sovereignty.py").read_text(encoding="utf-8")


# ── a child process the guard cannot see: a REAL kernel booted under a live Titan's id ───────────────────────

_BOOTS_UNDER_A_LIVE_ID = re.compile(
    r"""titan_id\s*=\s*["']T1["']|["']--titan-id["']\s*,\s*["']T1["']""")


def test_no_test_boots_a_real_binary_under_a_live_titans_id():
    """The audit-hook guard cannot see a child process, so the rule is the shared-memory one: a test that starts a
    real process uses an id of ITS OWN.
    """
    offenders = []
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        if path.name == Path(__file__).name:
            continue
        src = path.read_text(encoding="utf-8")
        if "Popen(" not in src or ('"--titan-id"' not in src and "'--titan-id'" not in src):
            continue                  # does not START a process that takes an id (parsing the flag is not starting)
        for m in _BOOTS_UNDER_A_LIVE_ID.finditer(src):
            offenders.append(f"{path.name}:{src.count(chr(10), 0, m.start()) + 1}: {m.group(0)}")
    assert not offenders, ("a test starts a real Titan binary under the LIVE Titan's id — its children dial the "
                           "live sockets: " + "; ".join(offenders))
