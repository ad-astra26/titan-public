"""No test may signal a process it did not start, and the product does not kill by a number alone."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from types import SimpleNamespace

import pytest

from tests.test_no_test_reaches_a_live_titans_api_or_bus import _blamed, _run_probe

STRANGER = '''import os, signal, subprocess, sys

def stranger():
    """A process of a session of its own whose parent has gone: not ours any more."""
    out = subprocess.run(["sh", "-c", "setsid sleep 30 >/dev/null 2>&1 & echo $!"], capture_output=True, text=True)
    pid = int(out.stdout)
    for _ in range(200):
        try:
            if os.getpgid(pid) == pid: break
        except ProcessLookupError: pass
        import time; time.sleep(0.01)
    return pid

def alive(pid):
    import time; time.sleep(0.1)
    try:
        with open(f"/proc/{pid}/stat") as f: return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError: return False
'''

SIGNALS_A_STRANGER = STRANGER + '''
def test_sends_it():
    pid = stranger()
    try:
        SEND
    except Exception:                                       # the product swallows this too
        pass
    open("fate", "w").write("alive" if alive(pid) else "killed")

def test_an_innocent_test_after_it():
    assert open("fate").read() == "alive"
'''

SIGNALS_ITS_OWN = STRANGER + '''
import multiprocessing, time

def test_a_child_and_its_group_and_its_child():
    p = subprocess.Popen(["sh", "-c", "sleep 30 & echo $!; wait"], stdout=subprocess.PIPE, text=True, start_new_session=True)
    grandchild = int(p.stdout.readline())
    os.kill(grandchild, signal.SIGTERM)
    os.killpg(p.pid, signal.SIGKILL)
    assert p.wait(5) is not None
    q = subprocess.Popen(["sleep", "30"]); q.terminate(); assert q.wait(5) == -signal.SIGTERM
    m = multiprocessing.get_context("fork").Process(target=time.sleep, args=(30,)); m.start(); m.kill(); m.join(5)
    assert m.exitcode == -signal.SIGKILL

def test_itself_and_a_question_and_nobody():
    heard = []
    signal.signal(signal.SIGUSR1, lambda *_: heard.append(1))
    os.kill(os.getpid(), signal.SIGUSR1)
    assert heard
    os.kill(stranger(), 0)                                  # signal 0 only asks whether it is there
    try: os.kill(2_000_000_000, signal.SIGKILL)
    except ProcessLookupError: pass
'''


@pytest.mark.parametrize("send,said", [("os.kill(pid, signal.SIGKILL)", "os.kill"),
                                       ("os.killpg(os.getpgid(pid), signal.SIGKILL)", "os.killpg")])
def test_a_test_that_signals_a_stranger_FAILS_and_the_stranger_lives(tmp_path, send, said):
    out = _run_probe(tmp_path, SIGNALS_A_STRANGER.replace("SEND", send))
    blamed = _blamed(out)
    assert len(blamed) == 1 and "::test_sends_it" in blamed[0], out[-2500:]
    assert "did not start" in out and said in out, out[-2500:]
    assert "2 passed, 1 error" in out, out[-1500:]


def test_a_test_may_signal_what_it_started_and_itself(tmp_path):
    out = _run_probe(tmp_path, SIGNALS_ITS_OWN)
    assert "2 passed" in out and not _blamed(out), out[-2500:]


def test_a_worker_that_ended_is_not_killed_by_its_old_number():
    """The number of a worker that has ended may be somebody else's by now."""
    from titan_hcl.bus import DivineBus
    from titan_hcl.orchestrator import ModuleSpec, ModuleState, Orchestrator
    somebody_else = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        o = Orchestrator(DivineBus(), config={})
        o.register(ModuleSpec(name="ended", entry_fn=lambda *_: None, layer="L2"))
        info = o._modules["ended"]
        info.process = SimpleNamespace(pid=somebody_else.pid, is_alive=lambda: False, terminate=lambda: None,
                                       kill=lambda: None, join=lambda timeout=None: None, close=lambda: None)
        info.pid, info.state = somebody_else.pid, ModuleState.RUNNING
        o.stop("ended", reason="test", save_first=False)
        time.sleep(0.2)
        assert somebody_else.poll() is None, "stop() killed a process that is not its worker"
    finally:
        os.killpg(somebody_else.pid, signal.SIGKILL) if somebody_else.poll() is None else None
        somebody_else.wait(5)


def test_the_product_never_kills_group_one(monkeypatch):
    """``killpg(1)`` is every process of this user."""
    from unittest.mock import MagicMock
    from titan_hcl.orchestrator import Orchestrator
    sent = []
    monkeypatch.setattr(os, "killpg", lambda *a: sent.append(a))
    for number in (MagicMock(), None, 0, 1, True):
        Orchestrator._kill_group_of_a_living_worker(number)
    monkeypatch.setattr(os, "getpgid", lambda pid: 1 if pid else 77)
    Orchestrator._kill_group_of_a_living_worker(4242)
    assert not sent


def test_a_living_worker_with_a_group_of_its_own_is_killed_with_it():
    from titan_hcl.orchestrator import Orchestrator
    p = subprocess.Popen(["sh", "-c", "sleep 30 & echo $!; wait"], stdout=subprocess.PIPE, text=True,
                         start_new_session=True)
    child = int(p.stdout.readline())
    Orchestrator._kill_group_of_a_living_worker(p.pid)
    assert p.wait(5) == -signal.SIGKILL
    for _ in range(50):
        try:
            with open(f"/proc/{child}/stat") as f:
                if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return
        except FileNotFoundError:
            return
        time.sleep(0.05)
    raise AssertionError("the worker's child outlived it")
