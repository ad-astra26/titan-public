"""A stop signal is heard whatever Titan is doing in that instant."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# How the signal lands where an exception is dropped. "twice": so does what follows the first loss.
LANDINGS = textwrap.dedent("""
    import os, signal, sys, time, weakref
    out = sys.argv[1]
    def note(word):
        with open(out, "a") as f:
            f.write(word + "\\n")
    class Thing: pass
    def by_weakref(hold=0.0):
        def gone(_ref):
            os.kill(os.getpid(), signal.SIGTERM)
            end = time.monotonic() + hold
            while time.monotonic() < end: pass
        t = Thing(); r = weakref.ref(t, gone); del t
        return r
    def by_del():
        class Last:
            def __del__(self): os.kill(os.getpid(), signal.SIGTERM); sum(range(10))
        x = Last(); del x
    def by_twice():
        by_weakref()
        def gone(_ref):
            note("second landing")
            end = time.monotonic() + 0.6
            while time.monotonic() < end: pass
        t = Thing(); r = weakref.ref(t, gone); del t
        return r
    def by_hand():
        os.kill(os.getpid(), signal.SIGTERM); time.sleep(5)
    land = {"heard": by_hand, "weakref": by_weakref, "del": by_del, "twice": by_twice}[sys.argv[2]]
""")

MAIN = LANDINGS + textwrap.dedent("""
    import asyncio, runpy
    sys.argv = ["titan_hcl.py", "--server"]
    g = runpy.run_path("scripts/titan_hcl.py", run_name="titan_hcl_under_test")
    async def run(**_kw):
        try:
            land()
            note("went on")
            for _ in range(80): await asyncio.sleep(0.05)
            note("never stopped")
        finally:
            note("modules stopped")
    main = g["main"]
    main.__globals__.update(run=run, _acquire_pid_lock=lambda: True, _release_pid_lock=lambda: None)
    main()
""")

WORKER = LANDINGS + textwrap.dedent("""
    import queue
    from titan_hcl.core.worker_shutdown import register_shutdown_save
    from titan_hcl.orchestrator.core import _module_wrapper
    def entry(recv_queue, send_queue, name, config):
        register_shutdown_save(name, lambda: (time.sleep(0.4), note("saved")))
        land()
        note("went on")
        for _ in range(80):
            try: recv_queue.get(timeout=0.05)
            except queue.Empty: pass
        note("never stopped")
    _module_wrapper(entry, "stop_probe", queue.Queue(), queue.Queue(), {})
""")


def _run(tmp_path, program, landing):
    out = tmp_path / "words"
    env = {k: v for k, v in os.environ.items() if not k.startswith("TITAN_BUS")}
    env["PYTHONPATH"] = str(REPO)
    done = subprocess.run([sys.executable, "-c", program, str(out), landing], cwd=REPO, env=env,
                          start_new_session=True, capture_output=True, text=True, timeout=60)
    return (out.read_text().split() if out.exists() else []), done


def test_a_stop_that_was_heard_is_not_asked_again_while_he_saves(tmp_path):
    words, done = _run(tmp_path, WORKER, "heard")
    assert words == ["saved"], (words, done.stderr[-1500:])
    assert "asking again" not in done.stdout + done.stderr


@pytest.mark.parametrize("landing", ["weakref", "del", "twice"])
@pytest.mark.parametrize("program,last_word", [(MAIN, "modules stopped"), (WORKER, "saved")],
                         ids=["the main program", "a worker"])
def test_a_stop_signal_that_lands_in_a_cleanup_callback_still_stops_him(
        tmp_path, program, last_word, landing):
    words, done = _run(tmp_path, program, landing)
    words = " ".join(words)
    assert "went on" in words, f"the signal was not dropped, so this proves nothing: {words}\n{done.stderr[-1500:]}"
    assert last_word in words, (words, done.stderr[-1500:])
    assert "never stopped" not in words, f"asked to stop, he went on: {words}\n{done.stderr[-1500:]}"
    if landing == "twice":
        assert "second landing" in words
