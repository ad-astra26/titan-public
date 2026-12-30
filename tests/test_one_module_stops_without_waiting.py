"""One module is asked once to end; that it has ended is the answer."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

HOUSE = textwrap.dedent("""
    import json, os, sys, time
    from titan_hcl import bus
    from titan_hcl.bus import DivineBus, make_msg
    from titan_hcl.orchestrator import ModuleSpec, Orchestrator
    from titan_hcl.orchestrator import core

    def one_that_hangs_while_it_saves(recv, send, name, config):
        from titan_hcl.core.worker_shutdown import register_shutdown_save
        register_shutdown_save(name, lambda: time.sleep(60))
        open("ready", "w").close()
        while True: time.sleep(0.05)

    def until(true, seconds=40):
        end = time.monotonic() + seconds
        while not true():
            assert time.monotonic() < end, "it never came to this point"
            time.sleep(0.02)

    if __name__ == "__main__":
        what = sys.argv[1]
        divine = DivineBus()
        asked = []
        publish = divine.publish
        divine.publish = lambda m, *a, **k: (asked.append((m["type"], m["dst"])), publish(m, *a, **k))[1]
        o = Orchestrator(divine, config={})
        if what == "mind":
            from titan_hcl.modules.mind_worker import mind_worker_main as entry
        else:
            entry = one_that_hangs_while_it_saves
        o.register(ModuleSpec(name="mind", entry_fn=entry, layer="L1", start_method="spawn", autostart=False,
                              config={"titan_id": "ENDS", "data_dir": "./data"}))
        assert o.start("mind", activate_deps=False)
        old = o._modules["mind"].pid
        if what == "mind":
            divine.publish(make_msg(bus.FILTER_DOWN, "spirit", "mind", {"multipliers": [1.1, 1.2, 1.3, 1.4, 1.5]}))
            time.sleep(0.2)                            # the queue has a thread that carries the message over
            until(lambda: o._modules["mind"].queue.empty())
            time.sleep(0.5)                            # taken out; now it is worked on
            assert not os.path.exists("data/mind_state.json"), "it saved by itself, so this proves nothing about its end"
        else:
            until(lambda: os.path.exists("ready"))
        began = time.monotonic()
        o.stop("mind", reason="test")
        took = time.monotonic() - began
        there = os.path.exists(f"/proc/{old}")
        print("RESULT", json.dumps({"took": took, "there": there, "asked": [t for t, to in asked if to == "mind"],
              "saved": json.load(open("data/mind_state.json")) if os.path.exists("data/mind_state.json") else None}), flush=True)
        os._exit(0)
""")


def _stop(home: Path, what: str, **env) -> dict:
    (home / "data").mkdir()
    (home / "shm").mkdir()
    (home / "titan_hcl").symlink_to(REPO / "titan_hcl")
    (home / "house.py").write_text(HOUSE)
    clean = {k: v for k, v in os.environ.items() if not k.startswith("TITAN_BUS")}
    clean.update(PYTHONPATH=str(home), TITAN_DATA_DIR=str(home / "data"), TITAN_SHM_ROOT=str(home / "shm"), TITAN_ID="ENDS", TITAN_KERNEL_TITAN_ID="ENDS",
                 PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", **env)
    done = subprocess.run([sys.executable, "house.py", what], cwd=home, env=clean, capture_output=True, text=True, timeout=110,
                          start_new_session=True)
    said = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert said, (done.stdout + done.stderr)[-3000:]
    return json.loads(said[-1][7:])


def test_a_module_is_away_at_once_and_has_saved_what_it_learned(tmp_path):
    end = _stop(tmp_path, "mind")
    assert end["saved"] and end["saved"]["severity_multipliers"] == [1.1, 1.2, 1.3, 1.4, 1.5]
    assert not end["there"]
    assert end["asked"].count("MODULE_SHUTDOWN") == 1 and "SAVE_NOW" not in end["asked"], end["asked"]
    assert end["took"] < 5, f"it was away only after {end['took']:.1f} s"


def test_a_module_that_hangs_while_it_saves_is_ended_after_its_limit(tmp_path):
    end = _stop(tmp_path, "hangs")
    assert not end["there"]
    assert 14 < end["took"] < 20, end["took"]
