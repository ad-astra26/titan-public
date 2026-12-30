"""A module is renewed: the new process waits until the old one has saved and ended; only then it reads."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# A small module. It takes long to load, holds the house while it lives, knows what it was taught and saves it at its end.
SMALL = textwrap.dedent("""
    import fcntl, json, os, queue, time
    time.sleep(LOADS)
    def tell(what, **more):
        with open("told", "a") as f: f.write(json.dumps({"what": what, "pid": os.getpid(), "at": time.monotonic(), **more}) + "\\n")
    def small_main(recv, send, name, config):
        from titan_hcl.core.module_state import BootPriority
        from titan_hcl.core.module_state import ModuleStateWriter
        from titan_hcl.core.worker_shutdown import register_shutdown_save
        door = open("house", "w")
        try: fcntl.flock(door, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: tell("two owners")
        knows = json.load(open("knows")) if os.path.exists("knows") else []
        tell("reads", knows=knows)
        def save():
            time.sleep(SAVES)
            json.dump(knows, open("knows", "w")); tell("saved")
        register_shutdown_save(name, save)
        slot = ModuleStateWriter(module_name=name, layer="L2", boot_priority=BootPriority.OPTIONAL_POST_BOOT)
        [slot.write_state(s) for s in ("starting", "booted", "running")]
        while True:
            try: m = recv.get(timeout=0.05)
            except queue.Empty: continue
            if m["type"] == "LEARN": knows.append(m["payload"]["word"]); tell("learned")
            if m["type"] == "MODULE_SHUTDOWN": break
""")

HOUSE = textwrap.dedent("""
    import asyncio, json, os, sys, time
    from titan_hcl.bus import DivineBus, make_msg
    from titan_hcl.orchestrator import ModuleSpec, Orchestrator

    def told(): return [json.loads(l) for l in open("told")] if os.path.exists("told") else []
    def until(true, seconds=40):
        end = time.monotonic() + seconds
        while not true():
            assert time.monotonic() < end, "it never came to this point"
            time.sleep(0.02)

    if __name__ == "__main__":
        way, new_code = sys.argv[1], sys.argv[2]
        import small
        divine = DivineBus()
        o = Orchestrator(divine, config={})
        o.register(ModuleSpec(name="small", entry_fn=small.small_main, layer="L2", start_method="spawn", autostart=False, config={}))
        assert o.start("small", activate_deps=False)
        old = o._modules["small"].pid
        assert o._wait_for_module_running("small", 30)
        divine.publish(make_msg("LEARN", "maker", "small", {"word": "wonder"}))
        until(lambda: any(t["what"] == "learned" for t in told()))
        if new_code == "broken":
            open("small.py", "w").write("this is no python\\n")
        began = time.monotonic()
        if way == "restart": answer = o.restart_module("small", reason="test")
        else: answer = asyncio.run(o.reload_module("small", timeout_s=30.0))
        info = o._modules["small"]
        if new_code != "broken":
            until(lambda: sum(t["what"] == "reads" for t in told()) == 2)
        print("RESULT", json.dumps({"answer": answer, "old": old, "now": info.pid, "alive": bool(info.process and info.process.is_alive()),
              "state": info.state.value, "told": told(), "took": time.monotonic() - began}), flush=True)
        os._exit(0)
""")


def _exchange(home: Path, way: str, new_code: str = "good", loads: float = 0.0, saves: float = 0.3) -> dict:
    (home / "data").mkdir()
    (home / "shm").mkdir()
    (home / "titan_hcl").symlink_to(REPO / "titan_hcl")
    (home / "house.py").write_text(HOUSE)
    (home / "small.py").write_text(SMALL.replace("LOADS", str(loads)).replace("SAVES", str(saves)))
    env = {k: v for k, v in os.environ.items() if not k.startswith("TITAN_BUS")}
    env.update(PYTHONPATH=str(home), TITAN_DATA_DIR=str(home / "data"), TITAN_SHM_ROOT=str(home / "shm"), TITAN_ID="ENDS", TITAN_KERNEL_TITAN_ID="ENDS",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    done = subprocess.run([sys.executable, "house.py", way, new_code], cwd=home, env=env, capture_output=True, text=True,
                          timeout=110, start_new_session=True)
    said = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert said, (done.stdout + done.stderr)[-3500:]
    return json.loads(said[-1][7:])


@pytest.mark.parametrize("way", ["restart", "reload"])
def test_the_new_process_reads_what_the_old_one_has_just_saved(tmp_path, way):
    end = _exchange(tmp_path, way, saves=2.5)
    order = [(t["what"], t["pid"] == end["old"]) for t in end["told"]]
    assert order == [("reads", True), ("learned", True), ("saved", True), ("reads", False)], order
    assert end["told"][-1]["knows"] == ["wonder"]
    assert end["alive"] and end["now"] != end["old"]


@pytest.mark.parametrize("way", ["restart", "reload"])
def test_he_is_away_only_while_the_old_one_saves_and_the_new_one_reads(tmp_path, way):
    end = _exchange(tmp_path, way, loads=3.0)
    saved, reads = (t["at"] for t in end["told"][-2:])
    assert reads - saved < 1.0, f"{reads - saved:.1f} s between the last breath of the old one and the first of the new one"


@pytest.mark.parametrize("way", ["restart", "reload"])
def test_code_that_cannot_be_loaded_leaves_the_old_one_at_work(tmp_path, way):
    end = _exchange(tmp_path, way, new_code="broken")
    assert end["alive"] and end["now"] == end["old"] and end["state"] == "running", end
    assert [t["what"] for t in end["told"]] == ["reads", "learned"], end["told"]
    assert end["answer"].get("ok") is not True and end["answer"].get("status") != "ready", end["answer"]
