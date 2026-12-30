"""The door for a restart answers when the new process runs, and names it; it says so when nothing was restarted."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

SMALL = textwrap.dedent("""
    import queue, time
    def small_main(recv, send, name, config):
        from titan_hcl.core.module_state import BootPriority, ModuleStateWriter
        slot = ModuleStateWriter(module_name=name, layer="L2", boot_priority=BootPriority.OPTIONAL_POST_BOOT)
        slot.write_state("starting"); time.sleep(1.5)
        [slot.write_state(s) for s in ("booted", "running")]
        while True:
            try: m = recv.get(timeout=0.05)
            except queue.Empty: continue
            if m["type"] == "MODULE_SHUTDOWN": break
""")

HOUSE = textwrap.dedent("""
    import asyncio, importlib.util, json, os, sys, threading
    from types import SimpleNamespace

    if __name__ == "__main__":
        import small
        from titan_hcl.api import dashboard
        from titan_hcl.bus import DivineBus
        from titan_hcl.core.plugin import TitanHCL
        from titan_hcl.guardian_hcl_client import GuardianHCLClient
        from titan_hcl.orchestrator import ModuleSpec, Orchestrator
        spec = importlib.util.spec_from_file_location("main_program", sys.argv[2])
        main_program = importlib.util.module_from_spec(spec); spec.loader.exec_module(main_program)

        divine = DivineBus()
        o = Orchestrator(divine, config={})
        o.register(ModuleSpec(name="small", entry_fn=small.small_main, layer="L2", start_method="spawn", autostart=False, config={}))
        assert o.start("small", activate_deps=False) and o._wait_for_module_running("small", 30)
        old = o._modules["small"].pid
        main_program._start_lifecycle_subscriber(divine, o, threading.Event())

        said = []
        main = SimpleNamespace(guardian=GuardianHCLClient(divine), bus=SimpleNamespace(publish=said.append, flush=lambda timeout: None))
        class Bridge:
            async def request_async(self, src, dst, payload, timeout):
                await TitanHCL._handle_guardian_request(main, {"rid": "1", "src": src, "payload": payload})
                return said[-1]
        async def body(): return {}
        dashboard._RESTART_MODULE_ALLOWLIST = {"small"}
        dashboard._RESTART_AUDIT_LOG = "audit.log"
        if sys.argv[1] == "broken":
            open("small.py", "w").write("this is no python\\n")
        if sys.argv[1] == "slow":       # it starts for longer than the main program waits at a boot
            o._probe_wait_timeout_s = 0.5
        asked = SimpleNamespace(json=body, app=SimpleNamespace(state=SimpleNamespace(chat_bridge_bus=Bridge())))
        answer = asyncio.run(dashboard.post_v4_restart_module("small", asked, spawn=True))
        slot = o._ensure_module_state_reader_bank().read("small")
        print("RESULT", json.dumps({"code": answer.status_code, "answer": json.loads(answer.body), "old": old,
              "slot": [slot.pid, slot.state]}), flush=True)
        os._exit(0)
""")


def _ask_the_door(home: Path, new_code: str) -> dict:
    (home / "data").mkdir()
    (home / "shm").mkdir()
    (home / "titan_hcl").symlink_to(REPO / "titan_hcl")
    (home / "house.py").write_text(HOUSE)
    (home / "small.py").write_text(SMALL)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TITAN_BUS")}
    env.update(PYTHONPATH=str(home), TITAN_DATA_DIR=str(home / "data"), TITAN_SHM_ROOT=str(home / "shm"), TITAN_ID="DOOR", TITAN_KERNEL_TITAN_ID="DOOR",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    done = subprocess.run([sys.executable, "house.py", new_code, str(REPO / "scripts" / "titan_hcl.py")], cwd=home, env=env,
                          capture_output=True, text=True, timeout=110, start_new_session=True)
    said = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert said, (done.stdout + done.stderr)[-3500:]
    return json.loads(said[-1][7:])


def test_the_door_answers_when_the_new_process_runs_and_names_it(tmp_path):
    end = _ask_the_door(tmp_path, "good")
    assert end["code"] == 200, end
    told = end["answer"]["data"]
    assert told["pid"] != end["old"] and end["slot"] == [told["pid"], "running"], end
    assert told["process_alive"] is True


def test_the_door_says_when_nothing_was_restarted_and_why(tmp_path):
    end = _ask_the_door(tmp_path, "broken")
    assert end["code"] == 500 and "not_loaded" in end["answer"]["detail"], end
    assert end["slot"] == [end["old"], "running"]


def test_a_process_that_starts_slowly_is_waited_for(tmp_path):
    """In the lab his chat worker needed 23 s; the door said after 15 that nothing runs, and it ran."""
    end = _ask_the_door(tmp_path, "slow")
    assert end["code"] == 200, end
    assert end["answer"]["data"]["pid"] == end["slot"][0] != end["old"] and end["slot"][1] == "running"
