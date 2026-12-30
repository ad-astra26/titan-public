"""At a full stop the writers of the databases leave last: whoever still saves finds them at work."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

MODULES = textwrap.dedent("""
    import json, os, queue, time
    def tell(what, name):
        with open("told", "a") as f: f.write(json.dumps([what, name, time.monotonic()]) + "\\n")
    def small_main(recv, send, name, config):
        from titan_hcl.core.worker_shutdown import register_shutdown_save
        def save():
            tell("asked", name); time.sleep(config["saves"]); tell("ended", name)
        register_shutdown_save(name, save)
        tell("runs", name)
        while True:
            try: recv.get(timeout=0.05)
            except queue.Empty: pass
""")

HOUSE = textwrap.dedent("""
    import json, os, sys, time
    if __name__ == "__main__":
        import modules
        from titan_hcl.bus import DivineBus
        from titan_hcl.orchestrator import ModuleSpec, Orchestrator
        from titan_hcl.orchestrator import core
        core.STOP_ALL_SAVE_WINDOW_S = 0.2
        o = Orchestrator(DivineBus(), config={})
        for name, saves, writes in (("keeper", 0.1, True), ("slow", float(sys.argv[1]), False), ("quick", 0.1, False)):
            o.register(ModuleSpec(name=name, entry_fn=modules.small_main, layer="L2", start_method="spawn", autostart=False,
                                  config={"saves": saves}, writes_for_others=writes))
            assert o.start(name, activate_deps=False)
        end = time.monotonic() + 40
        while not os.path.exists("told") or open("told").read().count("runs") < 3:
            assert time.monotonic() < end; time.sleep(0.05)
        began = time.monotonic()
        count = o.stop_all(reason="test", drain_budget_s=float(sys.argv[2]))
        print("RESULT", json.dumps({"count": count, "took": time.monotonic() - began, "told": [json.loads(l) for l in open("told")],
              "alive": [n for n, i in o._modules.items() if i.process and i.process.is_alive()]}), flush=True)
        os._exit(0)
""")


def _full_stop(home: Path, slow: float, budget: float) -> dict:
    (home / "data").mkdir()
    (home / "shm").mkdir()
    (home / "titan_hcl").symlink_to(REPO / "titan_hcl")
    (home / "house.py").write_text(HOUSE)
    (home / "modules.py").write_text(MODULES)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TITAN_BUS", "TITAN_DATA_DIR"))}
    env.update(PYTHONPATH=str(home), TITAN_SHM_ROOT=str(home / "shm"), TITAN_ID="LAST", TITAN_KERNEL_TITAN_ID="LAST",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    done = subprocess.run([sys.executable, "house.py", str(slow), str(budget)], cwd=home, env=env, capture_output=True, text=True,
                          timeout=110, start_new_session=True)
    said = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert said, (done.stdout + done.stderr)[-3500:]
    return json.loads(said[-1][7:])


def test_a_writer_is_asked_to_end_only_when_all_others_have_ended(tmp_path):
    end = _full_stop(tmp_path, slow=2.0, budget=30.0)
    at = {(what, name): when for what, name, when in end["told"]}
    assert at["asked", "keeper"] >= at["ended", "slow"], end
    assert ("ended", "keeper") in at and end["count"] == 3 and end["alive"] == []


def test_a_module_that_never_ends_leaves_the_writers_their_time(tmp_path):
    """The whole stop has one limit. Whoever uses it up is ended by force, before the writers' turn, never instead of
    it.
    """
    end = _full_stop(tmp_path, slow=60.0, budget=14.0)
    assert ["ended", "keeper"] in [t[:2] for t in end["told"]], end
    assert end["alive"] == [] and end["took"] < 16.0, end


def test_every_writer_of_his_databases_is_known_as_one():
    from titan_hcl.bus import DivineBus
    from titan_hcl.module_catalog import build_catalog
    from titan_hcl.orchestrator import Orchestrator
    from titan_hcl.persistence_entry import imw_main
    bus = DivineBus()
    o = Orchestrator(bus, config={})
    build_catalog(bus, o, titan_id="T_WRITERS")
    specs = {n: i.spec for n, i in o._modules.items()}
    writers = {n for n, s in specs.items() if s.entry_fn is imw_main}
    assert len(writers) == 5 and writers == {n for n, s in specs.items() if s.writes_for_others}
