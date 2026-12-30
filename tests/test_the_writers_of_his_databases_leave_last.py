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
        if len(sys.argv) > 3:       # the main program writes too, through clients of its own
            import sqlite3
            from tests.test_imw_end_to_end import _spawn_daemon
            from titan_hcl.persistence.config import IMWConfig
            from titan_hcl.persistence.writer_client import InnerMemoryWriterClient, get_client
            here = os.getcwd()
            cfg = IMWConfig.from_dict({"enabled": True, "mode": "canonical", "tables_canonical": ["t"], "socket_path": here + "/w.sock",
                                       "wal_path": here + "/w.wal", "journal_dir": here + "/journals", "db_path": here + "/w.db"})
            cfg.ensure_runtime_dirs()
            sqlite3.connect("w.db").execute("CREATE TABLE t (v INTEGER)").connection.commit()
            _spawn_daemon(cfg)
            mine = [get_client("events_teacher", cfg=cfg), InnerMemoryWriterClient(cfg, caller_name="observatory_db", _from_get_client=True)]
            def close(client, really=InnerMemoryWriterClient.close):
                really(client)
                if not any(c._thread.is_alive() for c in mine): modules.tell("let go", "main program")
            InnerMemoryWriterClient.close = close
        began = time.monotonic()
        count = o.stop_all(reason="test", drain_budget_s=float(sys.argv[2]))
        print("RESULT", json.dumps({"count": count, "took": time.monotonic() - began, "told": [json.loads(l) for l in open("told")],
              "alive": [n for n, i in o._modules.items() if i.process and i.process.is_alive()]}), flush=True)
        os._exit(0)
""")


def _full_stop(home: Path, slow: float, budget: float, main_program_writes: bool = False) -> dict:
    (home / "data").mkdir()
    (home / "shm").mkdir()
    (home / "titan_hcl").symlink_to(REPO / "titan_hcl")
    (home / "house.py").write_text(HOUSE)
    (home / "modules.py").write_text(MODULES)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TITAN_BUS")}
    env.update(PYTHONPATH=str(home), TITAN_DATA_DIR=str(home / "data"), TITAN_SHM_ROOT=str(home / "shm"), TITAN_ID="LAST", TITAN_KERNEL_TITAN_ID="LAST",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    done = subprocess.run([sys.executable, "house.py", str(slow), str(budget), *(["writes"] if main_program_writes else [])], cwd=home, env=env, capture_output=True, text=True,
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


def test_the_main_program_lets_go_of_the_writers_before_they_are_asked(tmp_path):
    """A writer waits 5 s for clients that have not left; the main program is one of them and nobody ends it before."""
    (tmp_path / "tests").symlink_to(REPO / "tests")
    r = _full_stop(tmp_path, slow=0.5, budget=20, main_program_writes=True)
    when = {(what, name): t for what, name, t in r["told"]}
    assert ("let go", "main program") in when, r["told"]
    assert when["ended", "slow"] < when["let go", "main program"] < when["asked", "keeper"]
