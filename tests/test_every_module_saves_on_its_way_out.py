"""Whatever ends a module, a message or a signal alone, it has saved what it learned a moment before."""
import ast
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

HOUSE = textwrap.dedent("""
    import importlib, json, os, queue, signal, sys, threading, time
    name, worker, lesson, kept = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), json.loads(sys.argv[4])
    from titan_hcl.core import worker_bus_bootstrap
    from titan_hcl.orchestrator.core import _module_wrapper
    from titan_hcl.persistence.config import IMWConfig
    worker_bus_bootstrap.setup_worker_bus = lambda name, recv, send, *a, **k: (recv, send, None)
    IMWConfig.from_titan_config = classmethod(lambda cls, *a, **k: cls.from_dict({"enabled": False, "mode": "disabled"}))

    class Door(queue.Queue):
        asked = 0
        def get(self, *a, **k):
            if threading.current_thread() is not threading.main_thread():
                time.sleep(0.05); raise queue.Empty
            Door.asked += 1
            if Door.asked <= len(lesson):
                return lesson[Door.asked - 1]
            if Door.asked == len(lesson) + 3:
                # Whatever stands there was saved earlier; only what the end itself writes counts.
                for f in kept:
                    if os.path.exists(f): os.remove(f)
                print("ended by signal", flush=True)
                os.kill(os.getpid(), signal.SIGTERM); time.sleep(5)
            time.sleep(0.02); raise queue.Empty
        def get_nowait(self): return self.get()

    module = importlib.import_module("titan_hcl.modules." + worker)
    if worker == "social_worker":       # it does its work only when the settings say so, and a clean copy has none
        read = module.get_params
        module.get_params = lambda section: {**read(section), **({"social_worker_enabled": True} if section == "microkernel" else {})}
    try: _module_wrapper(getattr(module, worker + "_main"), name, Door(), queue.Queue(), {"titan_id": "ENDS", "data_dir": "./data"})
    finally: os._exit(0)
""")


def _end_by_signal(home: Path, name: str, worker: str, kept: list, lesson=(), before=None, alone=True):
    """The worker in a house of its own: his code, an empty `data/`, a shared memory of its own."""
    (home / "data").mkdir()
    (home / "shm").mkdir()
    for file, content in (before or {}).items():
        (home / file).write_text(content)
    (home / "titan_hcl").symlink_to(REPO / "titan_hcl")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TITAN_BUS")}
    env.update(PYTHONPATH=str(home), TITAN_DATA_DIR=str(home / "data"), TITAN_SHM_ROOT=str(home / "shm"), TITAN_ID="ENDS", TITAN_KERNEL_TITAN_ID="ENDS", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    done = subprocess.run([sys.executable, "-c", HOUSE, name, worker, json.dumps(list(lesson)), json.dumps(kept)], cwd=home, env=env,
                          capture_output=True, text=True, timeout=120, start_new_session=True)
    words = done.stdout + done.stderr
    assert not alone or "ended by signal" in words, f"{worker} never reached its loop, so this proves nothing:\n{words[-2500:]}"
    return words


@pytest.mark.parametrize("name,worker,kept", [
    ("hormonal_module", "hormonal_worker", ["data/hormonal_state.json"]),
    ("ns_module", "ns_worker", ["data/ns_worker_state.json"]),
    ("neuromod_module", "neuromod_worker", ["data/neuromodulator/neuromodulator_state.json"]),
    ("body", "body_worker", ["data/body_state.json"]),
    ("emot_cgn", "emot_cgn_worker", ["data/emot_cgn/primitive_grounding.json", "data/emot_cgn/observation_buffer.npz"]),
    ("meta_teacher", "meta_teacher_worker", ["data/meta_teacher/adoption_metrics.json", "data/meta_teacher/teacher_counters.json"]),
    ("language", "language_worker", ["data/teacher_state.json"]),
    ("social_worker", "social_worker", ["data/social_pressure_state.json"]),
    ("outer_interface_worker", "outer_interface_worker", ["data/outer_interface_state.json"]),
    ("self_reflection_worker", "self_reflection_worker", ["data/prediction/novelty_state.json"]),
    ("cognitive_worker", "cognitive_worker", ["data/reasoning/reasoning_totals.json"]),
], ids=lambda v: v if isinstance(v, str) and v.endswith("_worker") else "")
def test_a_module_that_is_ended_by_a_signal_has_saved(tmp_path, name, worker, kept):
    words = _end_by_signal(tmp_path, name, worker, kept)
    missing = [f for f in kept if not (tmp_path / f).exists()]
    assert not missing, f"{worker} left without saving {missing}\n{words[-2500:]}"
    assert "save FAILED" not in words, words[-2500:]


def test_what_it_learned_a_moment_before_is_in_what_it_saved(tmp_path):
    lesson = {"type": "FILTER_DOWN", "src": "spirit", "dst": "all", "payload": {"multipliers": [1.1, 1.2, 1.3, 1.4, 1.5]}}
    _end_by_signal(tmp_path, "mind", "mind_worker", ["data/mind_state.json"], [lesson])
    assert json.loads((tmp_path / "data/mind_state.json").read_text())["severity_multipliers"] == [1.1, 1.2, 1.3, 1.4, 1.5]


def test_a_module_that_ends_before_it_did_anything_keeps_what_it_knew(tmp_path):
    """`expression_worker` reads his crossings at the first use; ended before that, it wrote "nothing" over them."""
    file = "data/edge_detector_state.json"
    knew = {"composite_meta_cgn": {"crossed": {"social": True}, "seen": ["social"], "max": {"social": 0.8}}, "coherence_gain": {"seen": ["a"]}}
    words = _end_by_signal(tmp_path, "expression_worker", "expression_worker", [], before={file: json.dumps({"schema_version": 1, "detectors": knew})})
    assert json.loads((tmp_path / file).read_text())["detectors"] == knew, words[-1500:]


@pytest.mark.parametrize("by", ["message", "signal"])
def test_memories_that_still_wait_are_written_before_he_leaves(tmp_path, by):
    """They go one after the other through one thread; what waited there was dropped without a word."""
    told = [{"type": "MEMORY_MEMPOOL_ADD", "src": "agno_worker", "dst": "memory",
             "payload": {"user_prompt": f"what I told him, number {n}", "agent_response": "I keep it.", "user_identifier": "somebody"}} for n in range(30)]
    leave = [{"type": "MODULE_SHUTDOWN", "src": "titan_hcl", "dst": "memory", "payload": {"reason": "test"}}] if by == "message" else []
    words = _end_by_signal(tmp_path, "memory", "memory_worker", [], told + leave, alone=by == "signal")
    import duckdb
    with duckdb.connect(str(tmp_path / "data/titan_memory.duckdb"), read_only=True) as c:
        kept = {q for q, in c.execute("SELECT user_prompt FROM memory_nodes").fetchall()}
    assert len(kept & {m["payload"]["user_prompt"] for m in told}) == 30, words[-2500:]


def test_no_module_saves_only_after_its_loop():
    """A signal that arrives while a message is worked on leaves the loop without passing the lines after it."""
    found, loops = set(), 0
    for path in sorted((REPO / "titan_hcl/modules").glob("*.py")):
        source = path.read_text()
        for main in (f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name.endswith("_main")):
            at = [i for i, line in enumerate(main.body) if isinstance(line, ast.While)]
            loops += bool(at)
            for call in (c for line in main.body[at[-1] + 1:] for c in ast.walk(line) if isinstance(c, ast.Call)) if at else ():
                said = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
                if re.search(r"save|persist|checkpoint|flush", said) and "register_shutdown_save(" not in source:
                    found.add(f"{path.name}: {said}")
    assert loops > 20, "the search found hardly a loop, so it proves nothing"
    assert not found


SAVING = re.compile(r"save|persist|checkpoint|flush|^shutdown$|^close$|stash|dump")


def test_no_module_saves_only_when_the_message_arrives():
    """The branch of the shutdown message leaves; the saving is registered with `register_shutdown_save`."""
    found, branches = set(), 0
    for path in sorted((REPO / "titan_hcl").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (isinstance(node, ast.If) and re.search(r"==\s*(bus\.)?MODULE_SHUTDOWN\b", ast.unparse(node.test))):
                continue
            branches += 1
            for call in (c for part in node.body for c in ast.walk(part) if isinstance(c, ast.Call)):
                said = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
                if SAVING.search(said):
                    found.add(f"{path.name}: {ast.unparse(call)}")
    assert branches > 30, "the search found hardly a branch, so it proves nothing"
    assert not found


@pytest.mark.parametrize("module", ["mind", "emot_cgn", "sovereignty"])
def test_the_checker_of_this_rule_knows_the_common_end(module):
    """`arch_map persistence` guards the same rule by reading the source; it must see a registered save."""
    said = subprocess.run([sys.executable, str(REPO / "scripts/arch_map.py"), "persistence", f"--module={module}", "--strict"],
                          cwd=REPO, capture_output=True, text=True, timeout=60)
    assert said.returncode == 0 and "PASS=1" in said.stdout, said.stdout[-1500:] + said.stderr[-500:]
