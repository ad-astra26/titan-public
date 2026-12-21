"""Lazy import enforcement tests."""
import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]

HEAVY_LIBS = [
    "torch",
    "torchvision",
    "transformers",
    "faiss",
    "sentence_transformers",
    "triton",
]

# Each entry: (module_path, entry_fn_name, display_name)
WORKERS = [
    ("titan_hcl.modules.body_worker", "body_worker_main", "body_worker"),
    ("titan_hcl.modules.mind_worker", "mind_worker_main", "mind_worker"),
    # spirit_worker retired — engines live in cognitive_worker.
    ("titan_hcl.modules.cognitive_worker", "cognitive_worker_main", "cognitive_worker"),
    ("titan_hcl.modules.language_worker", "language_worker_main", "language_worker"),
    ("titan_hcl.modules.knowledge_worker", "knowledge_worker_main", "knowledge_worker"),
    ("titan_hcl.modules.memory_worker", "memory_worker_main", "memory_worker"),
    ("titan_hcl.modules.llm_worker", "llm_worker_main", "llm_worker"),
    ("titan_hcl.modules.media_worker", "media_worker_main", "media_worker"),
    ("titan_hcl.modules.cgn_worker", "cgn_worker_main", "cgn_worker"),
    ("titan_hcl.modules.timechain_worker", "timechain_worker_main", "timechain_worker"),
]

_REPORT_MARK = "LAZY_IMPORT_REPORT="

# Runs in the FRESH interpreter. argv: heavy libs (JSON list) · stages (JSON list of statements,
# executed in order in one namespace) · facts (one expression evaluated in that namespace at the end).
# Reports which heavy libs are in ITS `sys.modules` before the first stage and after each one.
_PROBE = r"""
import json
import sys

heavy = json.loads(sys.argv[1])
stages = json.loads(sys.argv[2])
facts_expr = sys.argv[3]
mark = sys.argv[4]


def loaded():
    return [lib for lib in heavy if lib in sys.modules]


report = {"heavy_at_start": loaded(), "heavy_after_stage": []}
namespace = {}
for source in stages:
    exec(source, namespace)
    report["heavy_after_stage"].append(loaded())
report["facts"] = eval(facts_expr, namespace)
import titan_hcl  # after every measurement: only to report WHICH tree was checked
report["titan_hcl_file"] = titan_hcl.__file__
sys.stdout.write(mark + json.dumps(report) + "\n")
"""


@functools.lru_cache(maxsize=None)
def _fresh_interpreter(stages: tuple, facts_expr: str = "{}") -> dict:
    """Run `stages` in a NEW Python process started in this checkout; return what it reports."""
    env = os.environ.copy()
    # The same hermeticity the in-process fixtures give a test: never read a live Titan's SHM
    # config (conftest `_disable_live_shm_config_reads`), and import THIS checkout's `titan_hcl`.
    env["TITAN_CONFIG_SHM_READ"] = "0"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, json.dumps(HEAVY_LIBS), json.dumps(list(stages)),
         facts_expr, _REPORT_MARK],
        capture_output=True, text=True, timeout=300, cwd=str(REPO_ROOT), env=env,
    )
    assert proc.returncode == 0, (
        f"the fresh interpreter failed (exit {proc.returncode}) running {list(stages)}:\n"
        f"{proc.stderr[-4000:]}"
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(_REPORT_MARK)]
    assert len(lines) == 1, (
        f"expected exactly one report line from the fresh interpreter, got {len(lines)}:\n"
        f"stdout: {proc.stdout[-2000:]}\nstderr: {proc.stderr[-2000:]}"
    )
    report = json.loads(lines[0][len(_REPORT_MARK):])
    # A probe that imported some OTHER checkout's titan_hcl would be green about the wrong code.
    checked = Path(report["titan_hcl_file"]).resolve()
    assert REPO_ROOT.resolve() in checked.parents, (
        f"the fresh interpreter imported titan_hcl from {checked}, not from this checkout "
        f"({REPO_ROOT}) — its verdict is about different code"
    )
    return report


def _worker_import(module_path: str, entry_fn: str) -> dict:
    """What a fresh interpreter reports after importing one worker module."""
    return _fresh_interpreter(
        (f"mod = __import__({module_path!r}, fromlist=[{entry_fn!r}])",),
        f"{{'has_entry': hasattr(mod, {entry_fn!r})}}",
    )


@pytest.mark.parametrize("module_path,entry_fn,display_name", WORKERS)
def test_worker_does_not_leak_torch(module_path, entry_fn, display_name):
    """Each worker module must be importable without loading torch."""
    report = _worker_import(module_path, entry_fn)
    assert "torch" not in report["heavy_at_start"], (
        f"torch was already loaded before {display_name} import "
        "(a fresh interpreter preloads it — file a bug)"
    )
    # Import the worker module
    assert report["facts"]["has_entry"], (
        f"{module_path} does not export {entry_fn}"
    )
    # The import MUST NOT have loaded torch
    assert "torch" not in report["heavy_after_stage"][0], (
        f"{display_name} import loaded torch at module level. "
        "Move torch imports inside the functions/methods that use them, "
        "or use lazy-load pattern from cgn_consumer_client.py. "
        "See memory/feedback_lazy_imports_titan_hcl.md"
    )


@pytest.mark.parametrize("module_path,entry_fn,display_name", WORKERS)
def test_worker_does_not_leak_heavy_libs(module_path, entry_fn, display_name):
    """Each worker must not leak any heavy ML library at import time."""
    report = _worker_import(module_path, entry_fn)
    leaked = report["heavy_after_stage"][0]
    assert not leaked, (
        f"{display_name} import leaked heavy libs: {leaked}. "
        "Move these imports inside the functions/methods that use them."
    )


def test_cgn_consumer_client_construction_lazy():
    """CGNConsumerClient construction must not load torch."""
    report = _fresh_interpreter((
        "from titan_hcl.logic.cgn_consumer_client import CGNConsumerClient",
        "client = CGNConsumerClient('language')",
    ))
    after_import, after_construction = report["heavy_after_stage"]
    assert "torch" not in after_import, (
        "Importing CGNConsumerClient class loaded torch"
    )
    assert "torch" not in after_construction, (
        "CGNConsumerClient construction loaded torch. "
        "_ensure_initialized() should defer torch to first ground() call."
    )


def test_titan_hcl_root_import_lazy():
    """Importing titan_hcl top-level must not load torch."""
    report = _fresh_interpreter(("import titan_hcl",))
    assert "torch" not in report["heavy_after_stage"][0], (
        "Importing titan_hcl leaked torch. "
        "Check titan_hcl/__init__.py __getattr__ lazy imports."
    )
