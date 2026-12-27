"""A child process of a test finds the package titan_hcl, although test files put scripts/ (with its
titan_hcl.py) into the search path.
"""
import importlib
import multiprocessing as mp
import sys
from pathlib import Path

SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS)       # what many other test files do


def _a_child_finds_the_package():
    child = mp.get_context("spawn").Process(target=importlib.import_module, args=("titan_hcl.core.state_registry",))
    child.start()
    child.join(60)
    return child.exitcode == 0


def test_after_test_files_changed_the_search_path():
    assert _a_child_finds_the_package()
    sys.path.insert(0, SCRIPTS)       # some tests do it while they run; the next one must not notice


def test_after_another_test_changed_it():
    assert _a_child_finds_the_package()
