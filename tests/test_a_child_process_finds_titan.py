"""A child process of a test finds the package titan_hcl, although test files put scripts/ (with its
titan_hcl.py) into the search path.
"""
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))       # what about thirty other test files do


def _child():
    import titan_hcl.core.state_registry  # noqa: F401


def test_a_child_process_finds_the_package():
    child = mp.get_context("spawn").Process(target=_child)
    child.start()
    child.join(60)
    assert child.exitcode == 0
