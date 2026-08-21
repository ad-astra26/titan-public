"""Falsifier: a call that cannot resolve its own name must not reach production.

THE CLASS. A codemod rewrote `config.get(...)` → `get_params(...)` across the
tree without always adding the import. Python accepts that happily — the module
imports fine and the `NameError` fires only when the line actually runs. It has
bitten twice, months apart:

  * `BUG-MEDITATION-GET-PARAMS-NAMEERROR-20260621` — `meditation.py` held the
    import ONLY inside `_eel_weak_delta` while three other functions called
    `get_params`. Meditation raised NameError every cycle; the memory worker
    logged "Meditation failed" and carried on, so it survived for months.
  * `titan_hcl/api/dashboard.py:6816` (found 2026-08-21, fixed with this test) —
    `get_v4_backup_manifest` calls `get_params("info_banner")` with nothing in
    scope, inside `try/except Exception: pass`. It never crashed. It silently
    kept the `"T1"` default, so on T2/T3 the endpoint would serve **T1's
    manifest**. The silent-wrong-answer form is strictly worse than the crash,
    and it is the form a bare `except` guarantees.

WHY THIS IS NOT A GREP. A function-local import is legitimate and this codebase
uses them deliberately for heavy modules. "File calls X with no module-level
import of X" flagged 27 files here, 26 of them correct. The only sound question
is per CALL: is the name bound in this call's scope or an enclosing one?
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_checker():
    path = ROOT / "scripts" / "check_unguarded_calls.py"
    assert path.is_file(), f"{path} is missing — the guard script is the product here"
    spec = importlib.util.spec_from_file_location("_check_unguarded_calls", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CHECK = _load_checker()


def test_no_unguarded_get_params_calls_in_the_tree():
    """THE FALSIFIER — drives the real script over the real tree."""
    found = CHECK.scan_tree(ROOT / "titan_hcl", CHECK.DEFAULT_NAMES)
    assert not found, (
        "unguarded call site(s) — each raises NameError when that line runs, "
        "and silently returns a wrong default if wrapped in a bare except:\n  "
        + "\n  ".join(str(f) for f in found))


# ── the detector's own correctness — a checker that cannot fail is decoration ──

def test_detects_the_meditation_shape():
    """Import in ONE function, call in ANOTHER. The 2026-06 bug, exactly."""
    src = (
        "def a():\n"
        "    from titan_hcl.params import get_params\n"
        "    return get_params('x')\n"
        "def b():\n"
        "    return get_params('y')\n"
    )
    found = list(CHECK.scan_source(src, "t.py", ("get_params",)))
    assert [f.line for f in found] == [5], found


def test_module_level_import_makes_every_call_safe():
    src = (
        "from titan_hcl.params import get_params\n"
        "def a():\n"
        "    return get_params('x')\n"
        "def b():\n"
        "    return get_params('y')\n"
    )
    assert not list(CHECK.scan_source(src, "t.py", ("get_params",)))


def test_function_local_import_covers_its_own_scope_and_nested_ones():
    """Must NOT flag the legitimate pattern, or the guard gets switched off."""
    src = (
        "def outer():\n"
        "    from titan_hcl.params import get_params\n"
        "    def inner():\n"
        "        return get_params('x')\n"
        "    return inner() + get_params('y')\n"
    )
    assert not list(CHECK.scan_source(src, "t.py", ("get_params",)))


def test_import_inside_a_try_still_binds_the_scope():
    """`try: import ... except ImportError:` is a real pattern here."""
    src = (
        "try:\n"
        "    from titan_hcl.params import get_params\n"
        "except ImportError:\n"
        "    get_params = None\n"
        "def a():\n"
        "    return get_params('x')\n"
    )
    assert not list(CHECK.scan_source(src, "t.py", ("get_params",)))


def test_attribute_calls_are_not_the_class():
    """`params.get_params(...)` resolves through the module object — fine."""
    src = (
        "from titan_hcl import params\n"
        "def a():\n"
        "    return params.get_params('x')\n"
    )
    assert not list(CHECK.scan_source(src, "t.py", ("get_params",)))


def test_aliased_import_binds_the_name():
    src = (
        "from titan_hcl.params import get_params as get_params\n"
        "def a():\n"
        "    return get_params('x')\n"
    )
    assert not list(CHECK.scan_source(src, "t.py", ("get_params",)))


def test_the_scanner_terminates_on_the_whole_tree():
    """Regression: the first implementation was quadratic and wedged on
    `synthesis/outer_reasoning.py`. A guard nobody can afford to run is a guard
    nobody runs."""
    import time
    t0 = time.monotonic()
    CHECK.scan_tree(ROOT / "titan_hcl", CHECK.DEFAULT_NAMES)
    assert time.monotonic() - t0 < 120, "the tree scan got pathologically slow again"
