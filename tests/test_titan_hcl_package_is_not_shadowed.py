"""`scripts/titan_hcl.py` must never shadow the `titan_hcl/` package during a test run.

The repo contains a MODULE and a PACKAGE with the same name: `scripts/titan_hcl.py` (the L2 entry
point) and `titan_hcl/` (the runtime package). 45 test files do
`sys.path.insert(0, <repo>/scripts)` at import time to reach the `arch_map*` helpers — putting
`scripts/` FIRST on the path, so every later `import titan_hcl.<sub>` resolves to the script and
raises `'titan_hcl' is not a package`.

**What made it expensive is where it surfaced.** The error lands in an unrelated autouse fixture
(`from titan_hcl.persistence.config import IMWConfig`), so a test file about *bus literals*
reports 7 collection ERRORS about *persistence*, and nothing in that message points at the
`sys.path` line three files away.

`tests/conftest.py` imports the package at conftest-import time, which is guaranteed to run before
any test module. Python then serves every later `import titan_hcl.*` from `sys.modules` and the
shadow cannot bite — one line at the only point that always runs first, rather than editing 45
`sys.path` calls and trusting the 46th to remember.
"""
import os
import sys

import pytest


def test_the_package_is_pinned_before_any_test_module_runs():
    """THE CLAIM: whatever tests do to sys.path, `titan_hcl` is already the package."""
    assert "titan_hcl" in sys.modules, (
        "titan_hcl is not pinned in sys.modules — conftest's import was removed, and the next "
        "test that inserts scripts/ onto sys.path will shadow the package")
    assert hasattr(sys.modules["titan_hcl"], "__path__"), (
        "titan_hcl resolved to a MODULE, not a package — scripts/titan_hcl.py has won")


def test_the_shadow_cannot_bite_even_with_scripts_first_on_the_path(monkeypatch):
    """Reproduce the exact hazard: scripts/ at position 0, then import a submodule."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    monkeypatch.syspath_prepend(os.path.join(root, "scripts"))
    # This is the import that produced 7 collection errors before the pin.
    from titan_hcl.persistence.config import IMWConfig  # noqa: F401
    import titan_hcl
    assert hasattr(titan_hcl, "__path__")


def test_both_names_really_do_collide():
    """Guard the PREMISE. If the script is ever renamed, this file should stop being needed —
    and should say so loudly rather than passing vacuously forever."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(root, "scripts", "titan_hcl.py")
    pkg = os.path.join(root, "titan_hcl", "__init__.py")
    assert os.path.exists(pkg), "the titan_hcl package is gone — this guard needs rewriting"
    if not os.path.exists(script):
        pytest.fail(
            "scripts/titan_hcl.py no longer exists, so the name collision this file guards is "
            "gone. Delete this test and the conftest pin rather than leaving a guard whose "
            "premise has expired.")
