"""The whole test suite must COLLECT with zero errors."""
import os
import pathlib
import re
import subprocess
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_CHILD_MARK = "TITAN_COLLECT_GUARD_CHILD"


@pytest.mark.skipif(os.environ.get(_CHILD_MARK) == "1", reason="inside the guard's own child run")
def test_every_test_module_collects():
    env = dict(os.environ, **{_CHILD_MARK: "1"})
    env.pop("PYTEST_XDIST_WORKER", None)
    env.pop("PYTEST_ADDOPTS", None)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"],
        cwd=_ROOT, env=env, capture_output=True, text=True, timeout=600,
    )
    out = proc.stdout + proc.stderr
    broken = sorted(set(re.findall(r"^ERROR (\S+)", out, re.MULTILINE)))
    summary = [ln for ln in out.splitlines() if re.search(r"\d+ tests? collected", ln)]
    assert not broken and proc.returncode == 0, (
        f"test collection is broken (exit {proc.returncode}) — a serial suite run executes 0 tests.\n"
        f"modules that failed to collect: {broken or '(none named; see output)'}\n"
        f"summary: {summary}\n--- tail ---\n" + "\n".join(out.splitlines()[-40:]))
    assert summary, "collector printed no 'N tests collected' line — the guard read nothing:\n" + out[-2000:]
