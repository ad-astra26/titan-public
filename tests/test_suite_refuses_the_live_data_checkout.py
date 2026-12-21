"""pytest REFUSES to start in a checkout whose `data/` is the live Titan's runtime state."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _project(tmp: Path, *, live: bool) -> Path:
    """A checkout-shaped directory using OUR conftest: `data/` is a real directory, or a symlink that leaves the
    checkout.
    """
    proj = tmp / "proj"
    (proj / "tests").mkdir(parents=True)
    shutil.copy(ROOT / "tests" / "conftest.py", proj / "tests" / "conftest.py")
    shutil.copy(ROOT / "pyproject.toml", proj / "pyproject.toml")
    (proj / "tests" / "test_probe.py").write_text(
        "from pathlib import Path\n\ndef test_probe():\n    Path(__file__).with_name('RAN').write_text('x')\n")
    if live:
        outside = tmp / "live_runtime_state"
        outside.mkdir()
        os.symlink(outside, proj / "data")
    else:
        (proj / "data").mkdir()
    return proj


def _run(proj: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}          # the conftest imports the titan_hcl package
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_probe.py"],
                          cwd=proj, capture_output=True, text=True, timeout=300, env=env)


def test_a_checkout_whose_data_is_the_live_state_is_REFUSED_and_no_test_runs(tmp_path):
    proj = _project(tmp_path, live=True)
    r = _run(proj)
    out = r.stdout + r.stderr
    assert r.returncode != 0 and "REFUSED" in out and "live" in out.lower(), f"the run was not refused:\n{out[-1500:]}"
    assert not (proj / "tests" / "RAN").exists(), "a test RAN in a checkout whose data/ is the live runtime state"
    assert "worktree" in out, "the refusal must say what to do instead"


def test_a_checkout_with_its_own_data_dir_runs_normally(tmp_path):
    proj = _project(tmp_path, live=False)
    r = _run(proj)
    assert r.returncode == 0 and (proj / "tests" / "RAN").exists(), f"an ordinary checkout was refused:\n{(r.stdout + r.stderr)[-1500:]}"
