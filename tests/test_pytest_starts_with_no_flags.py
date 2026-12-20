"""pytest must start with NO flags, in ANY directory."""
from __future__ import annotations

import subprocess
import sys


def test_pytest_starts_in_a_foreign_directory_with_no_flags(tmp_path):
    (tmp_path / "test_probe.py").write_text("def test_probe():\n    assert True\n")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_probe.py"],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (
        "pytest could not start without flags in a directory outside this repo — an installed plugin is broken "
        f"(see the module docstring):\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
