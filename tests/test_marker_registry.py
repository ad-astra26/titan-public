"""Every pytest marker has ONE declaration, and an undeclared marker is an ERROR, never a warning."""
from __future__ import annotations

import shlex
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_marker_is_declared_once_and_an_undeclared_one_is_an_error():
    ini = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]
    names = Counter(m.split(":", 1)[0].strip() for m in ini.get("markers", []))
    twice = sorted(n for n, c in names.items() if c > 1)
    assert not twice, f"a marker declared more than once: {twice}"
    assert "--strict-markers" in shlex.split(ini.get("addopts", "")), \
        "an undeclared marker must be an error: add --strict-markers to [tool.pytest.ini_options].addopts"
