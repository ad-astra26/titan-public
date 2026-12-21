"""No test may DELETE from `sys.modules` in the pytest process."""
from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent
MARK = "# isolation-ok:"
DELETING_METHODS = {"pop", "popitem", "clear", "__delitem__"}


def _bindings(tree: ast.Module) -> tuple[set[str], set[str]]:
    """(names bound to the `sys` module, names bound to `sys.modules` itself) in this file."""
    sys_names: set[str] = set()
    modules_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "sys":
                    sys_names.add(a.asname or "sys")
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            for a in node.names:
                if a.name == "modules":
                    modules_names.add(a.asname or "modules")
    for node in ast.walk(tree):  # `mods = sys.modules` — the alias deletes from the same dict
        if isinstance(node, ast.Assign) and _is_sys_modules(node.value, sys_names, modules_names):
            modules_names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return sys_names, modules_names


def _is_sys_modules(node: ast.AST, sys_names: set[str], modules_names: set[str]) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == "modules":
        return isinstance(node.value, ast.Name) and node.value.id in sys_names
    return isinstance(node, ast.Name) and node.id in modules_names


def sys_modules_deletions(root: Path) -> list[str]:
    """Every in-process deletion from `sys.modules` in the Python files under `root`, as `relpath:line  what`."""
    found: list[tuple[str, int, str]] = []
    for path in sorted(root.rglob("*.py")):
        try:
            src = path.read_text(encoding="utf-8")
            if "modules" not in src:  # every spelling below contains the word; 613 of 878 files need no parse
                continue
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        lines = src.splitlines()
        sys_names, modules_names = _bindings(tree)
        for node in ast.walk(tree):
            what = None
            if isinstance(node, ast.Delete):
                if any(isinstance(t, ast.Subscript) and _is_sys_modules(t.value, sys_names, modules_names)
                       for t in node.targets):
                    what = "del sys.modules[...]"
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr in DELETING_METHODS
                  and _is_sys_modules(node.func.value, sys_names, modules_names)):
                what = f"sys.modules.{node.func.attr}(...)"
            if what is None:
                continue
            last = getattr(node, "end_lineno", None) or node.lineno
            if any(MARK in line for line in lines[node.lineno - 1:last]):
                continue
            found.append((path.relative_to(root).as_posix(), node.lineno, what))
    return [f"{rel}:{line}  {what}" for rel, line, what in sorted(found)]


def test_no_test_file_deletes_from_sys_modules():
    """"""
    found = sys_modules_deletions(TESTS)
    assert not found, (
        "a test deletes from sys.modules IN THE PYTEST PROCESS — every later test in that process then sees "
        "duplicated / re-imported modules, and fails far from here:\n    "
        + "\n    ".join(f"tests/{f}" for f in found)
        + "\n\nRun a fresh-interpreter check in a subprocess (see tests/test_lazy_imports.py), or use "
          "monkeypatch.delitem / monkeypatch.setitem on sys.modules, which pytest undoes. "
          f"A line that genuinely must delete says why: `{MARK} <reason>`."
    )


def test_the_detector_reports_every_spelling_with_file_and_line(tmp_path):
    """A guard that cannot go red is decoration: each spelling of the deletion is reported, by line."""
    (tmp_path / "test_a.py").write_text(
        "import sys\n"                                            # 1
        "\n"
        "def test_x():\n"
        "    del sys.modules['pkg']\n"                            # 4
        "    sys.modules.pop('pkg', None)\n"                      # 5
        "    for key in list(sys.modules):\n"
        "        if key.startswith('pkg.'):\n"
        "            del sys.modules[key]\n"                      # 8
        "    sys.modules.clear()\n"                               # 9
    )
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "helper.py").write_text(
        "import sys as _sys\n"
        "from sys import modules as loaded\n"
        "alias = _sys.modules\n"
        "\n"
        "def purge():\n"
        "    del _sys.modules['a']\n"                             # 6
        "    loaded.pop('b')\n"                                   # 7
        "    alias.popitem()\n"                                   # 8
    )
    assert sys_modules_deletions(tmp_path) == [
        "sub/helper.py:6  del sys.modules[...]",
        "sub/helper.py:7  sys.modules.pop(...)",
        "sub/helper.py:8  sys.modules.popitem(...)",
        "test_a.py:4  del sys.modules[...]",
        "test_a.py:5  sys.modules.pop(...)",
        "test_a.py:8  del sys.modules[...]",
        "test_a.py:9  sys.modules.clear(...)",
    ]


def test_a_subprocess_monkeypatch_and_a_declared_exception_are_not_flagged(tmp_path):
    """The three correct forms stay green — a guard that cries wolf gets bypassed."""
    (tmp_path / "test_ok.py").write_text(
        "import subprocess\n"
        "import sys\n"
        "\n"
        "PROBE = \"import sys\\ndel sys.modules['json']\\nsys.modules.pop('os', None)\\n\"\n"
        "\n"
        "def test_fresh_interpreter():\n"
        "    subprocess.run([sys.executable, '-c', PROBE], check=True)\n"
        "\n"
        "def test_restored(monkeypatch):\n"
        "    monkeypatch.delitem(sys.modules, 'pkg', raising=False)\n"
        "    monkeypatch.setitem(sys.modules, 'pkg', object())\n"
        "\n"
        "def test_declared():\n"
        "    del sys.modules['pkg']  # isolation-ok: the module under test re-registers itself on import\n"
        "    sys.modules.pop(\n"
        "        'pkg2', None)  # isolation-ok: a multi-line call carries the marker on any of its lines\n"
        "\n"
        "def test_other_dicts_are_untouched():\n"
        "    registry = {'a': 1}\n"
        "    del registry['a']\n"
        "    registry.pop('b', None)\n"
        "    'pkg' in sys.modules and sys.modules.get('pkg')\n"
    )
    assert sys_modules_deletions(tmp_path) == []
