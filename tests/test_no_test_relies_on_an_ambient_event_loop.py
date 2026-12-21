"""No test may borrow an AMBIENT event loop: `asyncio.get_event_loop()` outside a running loop."""
from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent
MARK = "# isolation-ok:"


def ambient_loop_sites(source: str) -> list[int]:
    """Line numbers of `asyncio.get_event_loop()` calls not excused on any line of the call."""
    lines = source.splitlines()
    out = []
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get_event_loop"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "asyncio"):
            span = lines[node.lineno - 1:(node.end_lineno or node.lineno)]
            if not any(MARK in ln for ln in span):
                out.append(node.lineno)
    return sorted(out)


def test_the_scanner_sees_the_call_and_honours_the_marker():
    assert ambient_loop_sites("import asyncio\nx = asyncio.get_event_loop().run_until_complete(f())\n") == [2]
    assert ambient_loop_sites("import asyncio\nasyncio.run(f())\nloop = asyncio.new_event_loop()\n") == []
    assert ambient_loop_sites("import asyncio\nx = asyncio.get_event_loop()  # isolation-ok: asserts the policy itself\n") == []


def test_no_test_file_borrows_an_ambient_event_loop():
    found = []
    for path in sorted(TESTS.glob("test_*.py")) + [TESTS / "conftest.py"]:
        for n in ambient_loop_sites(path.read_text(encoding="utf-8")):
            found.append(f"tests/{path.name}:{n}")
    assert not found, (
        f"{len(found)} call(s) to asyncio.get_event_loop() in tests — they pass or fail depending on which tests ran "
        "before them in the same process. Use asyncio.run(coro):\n  " + "\n  ".join(found))
