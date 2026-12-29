"""Whoever copies the lines of a program must not copy the maker's part of the key with them. A real terminal,
and what its screen shows in the end.
"""
import os
import pty
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PART = "01" + "ab12" * 32


def screen(sent: str, columns: int) -> str:
    """What is to be seen, scrolled lines too, for the few signs our programs use."""
    lines, y, x, i = [""], 0, 0, 0
    while i < len(sent):
        c = sent[i]
        if sent.startswith("\x1b[", i):
            j = i + 2
            while not sent[j].isalpha():
                j += 1
            n, what = sent[i + 2:j], sent[j]
            if what == "A":
                y = max(0, y - int(n or 1))
            elif what == "J" and n in ("", "0"):
                lines = [*lines[:y], lines[y][:x]]
            elif what == "J":
                lines = [""] * (y + 1)
            elif what == "H":
                x = y = 0
            i = j + 1
            continue
        if c == "\n":
            y += 1
        elif c == "\r":
            x = 0
        else:
            if x == columns:
                x, y = 0, y + 1
            lines += [""] * (y + 1 - len(lines))
            lines[y] = lines[y].ljust(x)[:x] + c + lines[y][x + 1:]
            x += 1
        lines += [""] * (y + 1 - len(lines))
        i += 1
    return "\n".join(lines)


def on_a_terminal(program: str, rows: list, columns: int) -> tuple:
    boss, his = pty.openpty()
    subprocess.run(["stty", "cols", str(columns), "rows", "50"], stdin=his, check=True)
    p = subprocess.Popen([sys.executable, "-c", program], stdin=his, stdout=his, stderr=his, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1", "COLUMNS": ""})
    os.close(his)
    seen, waits, end = "", 0, time.time() + 60
    while time.time() < end:
        try:
            piece = os.read(boss, 65536).decode()
        except OSError:
            break
        if not piece:
            break
        seen += piece
        while waits < len(rows) and seen.count("Row ") > waits and seen.endswith(": "):
            os.write(boss, (rows[waits] + "\n").encode())
            waits += 1
            break
    p.wait(timeout=30)
    os.close(boss)
    return seen, screen(seen, columns)


ROWS = [" ".join(PART[i:i + 40][k:k + 4] for k in range(0, 40, 4)) for i in range(0, 130, 40)]
PROGRAMS = {
    "the trial of a recovery": "import importlib.util as u; s = u.spec_from_file_location('r', 'titan-docs/trial_installation/recovery_with_the_part.py'); m = u.module_from_spec(s); s.loader.exec_module(m); "
                               "assert len(m.ask_for_the_part()) == 130; print('it goes on')",
    "a new key": f"from scripts import continue_titan as T; T._show_on_a_terminal({PART!r}); assert T.typed_part({PART!r}, T.ask_and_wipe, print); T.wipe_the_screen(); print('it goes on')",
}


@pytest.mark.parametrize("columns", [200, 60, 30])
@pytest.mark.parametrize("program", PROGRAMS)
def test_no_row_of_the_part_stays_on_the_screen(program, columns):
    if program.startswith("the trial") and not (ROOT / "titan-docs/trial_installation/recovery_with_the_part.py").exists():
        pytest.skip("only in our own repository")
    sent, left = on_a_terminal(PROGRAMS[program], ROWS, columns)
    assert "it goes on" in left, left[-800:]
    assert "12ab" in sent, "it was to be seen while typing"
    assert "12ab" not in left.replace("\n", ""), left
