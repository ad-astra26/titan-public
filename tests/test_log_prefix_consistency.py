""""""

from __future__ import annotations

import ast
import pathlib

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCAN_DIRS = [PROJECT_ROOT / "titan_hcl", PROJECT_ROOT / "scripts"]
LOGGER_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical"}
FORBIDDEN_PREFIXES = ("[T1:", "[T2:", "[T3:")
NOQA_MARKER = "noqa: log-prefix"


def _iter_py_files():
    for root in SCAN_DIRS:
        if not root.exists():
            continue
        for p in root.rglob("*.py"):
            # Skip vendored / generated / cache
            if any(part in {"__pycache__", "test_env", ".venv"} for part in p.parts):
                continue
            yield p


def _is_logger_call(node: ast.Call) -> bool:
    """True if node looks like `<something>.info(...)` etc."""
    if not isinstance(node.func, ast.Attribute):
        return False
    return node.func.attr in LOGGER_METHODS


def _first_string_arg(node: ast.Call) -> str | None:
    if not node.args:
        return None
    arg0 = node.args[0]
    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
        return arg0.value
    return None


def _line_has_noqa(file_lines: list[str], lineno: int) -> bool:
    if lineno <= 0 or lineno > len(file_lines):
        return False
    return NOQA_MARKER in file_lines[lineno - 1]


def _scan_file(path: pathlib.Path) -> list[str]:
    try:
        source = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return []
    file_lines = source.splitlines()
    findings: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _is_logger_call(node):
            continue
        msg = _first_string_arg(node)
        if msg is None or not msg.startswith(FORBIDDEN_PREFIXES):
            continue
        if _line_has_noqa(file_lines, node.lineno):
            continue
        prefix = msg.split("]")[0] + "]" if "]" in msg else msg[:8]
        rel = path.relative_to(PROJECT_ROOT)
        findings.append(f"{rel}:{node.lineno}: hardcoded log prefix {prefix!r}")
    return findings


def test_no_hardcoded_titan_log_prefixes() -> None:
    all_findings: list[str] = []
    for py in _iter_py_files():
        all_findings.extend(_scan_file(py))
    if all_findings:
        msg = (
            "Found logger calls with hardcoded `[TX:...]` titan-id prefixes.\n"
            "Replace with the loaded titan-id (e.g. `_TID = "
            "_titan_identity.get('titan_id', 'T1')` then `[%s:...]`, _TID, ...).\n"
            "If genuinely intentional, append `# noqa: log-prefix` on the same line.\n\n"
            + "\n".join(all_findings)
        )
        pytest.fail(msg)


if __name__ == "__main__":
    findings: list[str] = []
    for py in _iter_py_files():
        findings.extend(_scan_file(py))
    if findings:
        print("VIOLATIONS:")
        for f in findings:
            print("  " + f)
        raise SystemExit(1)
    print("OK: no hardcoded [TX:...] titan log prefixes")
