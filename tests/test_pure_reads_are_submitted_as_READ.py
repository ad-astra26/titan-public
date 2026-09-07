"""A pure SELECT submitted under the default WRITE class costs double on timeout."""
import ast
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
SYNTH = REPO / "titan_hcl" / "synthesis"


def _submit_sync_calls():
    """Every `submit_sync(...)` in titan_hcl/, with its file, line and args."""
    out = []
    for path in sorted((REPO / "titan_hcl").rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if getattr(node.func, "attr", None) != "submit_sync":
                continue
            first = node.args[0] if node.args else None
            name = getattr(first, "id", None) or getattr(first, "attr", None) or ""
            kw = {k.arg for k in node.keywords}
            out.append((path.relative_to(REPO), node.lineno, name, kw))
    return out


def test_the_scan_finds_the_call_sites_at_all():
    """Anchor: an enumeration that matches nothing passes vacuously."""
    calls = _submit_sync_calls()
    assert len(calls) >= 5, (
        f"only {len(calls)} submit_sync call(s) found — the AST scan is broken "
        f"and every assertion below would pass for the wrong reason")


def test_every_read_closure_declares_op_class_READ():
    """THE CLAIM: a closure named like a read must not ride the WRITE default."""
    offenders = [
        f"{p}:{ln} submit_sync({name})"
        for p, ln, name, kw in _submit_sync_calls()
        if name.startswith("_read") and "op_class" not in kw
    ]
    assert not offenders, (
        "pure reads submitted under the default WRITE class — on timeout each is "
        "still executed after the caller gave up, and the retry doubles the work "
        "on the single writer thread:\n  " + "\n  ".join(offenders))


def test_the_writer_still_treats_the_two_classes_differently():
    """The premise. If abandoned WRITEs stopped running, this test's reason to exist would be gone and it should be
    deleted rather than left as ritual.
    """
    src = (REPO / "titan_hcl" / "synthesis" / "writer.py").read_text(encoding="utf-8")
    assert "abandoned" in src.lower(), (
        "writer.py no longer mentions abandonment — re-read whether READ vs "
        "WRITE still changes timeout behaviour before trusting the test above")
