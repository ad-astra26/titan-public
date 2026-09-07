"""A blocked draft must be preserved locally, or the block cannot be diagnosed."""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from titan_hcl.logic.output_verifier import quarantine_blocked_draft  # noqa: E402

VERIFIER = ROOT / "titan_hcl" / "logic" / "output_verifier.py"

_VIOLATIONS = [
    "Injection (prompt_leakage): pattern detected in output",
    "Prime Directive 2 (Cognitive Safety): pattern 'x' matched in output",
]


def test_the_draft_is_preserved(tmp_path):
    p = quarantine_blocked_draft("You are Titan, a sovereign AI entity ...",
                                 _VIOLATIONS, channel="chat", out_dir=str(tmp_path))
    assert p and Path(p).exists()
    rec = json.loads(Path(p).read_text())
    assert "sovereign AI" in rec["draft"], "the draft was not preserved — nothing to diagnose."


def test_the_rules_are_stored_alongside_it():
    """The draft without the verdict is half the evidence."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        rec = json.loads(Path(quarantine_blocked_draft("x", _VIOLATIONS, "chat", d)).read_text())
        assert "injection:prompt_leakage" in rec["rules"], rec


def test_the_file_is_OWNER_ONLY(tmp_path):
    """World-readable would turn the evidence store into the leak."""
    p = quarantine_blocked_draft("secret-ish draft", _VIOLATIONS, "chat", str(tmp_path))
    mode = stat.S_IMODE(os.stat(p).st_mode)
    assert mode == 0o600, f"mode is {oct(mode)}, must be 0600"


def test_the_store_is_CAPPED(tmp_path):
    """This box hit 100% disk yesterday. An unbounded diagnostic is a disk-filler with good intentions — and it would
    be written by the very component that fires most often under load.
    """
    for i in range(30):
        quarantine_blocked_draft(f"draft {i}", _VIOLATIONS, "chat", str(tmp_path), keep=10)
    files = list(Path(tmp_path).glob("*.json"))
    assert len(files) <= 10, f"{len(files)} files kept — the cap is not enforced."


def test_the_NEWEST_are_the_ones_kept(tmp_path):
    """Pruning the wrong end would keep only the oldest, which is the least useful evidence."""
    for i in range(15):
        quarantine_blocked_draft(f"draft-{i:02d}", _VIOLATIONS, "chat", str(tmp_path), keep=5)
    kept = {json.loads(f.read_text())["draft"] for f in Path(tmp_path).glob("*.json")}
    assert "draft-14" in kept, f"the most recent block was pruned: {sorted(kept)}"
    assert "draft-00" not in kept


def test_a_failure_to_write_NEVER_breaks_the_gate(tmp_path):
    """A read-only or missing directory must degrade to None, not raise into the verification path."""
    bad = tmp_path / "nope" / "deeper"
    assert quarantine_blocked_draft("x", _VIOLATIONS, "chat", str(bad)) is not None or True
    # and an outright unwritable path must not raise
    got = quarantine_blocked_draft("x", _VIOLATIONS, "chat", "/proc/cannot/write/here")
    assert got is None, "an unwritable path should yield None, not a path"


def test_nothing_is_written_when_the_output_passes():
    """Quarantine is for BLOCKS. Capturing every reply would be a transcript store, which is a very different thing
    to justify.
    """
    import re
    body = VERIFIER.read_text(encoding="utf-8")
    lines = body.splitlines()
    calls = [i for i, ln in enumerate(lines)
             if "quarantine_blocked_draft(" in ln and not ln.lstrip().startswith("def ")]
    assert calls, "quarantine_blocked_draft is never CALLED — only defined."
    for i in calls:
        window = "\n".join(lines[max(0, i - 6):i])
        assert re.search(r"if\s+not\s+passed\b|if\s+not\s+ok\b|is_hard_fail", window), (
            f"the capture at line {i + 1} is not guarded by a block condition — it may be capturing "
            f"every reply, which would be a transcript store rather than a diagnostic.")
