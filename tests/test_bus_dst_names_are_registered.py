"""Guard: every targeted bus `dst` must name a REGISTERED subscriber."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: dst values that are not module names but are legitimate bus targets.
NON_MODULE_TARGETS = {
    "all", "broker", "guardian", "guardian_hcl_lifecycle", "titan_hcl",
    "kernel", "core", "api",
}


def _registered_module_names() -> set[str]:
    src = (ROOT / "titan_hcl" / "module_catalog.py").read_text()
    return set(re.findall(r'name="([a-z_0-9]+)"', src))


def _targeted_dsts() -> list[tuple[str, int, str]]:
    """(file, line, dst) for every `_send(..., name, "<dst>", ...)` literal."""
    out = []
    for py in (ROOT / "titan_hcl").rglob("*.py"):
        try:
            lines = py.read_text().splitlines()
        except Exception:
            continue
        for i, ln in enumerate(lines, 1):
            # `_send(send_queue, TOPIC, name, "dst", payload)` — the dst is the
            # string literal right after the `name` argument.
            m = re.search(r'_send\([^,]+,\s*[A-Za-z_0-9.]+,\s*name,\s*"([a-z_0-9]+)"', ln)
            if m:
                out.append((str(py.relative_to(ROOT)), i, m.group(1)))
            # same call split across lines: a bare `"dst", _p)` continuation
            m2 = re.match(r'\s*"([a-z_0-9]+)",\s*_p\)', ln)
            if m2:
                out.append((str(py.relative_to(ROOT)), i, m2.group(1)))
    return out


def test_the_scanner_actually_finds_targets():
    """A guard that scans nothing would pass forever."""
    found = _targeted_dsts()
    assert len(found) >= 3, f"scanner found only {len(found)} targeted dsts — likely broken"


def test_registry_is_non_empty():
    names = _registered_module_names()
    assert len(names) > 20, f"only {len(names)} module names parsed — parser broken"


KNOWN_UNTRACED = {("synthesis_worker.py", "neuromod"),
                  ("meditation_worker.py", "social")}


def test_every_targeted_dst_is_a_registered_subscriber():
    """THE GUARD — an unroutable dst is a silent feature outage."""
    names = _registered_module_names() | NON_MODULE_TARGETS
    bad = [(f, l, d) for (f, l, d) in _targeted_dsts()
           if d not in names and (Path(f).name, d) not in KNOWN_UNTRACED]
    assert not bad, (
        "targeted dst does not match any registered module name — the broker "
        "will silently drop these (broker.rs:578 matches name or alias only):\n"
        + "\n".join(f"  {f}:{l} -> dst={d!r}" for f, l, d in bad))


def test_felt_teaching_specifically(  ):
    """"""
    names = _registered_module_names()
    assert "felt_teaching" in names
    assert "felt_teaching_worker" not in names, (
        "if this module is ever RENAMED to felt_teaching_worker, the fix in "
        "synthesis_worker.py must be revisited rather than silently inverted")


def test_the_quarantine_list_only_shrinks():
    """The ratchet: every quarantined entry must still exist, so a fixed one is removed from this list rather than
    left to rot as a false exemption.
    """
    names = _registered_module_names() | NON_MODULE_TARGETS
    still_bad = {(Path(f).name, d) for (f, l, d) in _targeted_dsts() if d not in names}
    stale = KNOWN_UNTRACED - still_bad
    assert not stale, (
        f"these quarantined dsts are no longer violations: {stale} — remove "
        "them from KNOWN_UNTRACED so the guard tightens")
