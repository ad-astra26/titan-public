"""Guard: every targeted bus `dst` must name a REGISTERED subscriber.

The broker delivers a targeted message only to a subscriber whose name or alias
matches (`titan-bus/src/broker.rs:578`). A `dst` that matches nothing is
silently unroutable — no exception, no error log, the feature just never fires.

Found 2026-08-21: `synthesis_worker` emitted `ENGRAM_FELT_CANDIDATE` to
`dst="felt_teaching_worker"`, but the module registers as `"felt_teaching"`
(`module_catalog.py:1443`) and nothing aliases the two. Latent — it only bites
the first time the felt-bridge queues a candidate — which is exactly what makes
it worth a mechanical guard rather than review.

This is the same family the memory rules already warn about (`reply_only`
workers need a TARGETED dst): getting the NAME wrong fails the same silent way
as getting the targeting wrong.
"""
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


#: Pre-existing mismatches found when this guard was introduced (2026-08-21).
#: They are NOT blessed — each is unroutable by the same broker rule that broke
#: the felt_teaching handoff. They are quarantined rather than blind-fixed
#: because only the felt_teaching instance was traced end-to-end; changing a
#: live dst without tracing its consumer risks moving a bug instead of fixing
#: one. This list is a RATCHET: it may shrink, never grow.
#:
#: REFINEMENT (traced 2026-08-21): these two differ from felt_teaching in their
#: DELIVERY PATH, which is why they are not obviously broken. felt_teaching
#: attaches to the Rust broker via `setup_worker_bus(consumer_name=
#: "felt_teaching")`, so broker.rs name/alias matching is authoritative and a
#: wrong dst is definitively unroutable. `neuromod_worker` and `social_worker`
#: make no such call — they read the orchestrator-provided queue, routed by
#: DivineBus `self._subscribers.get(dst)` (bus.py:1558), whose registration key
#: was NOT established here. Live evidence is inconclusive: social_worker
#: demonstrably receives catalysts from other producers, but no delivery of
#: THESE two events was observed in 48h.
#: So: resolve each by finding the DivineBus registration key for that module,
#: not by assuming the catalog name applies to a queue-routed worker.
#:   titan_hcl/modules/synthesis_worker.py  -> dst="neuromod"  (registered: neuromod_module)
#:   titan_hcl/modules/meditation_worker.py -> dst="social"    (registered: social_worker)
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
    """Regression pin for the 2026-08-21 instance."""
    names = _registered_module_names()
    assert "felt_teaching" in names
    assert "felt_teaching_worker" not in names, (
        "if this module is ever RENAMED to felt_teaching_worker, the fix in "
        "synthesis_worker.py must be revisited rather than silently inverted")


def test_the_quarantine_list_only_shrinks():
    """The ratchet: every quarantined entry must still exist, so a fixed one is
    removed from this list rather than left to rot as a false exemption."""
    names = _registered_module_names() | NON_MODULE_TARGETS
    still_bad = {(Path(f).name, d) for (f, l, d) in _targeted_dsts() if d not in names}
    stale = KNOWN_UNTRACED - still_bad
    assert not stale, (
        f"these quarantined dsts are no longer violations: {stale} — remove "
        "them from KNOWN_UNTRACED so the guard tightens")
