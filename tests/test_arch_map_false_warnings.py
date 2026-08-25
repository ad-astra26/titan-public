"""Two arch_map warnings that fire when nothing is wrong — and why that is not cosmetic.

Both cost real investigation time on 2026-08-25.

🚨 A CHECK THAT CRIES WOLF IS WORSE THAN NO CHECK. A permanently-warning healthy system trains the
reader to skim past warnings, which is exactly how the real one gets missed. These are correctness
bugs in the instruments, judged by the same standard as the product.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    """Load a script by path.

    NOTE the `sys.modules` registration BEFORE exec: `@dataclass` resolves its own module via
    `sys.modules[cls.__module__]`, so a module executed while absent from that table raises
    `AttributeError: 'NoneType' object has no attribute '__dict__'` from inside dataclasses.
    """
    import sys
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sfh = _load("synthesis_fleet_health", "scripts/synthesis_fleet_health.py")


def _p(titan, sub, status, reason=""):
    return sfh.Probe(titan, sub, status, None, reason, reason)


# ── F3a — an OFFLINE box is not "runtime drift" ───────────────────────────────────────
def test_an_UNREACHABLE_box_is_not_reported_as_runtime_drift():
    """🚨 T2/T3 were powered off for maintenance. The tool announced

        ✗ metrics: OK on ['T1'] but ['T2','T3'] degraded — runtime drift on byte-identical code

    for all six subsystems, while its OWN stated reason was `could not read internal_key from
    secrets.toml` — i.e. the HOST did not answer. Unreachable and degraded are different states,
    and calling an absent box "drift" aims the next session at the wrong subsystem entirely.
    """
    probes = [_p("T1", "metrics", "OK"),
              _p("T2", "metrics", "UNREACHABLE", "no-key"),
              _p("T3", "metrics", "UNREACHABLE", "no-key")]
    assert sfh.divergences(probes) == [], "an offline box must not be called drift"


def test_a_REACHABLE_box_with_a_dead_subsystem_IS_still_drift():
    """The check must keep working — this is the case it exists for."""
    probes = [_p("T1", "metrics", "OK"), _p("T2", "metrics", "FAIL", "no-response")]
    out = sfh.divergences(probes)
    assert len(out) == 1 and "metrics" in out[0]


def test_a_box_that_ANSWERS_but_has_a_dead_subsystem_is_drift_even_when_called_DOWN():
    probes = [_p("T1", "metrics", "OK"), _p("T2", "metrics", "DOWN", "no-response")]
    assert len(sfh.divergences(probes)) == 1


def test_all_boxes_unreachable_is_not_drift_either():
    probes = [_p("T1", "metrics", "UNREACHABLE", "no-key"),
              _p("T2", "metrics", "UNREACHABLE", "no-key")]
    assert sfh.divergences(probes) == []


def test_probe_titan_marks_a_keyless_host_UNREACHABLE_not_DOWN(monkeypatch):
    """Set at the SOURCE, so every consumer sees the distinction — not patched up inside
    `divergences()` where the next reader would miss it."""
    monkeypatch.setattr(sfh, "load_internal_key", lambda host: None)
    probes = sfh.probe_titan(sfh.Titan("T2", "root@203.0.113.10", 7777), 0.0)
    assert probes, "expected one probe per subsystem"
    assert all(p.status == "UNREACHABLE" for p in probes), \
        f"keyless host reported as {sorted({p.status for p in probes})}, expected UNREACHABLE"


def test_END_TO_END_an_offline_box_produces_no_drift_claim(monkeypatch):
    """🚨 THE ACTUAL 2026-08-25 BUG, start to finish.

    Before the fix `probe_titan` returned DOWN for a keyless host, `divergences()` counted DOWN as
    broken, and the tool announced "runtime drift on byte-identical code" for all six subsystems
    while T2/T3 were simply powered off. This test walks the real path rather than hand-building
    the probe list, so it cannot pass by construction.
    """
    monkeypatch.setattr(sfh, "load_internal_key", lambda host: None)
    offline = sfh.probe_titan(sfh.Titan("T2", "root@203.0.113.10", 7777), 0.0)
    online = [_p("T1", pr.subsystem, "OK") for pr in offline]
    assert sfh.divergences(online + offline) == [], \
        "an offline box must not be reported as runtime drift"


# ── F3b — soul_diary was NOT a false warning; arch_map was telling the truth ───────────
def test_soul_diary_calls_the_probe_handler_with_the_arguments_it_ACTUALLY_TAKES():
    """🚨 A silent TypeError kept a module in `booted` for 387 minutes.

    `handle_module_probe_request` is keyword-only and REQUIRES `probe_fn` and `state_writer`.
    `soul_diary_worker` called it with neither, plus a `ready=` that is not a parameter at all —
    so every probe raised TypeError inside `except Exception: pass`. The module heartbeated
    perfectly while `running_at` stayed 0.0 and `last_probe_result` stayed None, because
    `state_writer.write_state("running")` (probe_dispatcher.py:155-157) is what advances it and
    was never reached.

    I initially recorded this as a FALSE arch_map warning on the strength of `guardian_status`
    saying "running". Those are two different state machines: the guardian tracks the PROCESS,
    readiness tracks the lifecycle handshake. **arch_map was right and I was wrong.**
    """
    import inspect
    from titan_hcl.core.probe_dispatcher import handle_module_probe_request

    sig = inspect.signature(handle_module_probe_request)
    required = {n for n, p in sig.parameters.items()
                if p.default is inspect.Parameter.empty and n != "msg"}
    assert "state_writer" in required and "probe_fn" in required

    src = (ROOT / "titan_hcl/modules/soul_diary_worker.py").read_text()
    call = src[src.index("handle_module_probe_request("):]
    call = call[:call.index(")") + 1]
    assert "state_writer" in call, (
        "soul_diary must pass state_writer, or the probe cannot advance booted -> running")
    assert "ready=" not in call, "`ready=` is not a parameter — it raises TypeError"


def test_no_worker_calls_the_probe_handler_with_a_bogus_kwarg():
    """The CLASS, not the instance. A wrong kwarg here is invisible: every call site wraps it in
    `except Exception`, so the module simply never leaves `booted`.

    Parsed with `ast`, not string-splitting. My first version split the call text on commas and
    reported six false positives by reading inline comments as argument names — a checker whose
    own parser is wrong is worse than none, because its noise hides the one real hit.
    """
    import ast
    import inspect
    from titan_hcl.core.probe_dispatcher import handle_module_probe_request

    sig = inspect.signature(handle_module_probe_request)
    valid = set(sig.parameters)
    required_kw = {n for n, p in sig.parameters.items()
                   if p.default is inspect.Parameter.empty
                   and p.kind is inspect.Parameter.KEYWORD_ONLY}

    offenders = []
    for f in sorted((ROOT / "titan_hcl/modules").glob("*.py")):
        try:
            tree = ast.parse(f.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            fname = getattr(fn, "id", None) or getattr(fn, "attr", None)
            if fname != "handle_module_probe_request":
                continue
            passed = {kw.arg for kw in node.keywords if kw.arg}
            for kw in sorted(passed - valid):
                offenders.append(f"{f.name}:{node.lineno} passes unknown kwarg {kw!r}")
            for miss in sorted(required_kw - passed):
                offenders.append(f"{f.name}:{node.lineno} omits REQUIRED {miss!r}")

    assert not offenders, (
        "the probe handler is called with arguments it does not accept — each of these raises "
        "TypeError inside a swallowing `except`, leaving the module stuck in `booted`:\n  "
        + "\n  ".join(offenders))
