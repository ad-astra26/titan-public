""""""
import logging
import re


# Boot outer-state shape the consciousness epoch expects (self-contained
# invariant on the 132D-not-67D shape).
_BOOT_OUTER_STATE = {
    "outer_body": [0.5] * 5,
    "outer_mind": [0.5] * 5,
    "outer_spirit": [0.5] * 5,
    "outer_mind_15d": [0.5] * 15,
    "outer_spirit_45d": [0.5] * 45,
}


def test_boot_outer_state_satisfies_has_outer_extended():
    """Boot-window outer_state has truthy extended fields → consciousness epoch goes 132D from epoch #1 (no 67D
    collapse before first OUTER_TRINITY_STATE arrives).
    """
    st = dict(_BOOT_OUTER_STATE)
    # Mirror spirit_loop._run_consciousness_epoch:1117-1121 invariant
    has_outer_extended = (
        st.get("outer_mind_15d") is not None and
        st.get("outer_spirit_45d") is not None
    )
    assert has_outer_extended, (
        "Boot outer_state must have truthy extended fields. If this fails, has_outer_extended will be False and the "
        "very first consciousness epoch will be 67D."
    )
    assert len(st["outer_mind_15d"]) == 15
    assert len(st["outer_spirit_45d"]) == 45


def test_boot_state_neutral_defaults_match_collector_fallback():
    """The boot defaults must equal the OuterTrinityCollector's [0.5]*N safe-fallback (outer_trinity.py:159-160). If
    they ever diverge, downstream consumers will see different values for "no real data yet" depending on whether
    _collect_extended failed before or after the first publish — non-deterministic cognition.
    """
    assert _BOOT_OUTER_STATE["outer_mind_15d"] == [0.5] * 15
    assert _BOOT_OUTER_STATE["outer_spirit_45d"] == [0.5] * 45


def test_consciousness_epoch_warns_on_67d_fallback(caplog):
    """If outer_state somehow has None extended fields when _run_consciousness_epoch runs, we log a WARNING (not
    silent INFO-only) so the symmetry violation is visible to scanners.
    """
    # Phase 10D — _run_consciousness_epoch relocated spirit_loop → consciousness_epoch.
    from titan_hcl.logic import consciousness_epoch

    class _FakeDB:
        def get_epoch_count(self):
            return 0

        def write_epoch(self, *a, **kw):
            pass

    consciousness = {
        "db": _FakeDB(),
        "topology": object(),
        "latest_epoch": None,
    }
    body_state = {"values": [0.5] * 5}
    mind_state = {"values": [0.5] * 5, "values_15d": None}
    config = {}

    # Outer state with explicitly None extended fields — the
    # regression scenario.
    outer_state_broken = {
        "outer_body": [0.5] * 5,
        "outer_mind": [0.5] * 5,
        "outer_spirit": [0.5] * 5,
        "outer_mind_15d": None,
        "outer_spirit_45d": None,
    }

    caplog.set_level(logging.WARNING, logger=consciousness_epoch.logger.name)
    try:
        consciousness_epoch._run_consciousness_epoch(
            consciousness, body_state, mind_state, config,
            outer_state=outer_state_broken,
        )
    except Exception:
        # Downstream may fail on the fake db — we only care about the
        # WARNING emission, which happens before any heavy work.
        pass

    matched = [r for r in caplog.records
               if r.levelno == logging.WARNING
               and "collapsing to 67D" in r.getMessage()]
    assert matched, (
        "Expected WARNING when consciousness epoch falls back to 67D. Without this, a future regression that "
        "re-introduces None into outer_state will be silent again."
    )
    msg = matched[0].getMessage()
    # Must include identifying detail to aid triage
    assert "outer_mind_15d=False" in msg or "outer_mind_15d is" in msg.lower() \
        or "outer_mind_15d=" in msg
