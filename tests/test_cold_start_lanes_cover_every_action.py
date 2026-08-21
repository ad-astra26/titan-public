"""Falsifier: the only place an action can be learned must teach EVERY action.

THE INCIDENT — `BUG-IDK-ORACLE-DEAD-20260620`, `src=idk_oracle` fired **0×
fleet-wide** for two months. The entry predicted it would "resolve once
BUG-OML-POLICY-COLLAPSED is fixed (P0+P1). No standalone wiring change." That
blocker cleared — live OML routing spans three actions — and IDK was still 0.
The prediction was a hypothesis wearing a diagnosis's clothes.

THE ACTUAL MECHANISM, traced 2026-08-21:

  1. IDK has **no live reward stream**. `self_learning_worker` says so outright:
     "the under-used actions (esp. IDK, which has NO live reward stream) get
     learned on the contexts where they are structurally correct, off the live
     path (INV-OML-9)".
  2. So the idle structural bootstrap is, in the code's own words, "the only
     place it can be learned".
  3. That bootstrap seeds from `_COLD_START_LANES` — which contained exactly
     four lanes: tool, direct, research, skill_delegate. **No IDK lane**, and
     every lane pinned `affordable=True`.
  4. The real-context path cannot supply it either: the ladder only returns IDK
     for "does NOT know AND research not affordable", and live Titan logs
     `affordable=True` on every structural pass (629 passes/24h).

So IDK's weights were never pushed toward winning on any context, synthetic or
real. It could not fire. Fixing the policy collapse diversified routing across
the four lanes it had been TAUGHT — and IDK was never one of them.

THE PROPERTY, generalised so this cannot recur for the next action added:
every action in `OUTER_ACTIONS` must have a cold-start lane, AND every lane
must actually teach the action it is labelled with. A lane that teaches the
wrong target is worse than a missing one — it trains the net away from the
truth while looking like coverage.
"""
from __future__ import annotations

import numpy as np
import pytest

from titan_hcl.modules.self_learning_worker import (
    _COLD_START_LANES,
    _synth_feature_vec,
)
from titan_hcl.synthesis.outer_meta_policy import (
    OUTER_ACTIONS,
    structural_target_action,
)


def _lane_map() -> dict:
    return {label: (overrides, affordable)
            for label, overrides, affordable in _COLD_START_LANES}


def test_every_outer_action_has_a_cold_start_lane():
    """THE FALSIFIER. An action with no lane cannot be learned at all."""
    covered = set(_lane_map())
    missing = [a for a in OUTER_ACTIONS if a not in covered]
    assert not missing, (
        f"{missing} have no cold-start lane. For any action with no live reward "
        "stream this is fatal — the structural bootstrap is the ONLY place it "
        "can be learned, so it can never win a routing decision. This is exactly "
        "why src=idk_oracle fired 0x fleet-wide for two months.")


@pytest.mark.parametrize("label", [l for l, _, _ in _COLD_START_LANES])
def test_each_lane_actually_teaches_the_action_it_claims(label):
    """A lane that teaches the WRONG target is worse than a missing one — it
    trains the net away from the truth while looking like coverage."""
    overrides, affordable = _lane_map()[label]
    rng = np.random.default_rng(0)
    # Several draws: the non-pinned features are jittered by design, so a lane
    # must hold across the noise, not for one lucky vector.
    for _ in range(24):
        vec = _synth_feature_vec(rng, overrides)
        got = OUTER_ACTIONS[structural_target_action(vec, affordable=affordable)]
        assert got == label, (
            f"lane {label!r} (overrides={overrides}, affordable={affordable}) "
            f"is classified by the structural oracle as {got!r}. The bootstrap "
            f"would teach {got!r} on a context labelled {label!r}.")


def test_the_idk_lane_is_specifically_the_unaffordable_one():
    """IDK is reachable ONLY via the ladder's last rung — 'does NOT know, not
    affordable'. A lane pinned `affordable=True` can never produce it, however
    low its recall, because rule 4 (research) fires first."""
    overrides, affordable = _lane_map()["IDK"]
    assert affordable is False, (
        "the IDK lane is marked affordable=True — the structural ladder returns "
        "`research` for an affordable don't-know context, so this lane would "
        "silently teach research under an IDK label")
    rng = np.random.default_rng(1)
    vec = _synth_feature_vec(rng, overrides)
    assert OUTER_ACTIONS[structural_target_action(vec, affordable=True)] == "research", (
        "the same features with research AFFORDABLE must resolve to research — "
        "that contrast is the whole point of the IDK rung")


def test_lanes_are_distinct_actions():
    """Two lanes teaching the same action means some action lost its slot."""
    labels = [l for l, _, _ in _COLD_START_LANES]
    assert len(labels) == len(set(labels)), f"duplicate lanes: {labels}"
