"""Falsifier: the only place an action can be learned must teach EVERY action."""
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
    """A lane that teaches the WRONG target is worse than a missing one — it trains the net away from the truth while
    looking like coverage.
    """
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
    """IDK is reachable ONLY via the ladder's last rung — 'does NOT know, not affordable'. A lane pinned
    `affordable=True` can never produce it, however low its recall, because rule 4 (research) fires first.
    """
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
