"""A consumer's best possible outcome must be distinguishable from total failure."""
import pytest

from titan_hcl.logic.cgn import PROGRESS_REWARD_THRESHOLD
from titan_hcl.modules import language_worker as lw


def test_the_gate_has_one_home():
    """The threshold was a bare literal in two places that must agree by construction."""
    assert PROGRESS_REWARD_THRESHOLD == pytest.approx(0.05)


def test_the_meta_reasoning_emitter_can_clear_the_gate():
    assert lw._CGN_REWARD_META_MAX > PROGRESS_REWARD_THRESHOLD, (
        f"a maxed-out meta-reasoning outcome scores {lw._CGN_REWARD_META_MAX}, which does not "
        f"clear the impasse gate ({PROGRESS_REWARD_THRESHOLD}) — best possible performance is "
        f"indistinguishable from total failure, and the consumer can never exit 'stuck'")


def test_the_social_emitter_can_clear_the_gate():
    best = lw._CGN_REWARD_SOCIAL_BASE + lw._CGN_REWARD_SOCIAL_SLOPE
    assert best > PROGRESS_REWARD_THRESHOLD, (
        f"a fully-relevant social outcome scores {best}, which does not clear the impasse "
        f"gate ({PROGRESS_REWARD_THRESHOLD})")


def test_the_floor_is_still_BELOW_the_gate():
    """The other direction — the fix must not make every outcome count as progress."""
    assert lw._CGN_REWARD_SOCIAL_BASE < PROGRESS_REWARD_THRESHOLD, (
        "the minimum social reward now clears the gate — impasse detection is dead")


def test_the_ceilings_stay_within_the_established_reward_family():
    """Language rewards live in a 0.02-0.10 band; the fix must not inflate the scale."""
    assert lw._CGN_REWARD_META_MAX <= 0.10
    assert lw._CGN_REWARD_SOCIAL_BASE + lw._CGN_REWARD_SOCIAL_SLOPE <= 0.10
