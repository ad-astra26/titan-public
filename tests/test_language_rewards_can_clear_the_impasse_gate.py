"""A consumer's best possible outcome must be distinguishable from total failure.

**The defect (traced 2026-09-06).** CGN's impasse gate asks `reward > PROGRESS_REWARD_THRESHOLD`
(0.05, **strictly** greater). Two of language's five reward emitters were capped at *exactly*
that value:

    :1835  min(0.05, _ml_reward * 0.1)          -> max 0.05
    :2173  0.02 + _sp_relevance * 0.03          -> max 0.05

So on those paths a perfect outcome scored precisely the threshold that means "no progress", and
`0.05 > 0.05` is False. **Maximum performance was indistinguishable from failure.**

**And it was self-sustaining**, which is why it mattered rather than merely looked untidy:
`verify_impasse_resolution` decides "has the impasse cleared?" with the SAME comparison. So::

    language earns 0.02-0.05 -> gate sees no progress -> "stuck" fires (53x in 3h, live)
      -> spawns a language_impasse_stuck hypothesis
      -> the verifier asks "cleared?" with > 0.05 -> never -> falsified
      -> repeat, forever

Language could not exit "stuck" **by construction**, and every impasse hypothesis it spawned was
pre-doomed — the same structural-impossibility shape as the HAOV reward-key bug, one layer up.

**The fix keeps the relationship CHECKABLE rather than merely correct today.** The threshold now
has one home (`PROGRESS_REWARD_THRESHOLD`) and the emitter ceilings are named constants, so this
test can assert the invariant that actually matters: *a maxed-out emitter must clear the gate.* A
future emitter added with a 0.05 cap fails here instead of silently starving its consumer.
"""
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
    """The other direction — the fix must not make every outcome count as progress.

    If the WORST outcome also cleared the gate, 'stuck' could never fire at all and we would
    have traded a permanent impasse for a permanently silent one. That is the failure mode of
    fixing a threshold problem by moving everything above the threshold.
    """
    assert lw._CGN_REWARD_SOCIAL_BASE < PROGRESS_REWARD_THRESHOLD, (
        "the minimum social reward now clears the gate — impasse detection is dead")


def test_the_ceilings_stay_within_the_established_reward_family():
    """Language rewards live in a 0.02-0.10 band; the fix must not inflate the scale.

    Reward magnitude feeds IQL learning, so raising a ceiling past the family's top emitter
    would change what the policy learns, not just whether an impasse clears.
    """
    assert lw._CGN_REWARD_META_MAX <= 0.10
    assert lw._CGN_REWARD_SOCIAL_BASE + lw._CGN_REWARD_SOCIAL_SLOPE <= 0.10
