"""A post may only claim `is_note_tweet` if the ACCOUNT can actually publish one."""
from __future__ import annotations

import pytest

from titan_hcl.logic.social_x_gateway import (
    NOTE_TWEET_THRESHOLD,
    effective_max_post_length,
    may_send_note_tweet,
)


# ── the capability gate ───────────────────────────────────────────────────────────────
def test_without_premium_a_note_tweet_is_never_claimed():
    """The 375-failure bug: any text over 280 set is_note_tweet and was refused with code 37."""
    assert may_send_note_tweet({"x_premium_enabled": False}, x_len=1362) is False
    assert may_send_note_tweet({"x_premium_enabled": False}, x_len=281) is False


def test_with_premium_a_long_post_still_may():
    assert may_send_note_tweet({"x_premium_enabled": True}, x_len=1362) is True


def test_a_short_post_is_never_a_note_tweet_either_way():
    for premium in (True, False):
        assert may_send_note_tweet({"x_premium_enabled": premium}, x_len=280) is False


def test_the_default_is_NO_PREMIUM_because_that_is_what_the_account_has():
    """A missing flag must not re-assert the capability that caused the outage — and if Premium is later bought,
    turning it ON is a deliberate, visible config change.
    """
    assert may_send_note_tweet({}, x_len=1000) is False


# ── the length, DERIVED from the capability rather than asserted beside it ────────────
def test_without_premium_the_cap_is_the_plain_tweet_limit():
    assert effective_max_post_length({"x_premium_enabled": False, "max_post_length": 4000}) == NOTE_TWEET_THRESHOLD


def test_with_premium_the_configured_cap_is_honoured():
    assert effective_max_post_length({"x_premium_enabled": True, "max_post_length": 4000}) == 4000


def test_a_premium_cap_below_the_threshold_is_still_honoured():
    """An operator may deliberately post short even with Premium."""
    assert effective_max_post_length({"x_premium_enabled": True, "max_post_length": 200}) == 200


def test_without_premium_a_SMALLER_configured_cap_still_wins():
    """The capability caps the maximum; it does not raise a lower operator choice."""
    assert effective_max_post_length({"x_premium_enabled": False, "max_post_length": 120}) == 120


@pytest.mark.parametrize("cfg", [{}, {"max_post_length": 4000}, {"x_premium_enabled": "no"}])
def test_malformed_or_missing_config_fails_CLOSED(cfg):
    """Anything not an explicit True is not Premium. A truthy string must not enable it."""
    assert effective_max_post_length(cfg) == NOTE_TWEET_THRESHOLD
    assert may_send_note_tweet(cfg, x_len=1000) is False
