"""Discarding the caller's `user_id` must not be silent."""
import inspect

from titan_hcl.api import chat as chat_mod


class _Req:
    def __init__(self, user_id=None):
        self.user_id = user_id


def test_the_claim_still_wins_over_the_body():
    """Anchor: the precedence itself. If this flips, every claim below is stale."""
    assert chat_mod._resolve_chat_user_id("internal", _Req("maker")) == "internal"
    assert chat_mod._resolve_chat_user_id("", _Req("maker")) == "maker"
    assert chat_mod._resolve_chat_user_id("", _Req(None)) == "anonymous"


def test_a_discarded_body_user_id_is_logged(caplog):
    """THE CLAIM: when the body's user_id is overridden, say so — loudly."""
    with caplog.at_level("WARNING"):
        chat_mod._resolve_chat_user_id("internal", _Req("maker"))
    assert caplog.records, (
        "nothing announced that the caller's user_id was thrown away — the "
        "exact silence that made a four-month bug undiagnosable")
    assert any(r.levelname == "WARNING" for r in caplog.records)


def test_the_warning_names_both_values(caplog):
    """The reader must see that `maker` became `internal`, not merely that something was discarded."""
    with caplog.at_level("WARNING"):
        chat_mod._resolve_chat_user_id("internal", _Req("maker"))
    text = caplog.text
    assert "maker" in text and "internal" in text, (
        f"the log must carry BOTH the value sent and the value that won: {text!r}")
    assert "X-Titan-User-Id" in text, (
        "the log should name the header that fixes it — that is the difference "
        "between a warning and an actionable one")


def test_it_is_silent_when_the_body_agrees_or_is_absent(caplog):
    """The negative: no noise on the overwhelmingly common paths."""
    for privy, body in (("maker", "maker"), ("maker", None), ("", "maker")):
        caplog.clear()
        with caplog.at_level("WARNING"):
            chat_mod._resolve_chat_user_id(privy, _Req(body))
        assert not caplog.records, (
            f"warned needlessly for privy={privy!r} body={body!r}")


def test_both_chat_entrypoints_use_the_one_resolver():
    """One definition, two callers — the resolution happens on /chat AND the stream, and duplicating it is how the
    two drift apart.
    """
    src = inspect.getsource(chat_mod)
    assert src.count("_resolve_chat_user_id(privy_user_id, req)") == 2, (
        "an entrypoint resolves user_id without the shared helper — it will not "
        "warn, and the two paths will diverge")
