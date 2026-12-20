"""The Maker's alert bot has ONE definition, and no token lives in source."""
from __future__ import annotations

import logging
import re
import subprocess
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOKEN_SHAPE = re.compile(r"(?<![A-Za-z0-9_-])\d{8,10}:[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])")
FAKE = "1234567890:" + "A" * 35          # token-SHAPED, built at runtime so this file holds no literal


@pytest.fixture
def params(monkeypatch):
    """Drive the resolver's config read with explicit sections; env overrides cleared."""
    from titan_hcl.utils import maker_telegram

    store: dict = {}
    monkeypatch.setattr(maker_telegram, "get_params", lambda section: dict(store.get(section, {})))
    monkeypatch.delenv("TITAN_TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TITAN_TELEGRAM_CHAT_ID", raising=False)
    return store


def _sent(monkeypatch) -> list:
    """Capture what the PRODUCT path hands to Telegram (send_maker_alert → thread → send_telegram)."""
    from titan_hcl.utils import maker_alert, telegram_send

    calls: list = []
    done = threading.Event()

    def fake(token, chat_id, text, **kw):
        calls.append((token, chat_id, text))
        done.set()
        return True

    monkeypatch.setattr(telegram_send, "send_telegram", fake)
    maker_alert.reset_rate_limit()
    calls.append(done)
    return calls


def test_no_telegram_token_literal_exists_in_tracked_source():
    files = subprocess.run(["git", "ls-files", "titan_hcl", "scripts", "titan_console", "titan-rust", "tests"],
                           cwd=ROOT, check=True, capture_output=True, text=True).stdout.split()
    hits = []
    for rel in files:
        p = ROOT / rel
        if not p.is_file() or p.stat().st_size > 2_000_000:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        hits += [f"{rel}:{text.count(chr(10), 0, m.start()) + 1}" for m in TOKEN_SHAPE.finditer(text)]
    assert hits == [], f"a Telegram-bot-token-shaped literal is in source (a token belongs in ~/.titan/secrets.toml): {hits}"


def test_an_alert_with_no_bot_configured_is_dropped_loudly_never_sent_with_a_default(params, monkeypatch, caplog):
    from titan_hcl.utils import maker_alert

    calls = _sent(monkeypatch)
    done = calls.pop()
    with caplog.at_level(logging.WARNING):
        assert maker_alert.send_maker_alert("backups HALTED", "test.no_creds") is False
    assert not done.wait(0.3) and calls == [], f"an alert was sent with no bot configured — a default is back: {calls}"
    assert "No Telegram credentials" in caplog.text


def test_an_alert_goes_out_through_the_configured_bot_console_first_then_channels(params, monkeypatch):
    from titan_hcl.utils import maker_alert

    params["channels"] = {"telegram_bot_token": FAKE.replace("A", "B")}
    params["maker_relationship"] = {"maker_telegram_id": "42"}
    calls = _sent(monkeypatch)
    done = calls.pop()
    assert maker_alert.send_maker_alert("x", "test.channels") is True and done.wait(5)
    assert calls == [(FAKE.replace("A", "B"), "42", "x")], calls

    params["console"] = {"telegram_bot_token": FAKE, "alert_chat_id": "77"}     # the alert-routing override wins
    calls = _sent(monkeypatch)
    done = calls.pop()
    assert maker_alert.send_maker_alert("y", "test.console") is True and done.wait(5)
    assert calls == [(FAKE, "77", "y")], calls


def test_titans_resolver_and_the_consoles_resolver_give_the_same_answer(params, tmp_path, monkeypatch):
    # Two packages (the console is installed and run on its own), ONE rule. Fed the same settings they must agree — or the
    # console reaches the Maker while Titan's own alarms go nowhere, which is the state this file was written in.
    from types import SimpleNamespace

    from titan_console import alerts as console_alerts
    from titan_hcl.utils.maker_telegram import resolve_maker_telegram_creds

    cases = [
        {},
        {"channels": {"telegram_bot_token": "T-channels"}, "maker_relationship": {"maker_telegram_id": "1"}},
        {"channels": {"bot_token": "T-channels"}, "console": {"telegram_bot_token": "T-console"},
         "maker_relationship": {"maker_telegram_id": "1"}},
        {"console": {"bot_token": "T-console", "alert_chat_id": "9"}, "maker_relationship": {"maker_telegram_id": "1"}},
        {"console": {"maker_telegram_id": "8"}, "channels": {"telegram_bot_token": "T"}},
    ]
    for i, sections in enumerate(cases):
        params.clear()
        params.update(sections)
        root = tmp_path / f"case{i}"
        (root / "titan_hcl").mkdir(parents=True)
        (root / "titan_hcl" / "config.toml").write_text("")
        secrets = root / "secrets.toml"
        secrets.write_text("".join(f"[{sec}]\n" + "".join(f'{k} = "{v}"\n' for k, v in kv.items()) for sec, kv in sections.items()))
        ctx = SimpleNamespace(install_root=root, secrets_path=str(secrets))
        assert resolve_maker_telegram_creds() == console_alerts.resolve_telegram_creds(ctx), f"case {i}: {sections}"
