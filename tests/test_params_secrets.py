"""Tests for the params helpers relocated from the retired config_loader: update_secret (the one runtime config
WRITE path) and _bootstrap_merge (the SHM-absent params⊎config fallback).
"""
from __future__ import annotations

from unittest import mock

import pytest


def _write_toml(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_update_secret_creates_file_and_writes_section(tmp_path):
    """update_secret should create secrets.toml (and the section) if absent."""
    secrets = tmp_path / "subdir" / "secrets.toml"  # parent doesn't exist yet
    _write_toml(tmp_path / "config.toml", "[api]\nport = 7777\n")

    from titan_hcl import params

    with mock.patch.object(params, "_SECRETS_PATH", str(secrets)):
        ok = params.update_secret("twitter_social", "auth_session", "new_sess_v1")
        assert ok is True
        assert secrets.exists()
        # The bootstrap merge (SHM-absent fallback) now reflects the secret.
        cfg = params._bootstrap_merge(base_dir=str(tmp_path))
        assert cfg["twitter_social"]["auth_session"] == "new_sess_v1"


def test_update_secret_preserves_existing_keys(tmp_path):
    """update_secret must preserve all other keys in secrets.toml."""
    secrets = tmp_path / "secrets.toml"
    _write_toml(tmp_path / "config.toml", "[api]\nport = 7777\n")
    _write_toml(
        secrets,
        """\
[inference]
venice_api_key = "vk_placeholder_preserved"
openrouter_api_key = "or_placeholder_preserved"

[twitter_social]
password = "placeholder_preserved_pw"
auth_session = "placeholder_old_sess"
""",
    )

    from titan_hcl import params

    with mock.patch.object(params, "_SECRETS_PATH", str(secrets)):
        ok = params.update_secret("twitter_social", "auth_session", "new_sess_v2")
        assert ok is True
        cfg = params._bootstrap_merge(base_dir=str(tmp_path))
        assert cfg["inference"]["venice_api_key"] == "vk_placeholder_preserved"
        assert cfg["inference"]["openrouter_api_key"] == "or_placeholder_preserved"
        assert cfg["twitter_social"]["password"] == "placeholder_preserved_pw"
        assert cfg["twitter_social"]["auth_session"] == "new_sess_v2"


def test_bootstrap_merge_overlays_config_over_params(tmp_path):
    """``_bootstrap_merge`` deep-merges config.toml (Layer 2) over titan_params.toml (Layer 1) — the SHM-absent
    equivalent of what the daemon seeds into the per-section slots (GB1 parity-verified).
    """
    _write_toml(
        tmp_path / "titan_params.toml",
        "[reflexes]\nfire_threshold = 0.10\ncooldown_ms = 250\n",
    )
    _write_toml(tmp_path / "config.toml", "[reflexes]\nfire_threshold = 0.20\n")

    from titan_hcl import params

    # No secrets file → overlay is a no-op; isolate from the real ~/.titan.
    with mock.patch.object(params, "_SECRETS_PATH", str(tmp_path / "nope.toml")):
        merged = params._bootstrap_merge(base_dir=str(tmp_path))
    section = merged["reflexes"]
    assert section["fire_threshold"] == 0.20    # Layer 2 overrides Layer 1
    assert section["cooldown_ms"] == 250        # Layer 1 key still visible



@pytest.fixture
def his_secrets(tmp_path, monkeypatch):
    from titan_hcl import params
    path = tmp_path / ".titan" / "secrets.toml"
    path.parent.mkdir(mode=0o700)
    monkeypatch.setattr(params, "_SECRETS_PATH", str(path))
    return path


def test_an_unreadable_secrets_file_is_left_as_it_is(his_secrets):
    from titan_hcl.params import update_secret
    his_secrets.write_text('[api]\ninternal_key = "old"\n[inference\nollama = "half a line')
    before = his_secrets.read_bytes()
    assert update_secret("api", "internal_key", "new") is False
    assert his_secrets.read_bytes() == before


def test_a_new_value_is_never_readable_by_others_not_even_while_it_is_written(his_secrets, monkeypatch):
    import os
    import tomllib
    from titan_hcl.params import update_secret
    his_secrets.write_text('[api]\ninternal_key = "old"\nother = "stays"\n')
    seen = []
    real = os.replace
    monkeypatch.setattr(os, "chmod", lambda *a, **k: None)          # the mode must come from how the file is made
    monkeypatch.setattr(os, "replace", lambda a, b: (seen.append(os.stat(a).st_mode & 0o777), real(a, b)))
    old_umask = os.umask(0)
    try:
        assert update_secret("api", "internal_key", "new") is True
    finally:
        os.umask(old_umask)
    assert seen == [0o600]
    assert tomllib.loads(his_secrets.read_text()) == {"api": {"internal_key": "new", "other": "stays"}}
