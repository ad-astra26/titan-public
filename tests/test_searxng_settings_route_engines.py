"""The search service's settings are GENERATED: reference engines go out direct, general engines through the
proxy.
"""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest
import yaml

from scripts.setup_titan import searxng_settings as r

CRED = "someuser:s3cretpw"


def _engines(doc: dict) -> dict:
    return {e["name"]: e for e in doc["engines"]}


def test_general_engines_go_through_the_exit_and_reference_engines_go_direct():
    doc = r.settings(secret_key="k", credential=CRED)
    eng = _engines(doc)
    for name in r.GENERAL:
        assert eng[name]["disabled"] is False
        assert eng[name]["proxies"] == {"http://": [r.exit_url(CRED)], "https://": [r.exit_url(CRED)]}, name
    for name in r.REFERENCE:
        assert eng[name]["disabled"] is False and "proxies" not in eng[name], name
    assert "proxies" not in (doc.get("outgoing") or {}), "a service-wide proxy takes the direct engines down with it"


def test_the_rotating_exit_is_addressed_with_the_rotate_suffix_exactly_once():
    assert r.exit_url("someuser:pw") == "http://someuser-rotate:pw@p.webshare.io:80/"
    assert r.exit_url("someuser-rotate:pw") == "http://someuser-rotate:pw@p.webshare.io:80/"


def test_without_a_credential_the_general_engines_are_off_and_nothing_is_proxied():
    doc = r.settings(secret_key="k", credential=None)
    eng = _engines(doc)
    assert all(eng[n]["disabled"] is True for n in r.GENERAL)
    assert all(eng[n]["disabled"] is False for n in r.REFERENCE)
    assert "proxies" not in yaml.safe_dump(doc)


@pytest.mark.parametrize("bad", ["nocolon", ":pw", "user:", "us er:pw", "user:p@w", "user:pw/x"])
def test_a_malformed_credential_is_refused_and_not_echoed(bad):
    with pytest.raises(r.Refused) as e:
        r.exit_url(bad)
    assert bad not in str(e.value)


def test_main_writes_a_private_file_keeps_the_secret_key_and_prints_no_credential(tmp_path, capsys, monkeypatch):
    out = tmp_path / "settings.yml"
    out.write_text(yaml.safe_dump({"server": {"secret_key": "the-old-key"}}))
    monkeypatch.setenv(r.CREDENTIAL_ENV, CRED)
    assert r.main(["--out", str(out)]) == 0
    doc = yaml.safe_load(out.read_text())
    assert doc["server"]["secret_key"] == "the-old-key"                 # regenerating it would churn sessions
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o600
    assert "json" in doc["search"]["formats"]                           # Titan asks for JSON
    said = "".join(capsys.readouterr())
    assert "s3cretpw" not in said and "someuser" not in said
    assert "route=proxied" in said


def test_the_installer_writes_its_settings_through_the_same_generator(tmp_path):
    """The installer is the product call-site on a fresh Titan: no second, hand-kept template."""
    from scripts.setup_titan import services as svc
    (tmp_path / "test_env" / "bin").mkdir(parents=True)                 # as the step before leaves it: his own Python, and the code
    (tmp_path / "test_env" / "bin" / "python").symlink_to(sys.executable)
    (tmp_path / "scripts").symlink_to(Path(svc.__file__).resolve().parents[1])
    cfg_dir = svc._ensure_searxng_settings(tmp_path)
    doc = yaml.safe_load((cfg_dir / "settings.yml").read_text())
    eng = _engines(doc)
    assert set(r.REFERENCE) <= set(eng) and all(eng[n]["disabled"] is True for n in r.GENERAL)
    assert len(doc["server"]["secret_key"]) >= 32 and "proxies" not in yaml.safe_dump(doc)
    first = (cfg_dir / "settings.yml").read_text()
    svc._ensure_searxng_settings(tmp_path)                              # a re-run keeps the file
    assert (cfg_dir / "settings.yml").read_text() == first


def test_a_file_with_a_credential_is_never_made_readable_for_others(tmp_path, monkeypatch, capsys):
    """The installer asks for a readable file (the container reads it as its own user); that is right only while
    there is no credential in it.
    """
    out = tmp_path / "settings.yml"
    monkeypatch.setenv(r.CREDENTIAL_ENV, CRED)
    assert r.main(["--out", str(out), "--readable"]) == 2 and not out.exists()
    assert "s3cretpw" not in "".join(capsys.readouterr())
    monkeypatch.delenv(r.CREDENTIAL_ENV)
    monkeypatch.delenv("PROXY_CREDENTIAL", raising=False)
    assert r.main(["--out", str(out), "--readable"]) == 0 and stat.S_IMODE(out.stat().st_mode) == 0o644
