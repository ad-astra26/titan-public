"""The chain says "confirmed" with a value of its own type. Compared by its name as text it never matched: every
birth waited two minutes for its vault and left the vault's transaction out of the birth record.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from solders.transaction_status import TransactionConfirmationStatus as Status

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import genesis_ceremony  # noqa: E402
import init_vault_pda  # noqa: E402

SIG = "1" * 64


@pytest.mark.parametrize("script", [genesis_ceremony, init_vault_pda])
@pytest.mark.parametrize("says, err, good", [(Status.Confirmed, None, True), (Status.Finalized, None, True), (Status.Processed, None, False), (Status.Finalized, "failed", False)])
def test_a_confirmed_transaction_is_seen_at_once(monkeypatch, script, says, err, good):
    client = SimpleNamespace(get_signature_statuses=lambda sigs: SimpleNamespace(value=[SimpleNamespace(err=err, confirmation_status=says)]))
    monkeypatch.setattr(script, "time", SimpleNamespace(time=time.time, sleep=lambda s: time.sleep(0.01)))
    assert script._confirm_signature(client, SIG, 0.05) is good


def test_the_key_file_of_a_birth_is_readable_by_its_owner_only(tmp_path, monkeypatch):
    """It lies there from the first minute of the ceremony to the burn, so it must never be open, not even at the
    moment it is made.
    """
    import os
    import stat
    monkeypatch.chdir(tmp_path)
    Path("authority.json").write_text("an old one, open")
    os.chmod("authority.json", 0o644)
    old = os.umask(0o000)
    try:
        genesis_ceremony.write_key_during_birth(bytes(range(64)))
    finally:
        os.umask(old)
    assert stat.S_IMODE(os.stat("authority.json").st_mode) == 0o600
    assert bytes(__import__("json").loads(Path("authority.json").read_text())) == bytes(range(64))
