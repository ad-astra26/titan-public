"""The part of the key that stays with a Titan is a secret: it is in a locked file of its own, never in his birth
record, which looks public.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import resurrection  # noqa: E402

from tests.test_a_mainnet_titan_starts_and_pays_for_himself import a_birth  # noqa: E402,F401
from titan_hcl.utils import shamir  # noqa: E402
from titan_hcl.utils.own_key_part import FILE, load_part, move_out_of_record, save_part  # noqa: E402


def _recover(root, **given):
    args = SimpleNamespace(**{"shard1": None, "shard1_file": None, "shard2_local": True, "titan_pubkey": None, "titan_id": "luna", "das_rpc_url": None, **given})
    return args, resurrection.phase_1_identity(args, str(root))


@pytest.fixture
def born(a_birth, monkeypatch):  # noqa: F811
    """A Titan after the real ceremony, with all three parts as the ceremony made them."""
    made = []
    split = shamir.split_secret
    monkeypatch.setattr(shamir, "split_secret", lambda *a, **k: made.append(split(*a, **k)) or made[-1])
    results, root = a_birth()
    assert all(r.severity == "ok" for r in results), results
    return root, made[0], bytes(json.loads((root / "data/titan_identity_keypair.json").read_text()))


def test_the_birth_record_holds_no_part_and_the_file_is_locked(born):
    root, parts, _key = born
    record = (root / "data/genesis_record.json").read_text()
    assert parts[1].hex() not in record and "shard2" not in record
    locked = root / "data" / FILE
    assert locked.stat().st_mode & 0o777 == 0o600
    assert parts[1] not in locked.read_bytes() and parts[1].hex().encode() not in locked.read_bytes()
    assert load_part(root / "data") == parts[1]


def test_the_makers_part_and_the_locked_part_bring_him_back(born):
    root, parts, key = born
    _args, (got, *_rest) = _recover(root, shard1=parts[0].hex())
    assert got == key


def test_after_a_recovery_elsewhere_he_has_his_own_part_again(born, tmp_path_factory):
    _root, parts, key = born
    new_machine = tmp_path_factory.mktemp("new")
    resurrection.phase_4_first_breath(key, "pub", "luna", install_root=str(new_machine), verify_only=True, a_part=parts[2])
    assert load_part(new_machine / "data") == parts[1]


def test_a_record_from_before_loses_the_part_and_nothing_else(tmp_path):
    part = shamir.split_secret(bytes(range(64)))[1]
    record = {"titan_pubkey": "P", "shard2_hex": part.hex(), "shard3_tx": "T"}
    (tmp_path / "genesis_record.json").write_text(json.dumps(record))
    assert move_out_of_record(tmp_path) is True
    assert json.loads((tmp_path / "genesis_record.json").read_text()) == {"titan_pubkey": "P", "shard3_tx": "T"}
    assert load_part(tmp_path) == part
    assert move_out_of_record(tmp_path) is False


def test_the_record_keeps_the_part_when_it_could_not_be_locked_away(tmp_path, monkeypatch):
    from titan_hcl.utils import own_key_part
    part = shamir.split_secret(bytes(range(64)))[1]
    (tmp_path / "genesis_record.json").write_text(json.dumps({"shard2_hex": part.hex()}))
    monkeypatch.setattr(own_key_part, "load_part", lambda d: None)
    with pytest.raises(RuntimeError):
        move_out_of_record(tmp_path)
    assert json.loads((tmp_path / "genesis_record.json").read_text())["shard2_hex"] == part.hex()


def test_another_part_is_never_overwritten(tmp_path):
    a, b = (shamir.split_secret(bytes(range(64)))[1] for _ in range(2))
    save_part(tmp_path, a)
    with pytest.raises(FileExistsError):
        save_part(tmp_path, b)
    assert load_part(tmp_path) == a
    save_part(tmp_path, b, new_key=True)
    aside = [p for p in tmp_path.iterdir() if ".before-" in p.name]
    assert load_part(tmp_path) == b and len(aside) == 1, "a birth takes the new one and keeps the old one"


def test_the_copy_to_another_computer_leaves_it_out():
    backup_inventory = pytest.importorskip("backup_inventory", reason="the tool that copies him to another computer is not here")
    assert backup_inventory._pull_policy("data/" + FILE) == "exclude"


def test_the_installer_moves_the_part_of_an_older_birth(tmp_path):
    from setup_titan.systemd_runner import lock_his_part_away
    (tmp_path / "data").mkdir()
    (tmp_path / "test_env/bin").mkdir(parents=True)
    (tmp_path / "test_env/bin/python").write_text(f'#!/bin/sh\nPYTHONPATH="{ROOT}" exec "{sys.executable}" "$@"\n')
    (tmp_path / "test_env/bin/python").chmod(0o755)
    part = shamir.split_secret(bytes(range(64)))[1]
    (tmp_path / "data/genesis_record.json").write_text(json.dumps({"titan_pubkey": "P", "shard2_hex": part.hex()}))
    assert [r.severity for r in lock_his_part_away(tmp_path)] == ["ok"]
    assert "shard2" not in (tmp_path / "data/genesis_record.json").read_text() and load_part(tmp_path / "data") == part
    assert lock_his_part_away(tmp_path) == []
