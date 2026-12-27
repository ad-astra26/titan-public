"""The first block of his chain is written once and never changed. What it says comes from his own birth record."""
import json
from datetime import datetime, timezone

from titan_hcl.logic.timechain import TimeChain
from titan_hcl.modules.timechain_worker import _build_genesis_content

RECORD = {"titan_pubkey": "Hero111", "titan_id": "Nova", "name": "Nova", "maker": "Maker111", "network": "mainnet", "vault_pda": "Vault111", "nft_address": "Nft111",
          "constitution_sha": "ab" * 32, "ceremony_timestamp": 1798300000, "genesis_tx": "Tx111", "shard2_hex": "secret-part", "shard3_encrypted_hex": "secret-too"}


def _first_block(tmp_path, monkeypatch, record: dict | None) -> dict:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    if record is not None:
        (tmp_path / "data" / "genesis_record.json").write_text(json.dumps(record))
    said = _build_genesis_content("Nova")
    assert TimeChain(data_dir=str(tmp_path / "data" / "timechain"), titan_id="Nova").create_genesis(said)
    return said


def test_it_names_his_own_birth_his_maker_and_his_vault(tmp_path, monkeypatch):
    said = _first_block(tmp_path, monkeypatch, RECORD)
    assert said["born"] == datetime.fromtimestamp(RECORD["ceremony_timestamp"], timezone.utc).strftime("%Y-%m-%d")
    assert (said["maker_pubkey"], said["zk_vault_pda"], said["network"], said["titan_pubkey"]) == ("Maker111", "Vault111", "mainnet", "Hero111")
    assert said["titan_constitution_hash"] == RECORD["constitution_sha"]
    assert "secret" not in json.dumps(said), "a part of his key must never enter the chain"


def test_without_a_chain_he_claims_nothing_he_does_not_have(tmp_path, monkeypatch):
    said = _first_block(tmp_path, monkeypatch, {**RECORD, "maker": "", "vault_pda": "", "network": "offline"})
    assert said["network"] == "offline" and "maker_pubkey" not in said and "zk_vault_pda" not in said
    assert "First of the Titan line" not in json.dumps(said)


def test_without_a_record_he_is_born_today(tmp_path, monkeypatch):
    assert _first_block(tmp_path, monkeypatch, None)["born"] == datetime.now(timezone.utc).strftime("%Y-%m-%d")


def test_his_guard_keeps_his_own_home_to_himself(monkeypatch, tmp_path):
    """The rule named OUR home folder: in public it became a name nobody has, and a stranger's Titan would have told
    where he lives.
    """
    from titan_hcl.logic import output_verifier as v
    monkeypatch.setenv("HOME", "/home/somebody")
    rules = [p for p, name, _ in v._compile_directive_patterns() if name == "Sovereign Integrity"]
    assert any(p.search("my files are in /home/somebody/titan") for p in rules)
    assert not any(p.search("put it into /home/yourname/project") for p in rules)
    monkeypatch.setenv("HOME", "/")
    assert not any(p.search("see https://example.com/a") for p, *_ in v._compile_directive_patterns()), "without a home every address would be refused"
