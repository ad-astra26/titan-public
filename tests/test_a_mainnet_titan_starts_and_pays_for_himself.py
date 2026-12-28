"""A Titan born on mainnet starts after his birth, and his permanent backups go to mainnet from his own wallet,
whatever he is called.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import genesis_ceremony as gc  # noqa: E402
from setup_titan import genesis_runner  # noqa: E402
from setup_titan.modes import Mode  # noqa: E402

from titan_hcl.logic import backup as backup_mod  # noqa: E402


@pytest.fixture
def a_birth(tmp_path, monkeypatch):
    """The installer's birth on mainnet with the real ceremony. Only what touches a blockchain, or waits for a
    person, is replaced.
    """
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/genesis_ceremony.py").write_text("")
    monkeypatch.setattr(gc, "resolve_network_config", lambda network: {})
    monkeypatch.setattr(gc, "primary_rpc_url", lambda network, cfg: "http://nowhere.invalid")
    monkeypatch.setattr(gc, "wait_for_funding", lambda *a, **k: 1.0)
    monkeypatch.setattr(gc, "store_shard3_onchain", lambda *a, **k: "shard3tx")
    monkeypatch.setattr(gc, "init_zk_vault", lambda *a, **k: ("vault", "vaulttx"))
    monkeypatch.setattr(gc, "first_sight", lambda *a, **k: ("a" * 64, "art.png", "arttx"))
    minting = gc.mint_genesis_nft_onchain
    monkeypatch.setattr(gc, "mint_genesis_nft_onchain", lambda *a, **k: ("nft", "nfttx", "ar://x"))
    monkeypatch.setattr(gc, "_send_memo", lambda *a, **k: "memotx")
    monkeypatch.setattr(gc, "display_shard_1", lambda *a, **k: None)
    monkeypatch.setattr(gc, "load_ceremony_inputs", lambda **k: {
        "name": "Luna", "titan_id": "luna", "maker": "M", "constitution_sha": "c" * 64, "birth_dna_sha": "d" * 64, "directives": "", "birth_dna": {}})

    def birth(answer="SOVEREIGN"):
        def ceremony(cmd, cwd=None):
            monkeypatch.chdir(cwd)
            monkeypatch.setattr(sys, "argv", cmd[1:])
            monkeypatch.setattr("builtins.input", lambda *a: answer)
            gc.main()
        monkeypatch.setattr(genesis_runner.subprocess, "check_call", ceremony)
        return genesis_runner.run_genesis_phase(tmp_path, Mode.MAINNET, venv_python=Path(sys.executable)), tmp_path
    birth.nft_for_real = lambda: monkeypatch.setattr(gc, "mint_genesis_nft_onchain", minting)
    return birth


def test_a_titan_born_on_mainnet_has_the_key_he_starts_with(a_birth):
    results, root = a_birth()
    assert all(r.severity == "ok" for r in results), results
    kp = root / "data/titan_identity_keypair.json"
    assert kp.stat().st_mode & 0o777 == 0o600
    from solders.keypair import Keypair
    pubkey = str(Keypair.from_bytes(bytes(json.loads(kp.read_text()))).pubkey())
    assert pubkey == json.loads((root / "data/genesis_record.json").read_text())["titan_pubkey"]
    assert json.loads((root / "data/titan_identity.json").read_text()) == {"titan_id": "luna", "titan_pubkey": pubkey}
    assert (root / "data/soul_keypair.enc").exists() and not (root / "authority.json").exists(), "the machine-bound copy stays, the ceremony's own file is burnt"


def test_the_description_of_his_birth_certificate_is_stored_with_his_key(a_birth, monkeypatch):
    """The certificate (NFT) points at its description, which says how he can be brought back. On mainnet storing it
    needs his key.
    """
    from titan_hcl.utils import irys_persistent_client
    stored = []

    class Daemon:
        async def upload_data(self, payload, tags=None, **k):
            stored.append(json.loads(payload))
            return type("R", (), {"tx_id": "his_description"})()

    async def daemon(keypair_path, rpc_url="", **k):
        assert len(json.loads(Path(keypair_path).read_text())) == 64
        return Daemon()
    monkeypatch.setattr(irys_persistent_client, "get_daemon", daemon)
    minted = []
    monkeypatch.setattr("titan_hcl.utils.solana_client.build_mpl_core_create_v1", lambda **k: minted.append(k["uri"]))
    a_birth.nft_for_real()
    a_birth()
    assert minted and minted[0].endswith("/his_description"), "without this the certificate says nothing for ever"
    assert stored[0]["name"] and "shard3tx" in json.dumps(stored[0]), "the way back is in it"


def test_on_mainnet_there_is_no_store_without_a_key():
    from titan_hcl.utils.arweave_store import ArweaveStore
    with pytest.raises(ValueError):
        ArweaveStore(network="mainnet")
    ArweaveStore(network="devnet")


def test_a_birth_without_the_key_file_is_a_failure_not_a_warning(tmp_path, monkeypatch):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/genesis_ceremony.py").write_text("")
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(genesis_runner.subprocess, "check_call", lambda cmd, cwd=None: (tmp_path / "data/genesis_record.json").write_text("{}"))
    results = genesis_runner.run_genesis_phase(tmp_path, Mode.MAINNET, venv_python=Path(sys.executable))
    assert results[-1].severity == "fail"


@pytest.mark.parametrize("titan_id", ["T1", "titan", "Luna"])
@pytest.mark.parametrize("network,goes_to", [("mainnet-beta", "mainnet"), ("mainnet", "mainnet"), ("devnet", "devnet"), ("", "devnet")])
def test_backups_go_where_he_lives_and_he_pays_for_them(monkeypatch, tmp_path, titan_id, network, goes_to):
    monkeypatch.chdir(tmp_path)
    net = {"solana_network": network, "wallet_keypair_path": "data/his_own.json", "public_rpc_urls": ["http://nowhere.invalid"]}
    monkeypatch.setattr(backup_mod, "get_params", lambda section: net if section == "network" else {})
    his = backup_mod.RebirthBackup(network_client=None, config={}, titan_id=titan_id, full_config={})
    chain, store = his._ensure_chain(), his._ensure_arweave_store_for_unified()
    assert (chain._network, store._network) == (goes_to, goes_to)
    assert (chain._keypair_path, store._keypair_path) == ("data/his_own.json", "data/his_own.json")
