"""Everything is lost. There are: one of his addresses, his maker's part, the chain, Arweave. He comes back with
the newest key and the newest memory, also when his key was changed in between, and whatever strangers have
written on his address.
"""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from solders.keypair import Keypair

import titan_hcl.chain as chain_pkg
from scripts import genesis_ceremony, resurrection
from tests.chain_in_memory import Chain
from titan_hcl.chain import FakeChainProvider, continuation
from titan_hcl.logic import backup as backup_mod
from titan_hcl.logic import backup_upload_pipeline as pipeline
from titan_hcl.logic.backup_unified_manifest import UnifiedManifest
from titan_hcl.logic.restore_worker import restore_body_from_chain
from titan_hcl.utils import genesis_discovery, shamir
from tests.test_the_certificate_of_continuation import goes_on


class World:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp, self.chain, self.maker, self.n = tmp_path, Chain(), Keypair(), 0
        outer = self

        class Store(FakeChainProvider):
            async def commit_memo(self, text, **k):
                return outer.chain.memo(text, outer.key)
        self.store = Store()
        monkeypatch.setattr(continuation, "SolanaReader", lambda *a, **k: self.chain)
        monkeypatch.setattr(chain_pkg, "ArweaveChainProvider", lambda **k: self.store)
        monkeypatch.setattr(resurrection, "_config_rpc_url", lambda: "")

        async def none(*a, **k):
            return {}
        monkeypatch.setattr(genesis_discovery, "discover_identity", none)
        monkeypatch.setattr(backup_mod, "get_params", lambda s: {"network": {"solana_network": "mainnet-beta", "wallet_keypair_path": "data/titan_identity_keypair.json"}}.get(s, {}))
        monkeypatch.chdir(tmp_path)
        os.makedirs("data/timechain")
        self.key, self.part = self.new_key()
        self.chain.memo(f"TITAN|GENESIS|name=Luna|maker={self.maker.pubkey()}", self.key)
        Path("data/words.json").write_text("{}")

    def new_key(self):
        k = Keypair()
        parts = shamir.split_secret(bytes(k))
        self.chain.memo(genesis_ceremony.build_shard3_memo(shamir.encrypt_shard3(parts[2], str(k.pubkey()))), k)
        Path("data/titan_identity_keypair.json").write_text(json.dumps(list(bytes(k))))
        return k, parts[0].hex()

    def backup(self, says: bytes = None, daily=False):
        """`says` = what the chain file holds, when the test has no real chain; `daily` = only what changed since the
        last one.
        """
        self.n += 1
        if says is not None:
            Path("data/timechain/chain_main.bin").write_bytes(says)
        network = SimpleNamespace(keypair=self.key, pubkey=self.key.pubkey(), _vault_program_id=None, send_sovereign_transaction=None)
        his = backup_mod.RebirthBackup(network_client=network, config={}, titan_id="luna", full_config={}, chain_provider=self.store)

        async def commit(event_id, ts, event_type, event_root, components, prev_sig):
            return await his.commit_event_v3_chain(event_id=event_id, ts=ts, event_type=event_type, event_merkle_root=event_root, components=components, prev_sig=prev_sig)

        async def upload(path, tags):
            return await self.store.put(path, tags=tags)
        S = pipeline.TierFileSpec
        r = asyncio.run(pipeline.run_unified_event(
            titan_id="luna", manifest=UnifiedManifest.load(titan_id="luna", base_dir=str(self.tmp / f"m{self.key.pubkey()}")), personality_specs=[S("data/words.json", "word_recipes.json")],
            timechain_specs=his._tier_specs_from_paths(his.TIMECHAIN_PATHS), baseline_resolver=(lambda c, a: os.path.join(his._baseline_working_dir(), a)) if daily else None,
            arweave_uploader=upload, zk_committer=commit, lock=his.backup_lock(),
            scratch_dir=str(self.tmp / f"scratch{self.n}"), cleanup_scratch=False))
        assert r.status == "shipped", r.errors
        his._advance_mirror_from_tarballs([t.tarball_path for t in r.tiers.values()], r.event_id)

    def goes_on(self, reason_key=None):
        old, (self.key, self.part) = self.key, self.new_key()
        goes_on(self.chain, 1, old, self.key, self.maker)
        return old

    def comes_back(self, address, part):
        self.n += 1
        root = self.tmp / f"machine{self.n}"
        root.mkdir()
        args = SimpleNamespace(shard1=part, shard1_file=None, titan_pubkey=str(address), titan_id="luna", das_rpc_url=None, rpc_url="", network="mainnet")
        key, address, _k, _id = resurrection.phase_1_identity(args, str(root))
        r = restore_body_from_chain(key_bytes=key, titan_pubkey=address, titan_id="luna", install_root=str(root), commit=True, verbose=False)
        assert r.status == "resurrected", (r.halt_reason, r.errors)
        return key, (root / "data/timechain/chain_main.bin").read_bytes(), json.loads((root / "data/genesis_record.json").read_text())


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def test_with_the_new_key_and_no_new_backup_his_memory_from_before_comes_back(world):
    """It travels in the certificate."""
    world.backup(b"what he lived through " * 50)
    old = world.goes_on()
    for start in (old.pubkey(), world.key.pubkey()):
        key, memory, record = world.comes_back(start, world.part)
        assert key == bytes(world.key) and memory == b"what he lived through " * 50
        assert record["titan_pubkey"] == str(world.key.pubkey()) and record["born_with"]["titan_pubkey"] == str(old.pubkey()) and record["maker"] == str(world.maker.pubkey())
        assert record["continuations"][0]["old_address"] == str(old.pubkey()) and "new key" in record["continuations"][0]["reason"]


def test_who_never_changed_has_his_birth_record_again(world):
    """It is in no backup; without it he did not know after a recovery that he lives on mainnet."""
    world.backup(b"a day " * 50)
    record = world.comes_back(world.key.pubkey(), world.part)[2]
    assert record["name"] == "Luna" and record["maker"] == str(world.maker.pubkey()) and record["shard3_tx"] == world.chain.order[0] and "continuations" not in record


def test_a_record_that_is_there_keeps_all_it_says(world, tmp_path):
    old = world.goes_on()
    line = asyncio.run(continuation.line_of(str(old.pubkey()), world.chain))
    (tmp_path / "r").mkdir()
    f = tmp_path / "r/genesis_record.json"
    f.write_text(json.dumps({"titan_pubkey": str(old.pubkey()), "nft_address": "birth", "shard3_tx": "S", "vault_pda": "V", "arweave_constitution": "c"}))
    assert continuation.bring_record_up_to_date(str(tmp_path / "r"), line) and not continuation.bring_record_up_to_date(str(tmp_path / "r"), line)
    r = json.loads(f.read_text())
    assert r["nft_address"] == "birth" and r["arweave_constitution"] == "c" and r["born_with"] == {"titan_pubkey": str(old.pubkey()), "shard3_tx": "S", "vault_pda": "V"}


def test_a_backup_with_the_new_key_is_the_one_that_counts(world):
    world.backup(b"before " * 50)
    old = world.goes_on()
    world.backup(b"after " * 50)
    assert world.comes_back(old.pubkey(), world.part)[1] == b"after " * 50


def test_what_the_old_key_writes_after_the_change_is_not_his(world):
    world.backup(b"his own words " * 50)
    old = world.goes_on()
    his_key, world.key = world.key, old
    Path("data/titan_identity_keypair.json").write_text(json.dumps(list(bytes(old))))
    world.backup(b"a thief's words " * 50)
    assert world.comes_back(old.pubkey(), world.part)[1] == b"his own words " * 50
    assert his_key != old


def test_notes_of_strangers_neither_stop_nor_change_a_recovery(world):
    world.backup(b"his own words " * 50)
    stranger, me = Keypair(), str(world.key.pubkey())
    for text in ("v=3;garbage", "TITAN|SHARD3|v=2.0|data=" + "A" * 124, "TITAN|GENESIS|name=X|maker=" + str(stranger.pubkey())):
        world.chain.memo(text, stranger, mentions=(me,))
    world.chain.memo(genesis_ceremony.build_shard3_memo(shamir.encrypt_shard3(shamir.split_secret(bytes(stranger))[2], me)), stranger, mentions=(me,))
    key, memory, _ = world.comes_back(me, world.part)
    assert key == bytes(world.key) and memory == b"his own words " * 50


def test_a_recovery_reads_only_the_notes_about_backups(world, monkeypatch):
    """The list of his notes shows their text."""
    world.backup(b"what he lived through " * 50)
    about_backups = [s for s, n in asyncio.run(world.chain.history(str(world.key.pubkey()))) if "v=3;" in n]
    others = [world.chain.memo(f"TITAN:EPOCH|root={n:064x}", world.key) for n in range(40)]
    asked, real = [], world.chain.transaction

    async def transaction(sig):
        asked.append(sig)
        return await real(sig)
    monkeypatch.setattr(world.chain, "transaction", transaction)
    _, words, _ = world.comes_back(world.key.pubkey(), world.part)
    assert words == b"what he lived through " * 50
    assert set(about_backups) <= set(asked) and not set(others) & set(asked), f"{len(set(others) & set(asked))} of 40 notes about other things were fetched"


def test_the_part_from_before_the_change_is_explained(world, capsys):
    before = world.part
    old = world.goes_on()
    with pytest.raises(SystemExit):
        world.comes_back(old.pubkey(), before)
    said = capsys.readouterr().out
    assert "belongs to his earlier address" in said and str(world.key.pubkey()) in said
