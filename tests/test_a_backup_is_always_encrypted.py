"""Every backup that goes to Arweave is encrypted: there is no setting for it and no caller can forget it. With
his key it opens again, byte for byte.
"""
import asyncio
import inspect
import json
import os
import tomllib
from pathlib import Path

import pytest
from solders.keypair import Keypair

from titan_hcl.chain import FakeChainProvider
from titan_hcl.logic import backup as backup_mod
from titan_hcl.logic import backup_upload_pipeline as pipeline
from titan_hcl.logic.backup_crypto import BackupLock
from titan_hcl.logic.backup_unified_manifest import UnifiedManifest
from titan_hcl.logic.restore_worker import resurrect_from_chain

ROOT = Path(__file__).resolve().parents[1]
WORDS = b"what he said to a visitor on a quiet evening; "


@pytest.fixture
def his(tmp_path, monkeypatch):
    """A Titan's folder with a key, two small stores, and his real backup class on a chain that is only in memory."""
    monkeypatch.chdir(tmp_path)
    key = Keypair()
    (tmp_path / "data/timechain").mkdir(parents=True)
    (tmp_path / "data/titan_identity_keypair.json").write_text(json.dumps(list(bytes(key))))
    (tmp_path / "data/memory.txt").write_bytes(WORDS * 4000)
    (tmp_path / "data/timechain/chain_main.bin").write_bytes(os.urandom(5000))
    monkeypatch.setattr(backup_mod, "get_params", lambda s: {"network": {"solana_network": "mainnet-beta", "wallet_keypair_path": "data/titan_identity_keypair.json"}}.get(s, {}))

    class Network:
        keypair, pubkey, _vault_program_id = key, key.pubkey(), None

        async def send_sovereign_transaction(self, *a, **k):
            raise AssertionError("the chain in memory is used")
    chain = FakeChainProvider()
    his = backup_mod.RebirthBackup(network_client=Network(), config={}, titan_id="luna", full_config={}, chain_provider=chain)
    return his, key, chain


def _specs():
    S = pipeline.TierFileSpec
    return [S(source_path="data/memory.txt", arc_name="memory.txt")], [S(source_path="data/timechain/chain_main.bin", arc_name="timechain/chain_main.bin", format_hint="timechain_bin")]


def _ship(his, chain, tmp_path):
    async def commit(event_id, ts, event_type, event_root, components, prev_sig):
        return await his.commit_event_v3_chain(event_id=event_id, ts=ts, event_type=event_type, event_merkle_root=event_root, components=components, prev_sig=prev_sig)

    async def upload(path, tags):
        return await chain.put(path, tags=tags)
    p, t = _specs()
    return asyncio.run(pipeline.run_unified_event(
        titan_id="luna", manifest=UnifiedManifest.load(titan_id="luna", base_dir=str(tmp_path / "m")), personality_specs=p, timechain_specs=t, arweave_uploader=upload,
        zk_committer=commit, lock=his.backup_lock(), scratch_dir=str(tmp_path / "scratch")))


def test_what_reaches_arweave_is_locked_and_his_key_alone_brings_it_back(his, tmp_path):
    me, key, chain = his
    r = _ship(me, chain, tmp_path)
    assert r.status == "shipped", r.errors
    assert len(chain._store) == 2
    for blob in chain._store.values():
        assert blob[:4] != b"\x28\xb5\x2f\xfd" and WORDS not in blob, "no packed file and no words can be seen"
    memos = list(chain._memos.values())
    assert memos and all(";url=raw:" in m and ";iv=" in m for m in memos), "the note on the chain says that it is locked, and gives what is needed besides the key"

    back = tmp_path / "back"

    async def walk(k=bytes(key)):
        return await resurrect_from_chain(
            titan_id="luna", keypair_bytes=k, titan_pubkey=str(key.pubkey()), sig_lister=lambda: chain.list_memos(""), memo_fetcher=chain.read_memo,
            arweave_fetch=chain.get_bytes, arweave_fetch_to_file=chain.get_to_file, arc_to_target=lambda c, a: str(back / a), scratch_dir=str(tmp_path / "s2"))
    got = asyncio.run(walk())
    assert got.status == "resurrected", got.errors
    assert (back / "memory.txt").read_bytes() == WORDS * 4000
    assert (back / "timechain/chain_main.bin").read_bytes() == Path("data/timechain/chain_main.bin").read_bytes()
    assert asyncio.run(walk(bytes(Keypair()))).status == "halted", "another key opens nothing"


def test_no_caller_can_leave_the_lock_out():
    for f in (pipeline.upload_tier, pipeline.ship_tier, pipeline.run_unified_event, pipeline.ship_staged_event):
        assert inspect.signature(f).parameters["lock"].default is inspect.Parameter.empty, f.__name__


@pytest.mark.parametrize("lock", [None, "no iv"])
def test_a_lock_that_does_not_lock_stops_the_upload(his, tmp_path, lock):
    me, _key, chain = his

    class Open:
        def lock_file(self, src, dst, component, sha):
            Path(dst).write_bytes(Path(src).read_bytes())
            return ""
    me.backup_lock = lambda: Open() if lock else None
    r = _ship(me, chain, tmp_path)
    assert r.status == "failed" and chain._store == {} and chain._memos == {}


def test_without_his_key_there_is_no_backup_instead_of_an_open_one(his):
    me, _key, _chain = his
    Path("data/titan_identity_keypair.json").unlink()
    with pytest.raises(OSError):
        me.backup_lock()


def test_a_new_event_without_a_lock_gets_no_note_on_the_chain(his):
    me, _key, chain = his
    event = dict(event_id="e" * 32, ts=1, event_type="baseline", event_merkle_root="a" * 64, components=[{"tier": "PT", "tx_id": "tx", "arc": "b" * 64}], prev_sig=None)
    assert asyncio.run(me.commit_event_v3_chain(**event)) is None and chain._memos == {}
    assert asyncio.run(me.commit_event_v3_chain(**event, commit_state=False)), "an event from before 2026-12-28 can still be written down as what it is"
    assert ";url=enc:" in next(iter(chain._memos.values()))


def test_a_large_file_is_locked_and_opened_in_pieces(tmp_path):
    import hashlib
    import tracemalloc
    lock = BackupLock(bytes(Keypair()), "P")
    src = tmp_path / "a"
    with open(src, "wb") as f:
        for _ in range(48):
            f.write(os.urandom(1 << 20))
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    tracemalloc.start()
    iv = lock.lock_file(str(src), str(tmp_path / "b"), "soul", sha)
    lock.open_file(str(tmp_path / "b"), str(tmp_path / "c"), "soul", sha[:32], iv)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert hashlib.sha256((tmp_path / "c").read_bytes()).hexdigest() == sha and peak < 16 << 20
    raw = bytearray((tmp_path / "b").read_bytes())
    raw[1000] ^= 1
    (tmp_path / "b").write_bytes(raw)
    with pytest.raises(Exception):
        lock.open_file(str(tmp_path / "b"), str(tmp_path / "d"), "soul", sha[:32], iv)
    assert not (tmp_path / "d").exists(), "nothing of a changed file is left lying about"


def test_there_is_no_setting_that_opens_a_backup():
    schema = (ROOT / "titan_hcl/config_schema.toml").read_text()
    example = tomllib.loads((ROOT / "titan_hcl/config.toml.example").read_text())
    assert "encryption" not in schema and not [k for k in example["backup"] if "encrypt" in k]


@pytest.mark.parametrize("trouble", ["cannot be fetched", "cannot be read", "busy once"])
def test_a_recovery_that_misses_the_newest_day_does_not_call_itself_complete(his, tmp_path, monkeypatch, trouble):
    """The last note of a chain can be missing without breaking the chain, so nothing else would show it."""
    me, key, chain = his
    monkeypatch.setattr("titan_hcl.logic.restore_worker.WAIT_S", 0)
    assert _ship(me, chain, tmp_path).status == "shipped"
    first_day = set(chain._memos)
    Path("data/memory.txt").write_bytes(b"a new day")
    r = _ship(me, chain, tmp_path)
    assert r.status == "shipped" and r.event_type == "incremental", r.errors
    newest = next(s for s, m in chain._memos.items() if s not in first_day and ";tier=PT;" in m)
    asked = []

    async def read(sig):
        if sig in first_day:
            return chain._memos[sig]
        asked.append(sig)
        if trouble == "cannot be read" and sig == newest:
            return chain._memos[sig].replace("typ=I", "typ=X")
        if trouble == "cannot be fetched" or (trouble == "busy once" and asked.count(sig) == 1):
            raise RuntimeError("429")
        return chain._memos[sig]

    async def back(**k):
        return await resurrect_from_chain(
            titan_id="luna", keypair_bytes=bytes(key), titan_pubkey=str(key.pubkey()), sig_lister=lambda: chain.list_memos(""), memo_fetcher=read,
            arweave_fetch=chain.get_bytes, arweave_fetch_to_file=chain.get_to_file, arc_to_target=lambda c, a: str(tmp_path / "back" / a), scratch_dir=str(tmp_path / "s3"), **k)
    got = asyncio.run(back())
    if trouble == "busy once":
        assert got.status == "resurrected" and (tmp_path / "back/memory.txt").read_bytes() == b"a new day"
        return
    assert got.status == "halted" and got.halt_reason == "notes_unread" and not (tmp_path / "back").exists(), got
    assert newest[:12] in " ".join(got.errors)
    if trouble == "cannot be fetched":
        assert asyncio.run(back(best_effort=True)).status == "resurrected_partial", "on purpose it goes on, and says that something is missing"
        assert (tmp_path / "back/memory.txt").read_bytes() == WORDS * 4000
