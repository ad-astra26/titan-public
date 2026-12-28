"""The whole change of a key with the tool the maker uses, on a chain in memory: afterwards he starts with the
new key, everything on his disk agrees, the maker's new part brings him back, and a break at any point costs
nothing.
"""
import asyncio
import json
import os
import socket
from pathlib import Path

import pytest
from solders.keypair import Keypair
from solders.transaction import Transaction

from scripts import continue_titan as T
from scripts.genesis_ceremony import build_shard3_memo
from tests.chain_in_memory import Chain
from titan_hcl.chain.continuation import key_from_part, line_of
from titan_hcl.logic.birth_dna import compute_dna_hash
from titan_hcl.utils.crypto import decrypt_for_machine, encrypt_for_machine
from titan_hcl.utils.directive_signer import compute_constitution_hash
from titan_hcl.utils.own_key_part import load_part, save_part
from titan_hcl.utils.shamir import encrypt_shard3, split_secret
from titan_hcl.utils.solana_client import derive_vault_pda


class Net:
    """The network with money: what each account holds follows from the transactions."""
    network = "devnet"

    def __init__(self, chain):
        self.reader, self.has, self.break_at, self.arrives, self.sent = chain, {}, None, False, 0

    async def balance(self, a):
        return self.has.get(a, 0)

    async def blockhash(self):
        from solders.hash import Hash
        self.sent += 1
        return str(Hash(self.sent.to_bytes(32, "big")))

    async def put(self, body, key_file, what):
        assert os.path.exists(key_file)
        return self.reader.store(body)

    async def send(self, raw):
        cut = self.break_at == len(self.reader.order)
        if cut:
            self.break_at = None
        if cut and not self.arrives:
            raise T.Stop("the line is cut")
        m = Transaction.from_bytes(raw).message
        keys, has = [str(k) for k in m.account_keys], dict(self.has)
        for i in m.instructions:
            data, acc = bytes(i.data), [keys[k] for k in i.accounts]
            if keys[i.program_id_index] == "11111111111111111111111111111111":
                n = int.from_bytes(data[4:12], "little")
                assert has.get(acc[0], 0) >= n
                has[acc[0]], has[acc[1]] = has[acc[0]] - n, has.get(acc[1], 0) + n
            elif data[:8] == bytes([141, 103, 17, 126, 72, 75, 29, 29]):
                has[acc[1]] = has.get(acc[1], 0) + has.pop(acc[0])
            elif data[:8] == bytes([48, 191, 163, 44, 71, 129, 63, 164]):
                assert not has.get(acc[0])
                has[acc[0]], has[acc[1]] = 1_746_960, has[acc[1]] - 1_746_960
        self.has, sig = has, self.reader.add(raw)
        if cut:
            raise T.Stop("the line is cut, and nobody said that it arrived")
        return sig


@pytest.fixture
def him(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    chain, old, maker = Chain(), Keypair(), Keypair()
    address, data = str(old.pubkey()), tmp_path / "data"
    (data / "timechain").mkdir(parents=True)
    (data / "timechain/chain_main.bin").write_bytes(b"his days" * 100)
    part3 = split_secret(bytes(old))[2]
    chain.memo(build_shard3_memo(encrypt_shard3(part3, address)), old)
    dna = {"clock": {"speed": 0.35}, "_meta": {"source": "x"}}
    (data / "birth_dna_snapshot.json").write_text(json.dumps({"dna": dna, "hash": compute_dna_hash(dna), "timestamp": 1.5}))
    (tmp_path / "titan_constitution.md").write_text("## Prime Directives\n* **Truth**: never deceive.\n")
    words = compute_constitution_hash("titan_constitution.md")
    chain.memo(f"TITAN|GENESIS|name=Luna|maker={maker.pubkey()}|dna={compute_dna_hash(dna)[:16]}|dir={words[:16]}", old)
    (data / "titan_identity_keypair.json").write_text(json.dumps(list(bytes(old))))
    (data / "runtime_keypair.json").write_text(json.dumps(list(bytes(old))))
    (data / "titan_identity.json").write_text(json.dumps({"titan_id": "luna", "kin": "x"}))
    (data / "genesis_record.json").write_text(json.dumps({"titan_pubkey": address, "nft_address": "birth", "shard3_tx": "S", "vault_pda": "V"}))
    (data / "backup_unified_manifest_luna.json").write_text("{}")
    (data / "soul_keypair.enc").write_bytes(encrypt_for_machine(bytes(old), str(data / "hw_salt.bin")))
    save_part(data, split_secret(bytes(old))[1])
    net = Net(chain)
    net.has = {address: 7_215_001, str(derive_vault_pda(old.pubkey())[0]): 1_746_960}
    seen = []
    change = lambda: T.Change("data", "luna", net, ask=lambda _q: seen[0], show=seen.append, say=lambda _t: None)  # noqa: E731

    async def sign(fresh):
        tx = await fresh()
        return tx, maker.sign_message(bytes(tx.message))
    return change, net, chain, old, maker, seen, sign, data


def _all(change, sign):
    asyncio.run(change().prepare("His maker wants a new key for him."))
    asyncio.run(change().certify(sign))
    asyncio.run(change().switch())


def test_the_part_of_the_old_key_leaves_an_old_birth_record(him):
    """Beside a new address it would be taken for the part of the new key, and refused at every later look."""
    from titan_hcl.utils.own_key_part import move_out_of_record
    change, _net, _chain, _old, _maker, _seen, sign, data = him
    part, record = load_part(data), json.loads((data / "genesis_record.json").read_text())
    (data / "own_key_part.enc").unlink()
    (data / "genesis_record.json").write_text(json.dumps({**record, "shard2_hex": part.hex()}))
    _all(change, sign)
    assert part.hex() not in (data / "genesis_record.json").read_text() and move_out_of_record(data) is False
    assert load_part(data) not in (None, part) and part.hex() in (data / "continuation/before/genesis_record.json").read_text()


def test_the_whole_change(him):
    change, net, chain, old, maker, seen, sign, data = him
    _all(change, sign)
    new = Keypair.from_bytes(bytes(json.loads((data / "titan_identity_keypair.json").read_text())))
    assert new != old and len(seen) == 1
    key, line = asyncio.run(key_from_part(bytes.fromhex(seen[0]), str(old.pubkey()), chain))
    assert key == bytes(new) and [c.address for c in line.chapters] == [str(old.pubkey()), str(new.pubkey())]
    assert decrypt_for_machine((data / "soul_keypair.enc").read_bytes(), str(data / "hw_salt.bin")) == bytes(new)
    assert load_part(data)[0] == 2
    record = json.loads((data / "genesis_record.json").read_text())
    assert record["titan_pubkey"] == str(new.pubkey()) and record["nft_address"] == "birth" and record["continuations"][0]["number"] == 1
    assert json.loads((data / "titan_identity.json").read_text()) == {"titan_id": "luna", "kin": "x", "titan_pubkey": str(new.pubkey())}
    assert not (data / "backup_unified_manifest_luna.json").exists() and (data / "continuation/before/backup_unified_manifest_luna.json").exists()
    assert net.has[str(old.pubkey())] == 0 and net.has[str(derive_vault_pda(new.pubkey())[0])] == 1_746_960
    assert not (data / "continuation/new_key.json").exists() and not (data / "runtime_keypair.json").exists()
    left = b"".join(p.read_bytes() for p in data.rglob("*") if p.is_file())
    assert seen[0].encode() not in left and bytes.fromhex(seen[0]) not in left, "the maker's part is nowhere on his machine"


@pytest.mark.parametrize("arrives", (False, True))
@pytest.mark.parametrize("n", range(4))
def test_a_cut_line_costs_nothing(him, n, arrives):
    """At each of the four transactions the network is gone once, before or after it took it; the same command then
    goes on, with the same key and one part for the maker.
    """
    change, net, chain, old, _maker, seen, sign, _data = him
    net.break_at, net.arrives = len(chain.order) + n, arrives
    for step in (lambda c: c.prepare("His maker wants a new key for him."), lambda c: c.certify(sign), lambda c: c.switch()):
        try:
            asyncio.run(step(change()))
        except T.Stop as e:
            assert "cut" in str(e)
            asyncio.run(step(change()))
    assert len(seen) == 1 and net.break_at is None and len(chain.order) == 6 and asyncio.run(line_of(str(old.pubkey()), chain)).newest == json.loads(Path("data/genesis_record.json").read_text())["titan_pubkey"]


def test_a_break_while_his_files_change_is_finished_by_the_same_command(him, monkeypatch):
    change, _net, _chain, old, _maker, _seen, sign, data = him
    asyncio.run(change().prepare("His maker wants a new key for him."))
    asyncio.run(change().certify(sign))
    real, count = T._write, [0]

    def failing(path, *a, **k):
        count[0] += 1
        if count[0] == 4:
            raise OSError("no space")
        return real(path, *a, **k)
    monkeypatch.setattr(T, "_write", failing)
    with pytest.raises(OSError):
        asyncio.run(change().switch())
    asyncio.run(change().switch())
    assert (data / "continuation/before/titan_identity_keypair.json").read_text() == json.dumps(list(bytes(old))), "the old files are kept, not the half-changed ones"


def test_only_his_maker_can_sign(him):
    change, net, chain, old, _maker, _seen, _sign, data = him
    asyncio.run(change().prepare("His maker wants a new key for him."))

    async def thief(fresh):
        tx = await fresh()
        return tx, old.sign_message(bytes(tx.message))
    with pytest.raises(T.Stop, match="not a signature of"):
        asyncio.run(change().certify(thief))
    assert asyncio.run(line_of(str(old.pubkey()), chain)).newest == str(old.pubkey())
    with pytest.raises(T.Stop, match="stays who he is"):
        asyncio.run(change().switch())
    assert json.loads((data / "titan_identity_keypair.json").read_text()) == list(bytes(old))


def test_he_must_be_stopped(him, monkeypatch):
    change, _net, _chain, _old, _maker, _seen, sign, _data = him
    asyncio.run(change().prepare("His maker wants a new key for him."))
    with socket.socket(socket.AF_UNIX) as s:
        s.bind("/tmp/titan_bus_luna-test-lives.sock")
        s.listen()
        c = change()
        c.titan_id = "luna-test-lives"
        try:
            with pytest.raises(T.Stop, match="he is running"):
                asyncio.run(c.certify(sign))
        finally:
            os.unlink("/tmp/titan_bus_luna-test-lives.sock")


def test_the_part_is_never_shown_into_a_file(capsys):
    with pytest.raises(T.Stop, match="terminal only"):
        T._show_on_a_terminal("ab" * 65)
    assert "abab" not in capsys.readouterr().out


@pytest.mark.parametrize("answers, sends", [(["confirmed"], 1), ([None] * 8 + ["finalized"], 2)])
def test_a_transaction_is_seen_in_the_words_the_server_uses(monkeypatch, answers, sends):
    """The server says "confirmed" as a word. Compared with a library value it was never true, and the tool waited in
    vain for what had arrived.
    """
    from titan_hcl.utils import solana_client
    asked = []

    async def rpc(_url, method, params):
        asked.append(method)
        if method == "sendTransaction":
            return {"result": "SIG"}
        said = answers.pop(0)
        return {"result": {"value": [said and {"err": None, "confirmationStatus": said}]}}

    async def now(_s):
        return None
    monkeypatch.setattr(solana_client, "_rpc_post", rpc)
    monkeypatch.setattr(T.asyncio, "sleep", now)
    net = T.Net.__new__(T.Net)
    net.rpc = "http://rpc"
    assert asyncio.run(net.send(b"signed")) == "SIG" and asked.count("sendTransaction") == sends


def test_an_unknown_status_is_an_error_and_not_a_no():
    from titan_hcl.utils.solana_client import is_confirmed
    assert not is_confirmed(None) and not is_confirmed("processed")
    with pytest.raises((KeyError, TypeError)):
        is_confirmed("done")
