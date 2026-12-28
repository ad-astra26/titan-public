"""A Solana in memory for tests of births, certificates and recoveries: real signed transactions, a history per
address, documents.
"""
from __future__ import annotations

import hashlib
import json
import os

from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.message import Message
from solders.pubkey import Pubkey
from solders.transaction import Transaction

from titan_hcl.utils.solana_client import MEMO_PROGRAM_ID


class Chain:
    def __init__(self):
        self.txs, self.order, self.docs, self.unreadable = {}, [], {}, set()

    def add(self, raw: bytes) -> str:
        """Takes a transaction as the network does: every signature must be right."""
        tx = Transaction.from_bytes(raw)
        tx.verify()
        sig = str(tx.signatures[0])
        self.txs[sig] = raw
        self.order.append(sig)
        return sig

    def memo(self, text: str, *signers: Keypair, mentions: tuple = ()) -> str:
        ix = Instruction(Pubkey.from_string(MEMO_PROGRAM_ID), text.encode(), [AccountMeta(k.pubkey(), True, False) for k in signers])
        also = [Instruction(Pubkey.from_string(MEMO_PROGRAM_ID), b"", [AccountMeta(Pubkey.from_string(a), False, False)]) for a in mentions]
        h = Hash(hashlib.sha256(b"%d" % len(self.order)).digest())
        return self.add(bytes(Transaction(list(signers), Message.new_with_blockhash([ix, *also], signers[0].pubkey(), h), h)))

    def store(self, body: bytes) -> str:
        name = "doc" + hashlib.sha256(body).hexdigest()[:40]
        self.docs[name] = body
        return name

    # what a reader sees
    async def history(self, address: str) -> list[tuple[str, str]]:
        out = []
        for sig in reversed(self.order):
            m = Transaction.from_bytes(self.txs[sig]).message
            if address in [str(k) for k in m.account_keys]:
                memos = [bytes(i.data).decode() for i in m.instructions if str(m.account_keys[i.program_id_index]) == MEMO_PROGRAM_ID and i.data]
                out.append((sig, "; ".join(f"[{len(t)}] {t}" for t in memos)))
        return out

    async def transaction(self, sig: str) -> bytes:
        if sig in self.unreadable:
            raise RuntimeError("the node does not have it")
        return self.txs[sig]

    async def document(self, name: str) -> bytes:
        if name not in self.docs:
            raise RuntimeError("no gateway has it")
        return self.docs[name]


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
        from scripts.continue_titan import Stop
        cut = self.break_at == len(self.reader.order)
        if cut:
            self.break_at = None
        if cut and not self.arrives:
            raise Stop("the line is cut")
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
            raise Stop("the line is cut, and nobody said that it arrived")
        return sig


def give_a_birth(root, chain: Chain, key: Keypair, maker: Keypair, titan_id: str) -> None:
    """What a birth leaves on his disk and on the chain, for a Titan with this key in the folder `root`."""
    from scripts.genesis_ceremony import build_shard3_memo
    from titan_hcl.logic.birth_dna import compute_dna_hash
    from titan_hcl.utils.crypto import encrypt_for_machine
    from titan_hcl.utils.directive_signer import compute_constitution_hash
    from titan_hcl.utils.own_key_part import save_part
    from titan_hcl.utils.shamir import encrypt_shard3, split_secret
    data, address, parts = root / "data", str(key.pubkey()), split_secret(bytes(key))
    chain.memo(build_shard3_memo(encrypt_shard3(parts[2], address)), key)
    dna = {"clock": {"speed": 0.35}, "_meta": {"source": "x"}}
    (data / "birth_dna_snapshot.json").write_text(json.dumps({"dna": dna, "hash": compute_dna_hash(dna), "timestamp": 1.5}))
    (root / "titan_constitution.md").write_text("## Prime Directives\n* **Truth**: never deceive.\n")
    words = compute_constitution_hash(str(root / "titan_constitution.md"))
    chain.memo(f"TITAN|GENESIS|name=Luna|maker={maker.pubkey()}|dna={compute_dna_hash(dna)[:16]}|dir={words[:16]}", key)
    for name in ("titan_identity_keypair.json", "runtime_keypair.json"):
        (data / name).write_text(json.dumps(list(bytes(key))))
    (data / "titan_identity.json").write_text(json.dumps({"titan_id": titan_id, "titan_pubkey": address}))
    (data / "genesis_record.json").write_text(json.dumps({"titan_pubkey": address, "nft_address": "birth", "shard3_tx": "S", "vault_pda": "V"}))
    (data / "soul_keypair.enc").write_bytes(encrypt_for_machine(bytes(key), str(data / "hw_salt.bin")))
    save_part(data, parts[1])
