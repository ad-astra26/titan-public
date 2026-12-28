"""A Solana in memory for tests of births, certificates and recoveries: real signed transactions, a history per
address, documents.
"""
from __future__ import annotations

import hashlib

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
