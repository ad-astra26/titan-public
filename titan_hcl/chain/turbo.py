"""The road to Arweave: ArDrive Turbo, a service that takes SOL and stores on Arweave (Arweave itself takes only
its own coin).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import time
from typing import NamedTuple, Optional, Union

import httpx

logger = logging.getLogger(__name__)

PIECE = 10 << 20            # the service takes 5 to 500 MiB
AT_ONCE = 4
WAIT_S = 1.0                # unit of the pauses between tries
PAYMENTS = os.path.join("data", "backups", ".arweave_payments.json")
FORGET_AFTER_S = 300        # a transaction that is not in the chain by then never will be: its block hash is too old


class Hosts(NamedTuple):
    upload: str
    payment: str
    solana: str             # where the SOL goes. Written here on purpose: an address that suddenly changes is not paid


PRODUCTION = Hosts("https://upload.ardrive.io/v1", "https://payment.ardrive.io/v1", "HepiT2k93CFQaSB7i3ZNXhybZKn5MeWiv3UkLsaJKk4i")
TEST = Hosts("https://upload.services.ar-io.dev/v1", "https://payment.services.ar-io.dev/v1", "Bg5HnSVtgHVXEGqJYWqxWad9Vrcgva9JrKw3XFSEGvaB")


class TurboError(RuntimeError):
    """It did not work, and nothing is stored."""


def _h(b: bytes) -> bytes:
    return hashlib.sha384(b).digest()


def _number(n: int) -> bytes:
    n, out = n * 2, b""
    while n > 127:
        out += bytes([n & 127 | 128])
        n >>= 7
    return out + bytes([n])


def _tags(tags: dict) -> bytes:
    if not tags:
        return b""
    out = _number(len(tags))
    for k, v in tags.items():
        for x in (str(k).encode(), str(v).encode()):
            out += _number(len(x)) + x
    return out + b"\0"


class NotNotedYet(TurboError):
    """Paid, but the service has not noted it yet. `tx` is the payment."""

    def __init__(self, tx: str):
        super().__init__(f"paid ({tx}), but the service has not noted it yet; it is told again next time")
        self.tx = tx


class Source:
    """A file or bytes, read piece by piece."""

    def __init__(self, src: Union[bytes, str]):
        self._src, self.size = src, os.path.getsize(src) if isinstance(src, str) else len(src)

    def read(self, start: int, n: int) -> bytes:
        if not isinstance(self._src, str):
            return bytes(self._src[start:start + n])
        with open(self._src, "rb") as f:
            f.seek(start)
            return f.read(n)

    def digest(self) -> bytes:
        h, at = hashlib.sha384(), 0
        while piece := self.read(at, 4 << 20):
            h.update(piece)
            at += len(piece)
        if at != self.size:
            raise TurboError("the file changed while it was read")
        return h.digest()


def head_of(key, source: Source, tags: dict) -> tuple[str, bytes]:
    """(the id on Arweave, what stands before the data in the data item)."""
    owner, t = bytes(key.pubkey()), _tags(tags)
    acc = _h(b"list8")
    for x in (b"dataitem", b"1", b"2", owner, b"", b"", t):
        acc = _h(acc + _h(_h(b"blob%d" % len(x)) + _h(x)))
    acc = _h(acc + _h(_h(b"blob%d" % source.size) + source.digest()))
    sig = bytes(key.sign_message(acc))
    name = base64.urlsafe_b64encode(hashlib.sha256(sig).digest()).rstrip(b"=").decode()
    return name, b"\2\0" + sig + owner + b"\0\0" + len(tags).to_bytes(8, "little") + len(t).to_bytes(8, "little") + t


class Turbo:
    def __init__(self, keypair_path: str, rpc_url: str, hosts: Hosts = PRODUCTION):
        self._keypair_path, self._rpc, self._at = keypair_path, rpc_url, hosts

    def _key(self):
        from solders.keypair import Keypair
        with open(self._keypair_path) as f:
            return Keypair.from_bytes(bytes(json.load(f)))

    async def _ask(self, c: httpx.AsyncClient, method: str, url: str, ok=(200, 201, 202), **k) -> httpx.Response:
        why = ""
        for pause in (0, 1, 3, 8, 20):
            await asyncio.sleep(pause * WAIT_S)
            try:
                r = await c.request(method, url, **k)
            except httpx.TransportError as e:
                why = f"{type(e).__name__}: {e}"
                continue
            if r.status_code in ok:
                return r
            why = f"HTTP {r.status_code} {r.text[:200]}"
            if r.status_code < 500 and r.status_code != 429:
                break
        raise TurboError(f"{method} {url.split('?')[0]}: {why}")

    # ── what it costs, what is there ──
    async def _winc(self, c, path: str) -> int:
        return int((await self._ask(c, "GET", self._at.payment + path)).json()["winc"])

    async def price_sol(self, size: int) -> float:
        async with httpx.AsyncClient(timeout=30) as c:
            return await self._winc(c, f"/price/bytes/{size}") / await self._winc(c, "/price/solana/1000000000")

    async def _deposit(self, c) -> int:
        r = await self._ask(c, "GET", f"{self._at.payment}/account/balance/solana", ok=(200, 404), params={"address": str(self._key().pubkey())})
        return int(r.json().get("winc") or 0) if r.status_code == 200 else 0

    async def balance_sol(self) -> float:
        """The deposit, in SOL at today's rate."""
        async with httpx.AsyncClient(timeout=30) as c:
            await self._tell_open_payments(c)
            return await self._deposit(c) / await self._winc(c, "/price/solana/1000000000")

    # ── the upload ──
    async def upload(self, src: Union[bytes, str], *, tags: Optional[dict] = None) -> str:
        source = Source(src)
        name, head = await asyncio.to_thread(head_of, self._key(), source, tags or {})
        size = len(head) + source.size
        async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=20)) as c:
            info = (await self._ask(c, "GET", f"{self._at.upload}/info")).json()
            if size > int(info.get("freeUploadLimitBytes") or 0):
                price, there = await self._winc(c, f"/price/bytes/{size}"), await self._deposit(c)
                if there < price:
                    sol = await self._winc(c, "/price/solana/1000000000")
                    raise TurboError(f"the deposit for Arweave is too small: {price / sol:.5f} SOL needed for {size} bytes, {there / sol:.5f} SOL there. Nothing was sent")
            octets = {"Content-Type": "application/octet-stream"}
            if size <= PIECE * 2:
                receipt = (await self._ask(c, "POST", f"{self._at.upload}/tx/solana", content=head + source.read(0, source.size), headers=octets)).json()
            else:
                receipt = await self._in_pieces(c, head, source, size, octets)
        if receipt.get("id") != name:
            raise TurboError(f"the service gave another id than ours: {receipt.get('id')} instead of {name}")
        logger.info("[Arweave] stored %s (%d bytes)", name, source.size)
        return name

    async def _in_pieces(self, c, head: bytes, source: Source, size: int, octets: dict) -> dict:
        base, v2 = f"{self._at.upload}/chunks/solana", {"x-chunking-version": "2"}
        opened = (await self._ask(c, "GET", f"{base}/-1/-1", params={"chunkSize": PIECE}, headers=v2)).json()
        here, step = f"{base}/{opened['id']}", int(opened.get("chunkSize") or PIECE)
        places = iter(range(0, size, step))

        async def carry():
            for at in places:
                if at < len(head):
                    piece = head[at:at + step]
                    piece += source.read(0, step - len(piece))
                else:
                    piece = await asyncio.to_thread(source.read, at - len(head), step)
                await self._ask(c, "POST", f"{here}/{at}", content=piece, headers={**octets, **v2})

        carriers = [asyncio.create_task(carry()) for _ in range(AT_ONCE)]
        try:
            await asyncio.gather(*carriers)
        finally:
            for t in carriers:
                t.cancel()
        await self._ask(c, "POST", f"{here}/finalize", content=b"", headers={**octets, **v2})
        end = time.monotonic() + 120 + 150 * (size / (1 << 30))
        while True:
            state = (await self._ask(c, "GET", f"{here}/status", headers=v2)).json()
            if state.get("status") == "FINALIZED":
                return state["receipt"]
            if state.get("status") in ("UNDERFUNDED", "INVALID", "APPROVAL_FAILED", "REVOKED") or time.monotonic() > end:
                raise TurboError(f"the service did not take the file: {state.get('status')} (upload {opened['id']})")
            await asyncio.sleep(3 * WAIT_S)

    # ── the deposit ──
    async def fund(self, lamports: int) -> str:
        """Pays `lamports` into the deposit. Returns the transaction; raises when it did not come through."""
        from solders.hash import Hash
        from solders.message import Message
        from solders.pubkey import Pubkey
        from solders.system_program import TransferParams, transfer
        from solders.transaction import Transaction
        async with httpx.AsyncClient(timeout=30) as c:
            await self._tell_open_payments(c)
            if self._open():
                raise TurboError(f"an earlier payment is still open, so none is made: {sorted(self._open())}")
            told = (await self._ask(c, "GET", f"{self._at.payment}/info")).json()["addresses"]["solana"]
            if told != self._at.solana:
                raise TurboError(f"the service names a new address for SOL ({told}); not paid until somebody has looked")
            key = self._key()
            h = Hash.from_string((await self._chain(c, "getLatestBlockhash", [{"commitment": "confirmed"}]))["value"]["blockhash"])
            pay = transfer(TransferParams(from_pubkey=key.pubkey(), to_pubkey=Pubkey.from_string(self._at.solana), lamports=int(lamports)))
            tx = Transaction([key], Message.new_with_blockhash([pay], key.pubkey(), h), h)
            sig = str(tx.signatures[0])
            self._note({**self._open(), sig: {"lamports": int(lamports), "at": time.time()}})
            await self._chain(c, "sendTransaction", [base64.b64encode(bytes(tx)).decode(), {"encoding": "base64", "preflightCommitment": "confirmed"}])
            for _ in range(40):
                if await self._is_in_the_chain(c, sig):
                    break
                await asyncio.sleep(1.5 * WAIT_S)
            await self._tell_open_payments(c)
            if sig in self._open():
                raise NotNotedYet(sig)
            return sig

    async def _chain(self, c, method: str, params: list):
        got = (await self._ask(c, "POST", self._rpc, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})).json()
        if got.get("error"):
            raise TurboError(f"{method}: {got['error'].get('message')}")
        return got["result"]

    async def _is_in_the_chain(self, c, sig: str) -> bool:
        s = (await self._chain(c, "getSignatureStatuses", [[sig], {"searchTransactionHistory": True}]))["value"][0]
        if s and s.get("err"):
            self._note({k: v for k, v in self._open().items() if k != sig})
            raise TurboError(f"the payment {sig} failed in the chain: {s['err']}")
        return bool(s) and s.get("confirmationStatus") in ("confirmed", "finalized")

    async def _tell_open_payments(self, c) -> None:
        for sig, what in self._open().items():
            if await self._is_in_the_chain(c, sig):
                try:
                    got = (await self._ask(c, "POST", f"{self._at.payment}/account/balance/solana", json={"tx_id": sig})).json()
                except TurboError as e:
                    logger.warning("[Arweave] the payment %s is not noted yet: %s", sig, e)
                    continue
                if "creditedTransaction" not in got:
                    continue
            elif time.time() - what["at"] < FORGET_AFTER_S:
                continue
            else:
                logger.warning("[Arweave] the payment %s never reached the chain; nothing was paid", sig)
            self._note({k: v for k, v in self._open().items() if k != sig})

    def _open(self) -> dict:
        try:
            with open(PAYMENTS) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def _note(self, payments: dict) -> None:
        os.makedirs(os.path.dirname(PAYMENTS), exist_ok=True)
        tmp = PAYMENTS + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payments, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, PAYMENTS)
