"""The certificate of continuation: a Titan who gets a new key (or whose maker gets a new wallet) stays the same
being, and anybody can check it.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional, Protocol
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

WHAT = "Titan, certificate of continuation"
_B58 = "[1-9A-HJ-NP-Za-km-z]"
_NOTE = re.compile(rf"TITAN\|CONTINUATION\|n=(\d+)\|from=({_B58}{{32,44}})\|to=({_B58}{{32,44}})\|maker=({_B58}{{32,44}})\|maker_after=({_B58}{{32,44}})\|doc=([\w-]+)\|sha256=([0-9a-f]{{64}})$")
_BIRTH = re.compile(r"TITAN[|:]GENESIS\|(?:[^|]*\|)*?maker=([^|\s]*)")


class Unprovable(RuntimeError):
    """It cannot be shown who he is now. Nothing may be restored on a guess."""


class Reader(Protocol):
    async def history(self, address: str) -> list[tuple[str, str]]: ...      # (transaction, its notes), newest first, complete
    async def transaction(self, sig: str) -> bytes: ...                      # as signed
    async def document(self, name: str) -> bytes: ...


@dataclass
class Chapter:
    address: str
    ended_by: Optional[str] = None                                           # the certificate that closed it
    document: dict = field(default_factory=dict)                             # and what it says


@dataclass
class Line:
    chapters: list[Chapter]
    maker: Optional[str]                                                     # who may sign the next one
    birth: dict = field(default_factory=dict)                                # his birth note: tx, name, maker, text

    @property
    def newest(self) -> str:
        return self.chapters[-1].address


# ── the form ──

def document(*, number: int, name: str, old_address: str, new_address: str, maker: str, maker_after: str, date: str, reason: str, follows: str,
             history_until: str, memory: dict, key_part: str, vault: str, old_key: str, birth: dict) -> bytes:
    """The text of the certificate. `history_until`: the last transaction of the old address that still counts as
    his. `old_key`: sealed with the new one, so that with the new key everything from before can still be opened.
    `birth`: what he was born with (`his_birth.text_of`).
    """
    return json.dumps({
        "what": WHAT, "format": 1, "number": number, "name": name, "old_address": old_address, "new_address": new_address, "maker": maker,
        "maker_after": maker_after, "date": date, "reason": reason, "follows": follows, "history_until": history_until, "memory": memory,
        "key_part": key_part, "vault": vault, "old_key": old_key, "birth": birth}, ensure_ascii=False, indent=1).encode()


def note(body: bytes, name_on_arweave: str) -> str:
    d = json.loads(body)
    text = (f"TITAN|CONTINUATION|n={d['number']}|from={d['old_address']}|to={d['new_address']}|maker={d['maker']}|maker_after={d['maker_after']}"
            f"|doc={name_on_arweave}|sha256={hashlib.sha256(body).hexdigest()}")
    if not _NOTE.match(text):
        raise ValueError("an address or a name in it is not well formed")
    return text


def _seal_key(new_key: bytes) -> bytes:
    from titan_hcl.logic.backup_crypto import derive_backup_key, derive_master_key
    from solders.keypair import Keypair
    return derive_backup_key(derive_master_key(new_key, str(Keypair.from_bytes(new_key).pubkey())), "continuation", "old_key")


def seal_old_key(new_key: bytes, old_key: bytes) -> str:
    import os
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    iv = os.urandom(12)
    return base64.b64encode(iv + AESGCM(_seal_key(new_key)).encrypt(iv, old_key, WHAT.encode())).decode()


def open_old_key(new_key: bytes, doc: dict) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    raw = base64.b64decode(doc["old_key"])
    return AESGCM(_seal_key(new_key)).decrypt(raw[:12], raw[12:], WHAT.encode())


# ── the check ──

def signed_notes(raw: bytes) -> tuple[set[str], list[str]]:
    """(who signed this transaction, its notes). The signatures are checked here, not believed."""
    from solders.transaction import VersionedTransaction
    from titan_hcl.utils.solana_client import MEMO_PROGRAM_ID
    tx = VersionedTransaction.from_bytes(raw)
    m, keys = tx.message, [str(k) for k in tx.message.account_keys]
    if not all(tx.verify_with_results()):
        raise Unprovable("a transaction with a wrong signature: this RPC server does not tell the truth")
    return set(keys[:m.header.num_required_signatures]), [
        bytes(i.data).decode("utf-8", "replace") for i in m.instructions if i.program_id_index < len(keys) and keys[i.program_id_index] == MEMO_PROGRAM_ID]


async def _read(chain: Reader, sig: str) -> tuple[set[str], list[str]]:
    try:
        raw = await chain.transaction(sig)
    except Exception as e:
        raise Unprovable(f"the note {sig} cannot be read ({e}), and it may be the one that counts. Try again, best with a better RPC address") from e
    return signed_notes(raw)


async def _birth(address: str, history: list[tuple[str, str]], chain: Reader) -> Optional[dict]:
    """His oldest own birth note; None when this address has none (then it is not his first)."""
    for sig, notes in reversed(history):
        if _BIRTH.search(notes or ""):
            signers, texts = await _read(chain, sig)
            found = next(((m.group(1), t) for t in texts if (m := _BIRTH.match(t))), None)
            if address in signers and found is not None:
                name = re.search(r"\|name=([^|]+)", found[1])
                return {"tx": sig, "maker": found[0], "name": name[1] if name else "", "text": found[1]}
    return None


async def _certificates(address: str, history: list[tuple[str, str]], chain: Reader) -> list[tuple[str, re.Match]]:
    """Every certificate in this history that is signed by all it names, oldest first."""
    out = []
    for sig, notes in reversed(history):
        if "TITAN|CONTINUATION|" not in (notes or ""):
            continue
        signers, texts = await _read(chain, sig)
        for m in filter(None, map(_NOTE.match, texts)):
            if {m[2], m[3], m[4], m[5]} <= signers and address in (m[2], m[3]):
                out.append((sig, m))
            else:
                logger.warning("[Continuation] %s is not signed by everybody it names; passed over", sig)
    return out


async def _document(chain: Reader, m: re.Match) -> dict:
    try:
        body = await chain.document(m[6])
    except Exception as e:
        raise Unprovable(f"the document {m[6]} of certificate no. {m[1]} cannot be read: {e}") from e
    if hashlib.sha256(body).hexdigest() != m[7]:
        raise Unprovable(f"the document {m[6]} does not have the fingerprint that was signed")
    return json.loads(body)


async def line_of(address: str, chain: Reader) -> Line:
    """All his addresses from the birth to today, from any one of them. Raises `Unprovable`."""
    history = await chain.history(address)
    first, seen = address, {address}
    while (birth := await _birth(first, history, chain)) is None:
        came = [m for _, m in await _certificates(first, history, chain) if m[3] == first and m[2] not in seen]
        if not came:
            if first == address:
                return Line([Chapter(address)], None)                        # nothing is claimed about this address, so there is nothing to follow
            raise Unprovable(f"no birth note at {first}, where the certificates lead back to")
        first = came[-1][2]
        seen.add(first)
        history = await chain.history(first)

    chapters, at, walked, maker = [], first, set(), birth["maker"]
    while True:
        walked.add(at)
        next_ = None
        for sig, m in await _certificates(at, history, chain):
            if m[2] != at:
                continue
            if not re.fullmatch(_B58 + "{32,44}", maker):
                raise Unprovable(f"his birth note names his maker only in part ({maker!r}), so no certificate can be checked against it")
            if m[4] != maker:
                logger.warning("[Continuation] %s is signed by %s, who is not his maker; passed over", sig, m[4])
            elif m[3] == at:
                maker = m[5]                                                 # only the wallet of his maker changes
            else:
                next_ = (sig, m)                                             # the newest counts: a first try may have been given up
        if next_ is None:
            chapters.append(Chapter(at))
            break
        sig, m = next_
        chapters.append(Chapter(at, sig, await _document(chain, m)))
        at, maker = m[3], m[5]
        if at in walked:
            raise Unprovable("the certificates lead in a circle")
        history = await chain.history(at)
    if address not in walked:
        raise Unprovable(f"{address} is not one of his addresses: the certificate that leads there is not signed by his maker")
    return Line(chapters, maker if re.fullmatch(_B58 + "{32,44}", maker) else None, birth)


class SolanaReader:
    """The chain and Arweave, as they are, for somebody who may know only a server that forgets."""

    NO_TITAN_BEFORE = 400_000_000    # a slot of early 2026 on mainnet, of 2025 on the test network
    TRIES, PAUSE, ANSWER_IN, OTHERS_HAVE = 4, 2.0, 75.0, 120.0      # seconds; the free archive is slow, and hanging up early is the same as not asking

    def __init__(self, rpc_url: str, network: str = "mainnet"):
        from titan_hcl.chain import rpc
        from titan_hcl.chain.provider import ArweaveChainProvider
        self._servers = list(dict.fromkeys([rpc_url, *rpc.ARCHIVES[network]]))
        self._back: dict[str, bool] = {}
        self._lists_from = rpc_url
        self._known: dict[str, dict[str, tuple[int, str]]] = {}
        self._store = ArweaveChainProvider(keypair_path="", network=network, rpc_url=rpc_url)

    async def _ask(self, url: str, method: str, params: list):
        """What this server answers. It is asked again when it fails: the free archive says "please try again" now and
        then. An address can hold a key, so only its host is named.
        """
        import httpx
        from titan_hcl.utils.solana_client import _rpc_post
        why = ""
        for n in range(self.TRIES):
            if n:
                await asyncio.sleep(self.PAUSE)
            try:
                return (await _rpc_post(url, method, params, timeout=self.ANSWER_IN)).get("result")
            except httpx.HTTPStatusError as e:
                why = f"HTTP {e.response.status_code}"
            except Exception as e:  # noqa: BLE001 — said below, and another server is asked
                why = (f"{type(e).__name__} {e}" if str(e) else type(e).__name__).replace(url, "…")
        raise RuntimeError(f"{urlsplit(url).hostname}: {why}")

    async def _goes_back(self, url: str) -> bool:
        if url not in self._back:
            first = await self._ask(url, "getFirstAvailableBlock", [])
            self._back[url] = isinstance(first, int) and first <= self.NO_TITAN_BEFORE
        return self._back[url]

    async def _list(self, url: str, address: str) -> dict[str, tuple[int, str]]:
        if not await self._goes_back(url):
            raise RuntimeError(f"{urlsplit(url).hostname}: keeps only the newest notes")
        out, before = {}, {}
        while True:
            page = await self._ask(url, "getSignaturesForAddress", [address, {"limit": 1000, "commitment": "confirmed", **before}])
            if not isinstance(page, list):
                raise RuntimeError(f"{urlsplit(url).hostname}: gave no list")
            out.update({e["signature"]: (e["slot"], e.get("memo") or "") for e in page if not e.get("err")})
            if len(page) < 1000:
                return out
            before = {"before": page[-1]["signature"]}

    async def history(self, address: str) -> list[tuple[str, str]]:
        """Newest first. The first time every server is asked; later the one that answered is enough, for what is old is
        known by then.
        """
        known, whys, servers = self._known.get(address), [], sorted(self._servers, key=lambda u: u != self._lists_from)
        asked = [asyncio.create_task(self._list(url, address)) for url in (servers if known is None else servers[:1])]
        lists = [known] if known is not None else []
        fresh = False
        for n, url in enumerate(servers):
            if n == len(asked):
                asked.append(asyncio.create_task(self._list(url, address)))
            try:
                lists.insert(0, await asyncio.wait_for(asked[n], self.OTHERS_HAVE if fresh else None))
                self._lists_from, fresh = self._lists_from if fresh else url, True
            except Exception as e:  # noqa: BLE001 — kept for the message; one server that answers is enough
                whys.append(str(e) or f"{urlsplit(url).hostname}: too slow")
            if fresh and known is not None:
                break
        if not fresh:
            raise Unprovable(f"no server of Solana shows the whole history of {address} ({'; '.join(whys)}). Nothing is lost, it stands on the chain. Try again later, or with "
                             "a server that keeps everything: a free address from alchemy.com does, given with --rpc-url")
        whole = dict(max(lists, key=len))
        for one in lists:
            for sig, (slot, notes) in one.items():
                have = whole.setdefault(sig, (slot, notes))
                if have[0] != slot:
                    raise Unprovable(f"the servers of Solana contradict each other about when {sig} was written")
                whole[sig] = (slot, have[1] or notes)
        self._known[address] = whole
        return [(sig, notes) for sig, (_slot, notes) in sorted(whole.items(), key=lambda e: -e[1][0])]

    async def transaction(self, sig: str) -> bytes:
        from solders.transaction import VersionedTransaction
        whys = []
        for url in sorted(self._servers, key=lambda u: not self._back.get(u, True)):                 # those that forget are asked last
            try:
                got = await self._ask(url, "getTransaction", [sig, {"encoding": "base64", "commitment": "confirmed", "maxSupportedTransactionVersion": 0}])
                if not got:
                    raise RuntimeError(f"{urlsplit(url).hostname}: does not have it")
                raw = base64.b64decode(got["transaction"][0])
                if str(VersionedTransaction.from_bytes(raw).signatures[0]) != sig:
                    raise RuntimeError(f"{urlsplit(url).hostname}: gave another transaction")
                return raw
            except Exception as e:  # noqa: BLE001 — kept for the message; the next server is asked
                whys.append(str(e))
        raise RuntimeError("; ".join(whys))

    async def document(self, name: str) -> bytes:
        body = await self._store.get_bytes(name)
        if body is None:
            raise RuntimeError("no gateway has it")
        return body


# ── what a recovery needs ──

async def key_from_part(part: bytes, address: str, chain: Reader, more_parts: tuple[bytes, ...] = ()) -> tuple[bytes, Line]:
    """His key from one part, and the parts on the chain (or `more_parts`). Every candidate is tried: a note that
    only looks like a part opens nothing.
    """
    from solders.keypair import Keypair
    from titan_hcl.utils.genesis_discovery import _extract_shard3_hex
    from titan_hcl.utils.shamir import combine_shares, decrypt_shard3
    line, seen = await line_of(address, chain), 0
    for chapter in reversed(line.chapters):
        found = [bytes.fromhex(h) for _, notes in reversed(await chain.history(chapter.address)) if (h := _extract_shard3_hex(notes))]
        for sealed in [*found, *more_parts]:
            seen += 1
            try:
                key = combine_shares([part, decrypt_shard3(sealed, chapter.address)])
                if str(Keypair.from_bytes(key).pubkey()) != chapter.address:
                    continue
            except Exception:  # noqa: BLE001 — a candidate that does not open is the normal case here
                continue
            if chapter is not line.chapters[-1]:
                raise Unprovable(f"this part belongs to his earlier address {chapter.address}. On {chapter.document.get('date')} he got a new key ({chapter.document.get('reason')}). "
                                 f"His address is {line.newest} now: use the part you were given then")
            return key, line
    raise Unprovable(f"your part and the {seen} part(s) found on the chain do not give the key of {line.newest}" if seen else f"there is no part of a key on the chain for {line.newest}")


async def his_part_on_the_chain(address: str, chain: Reader) -> str:
    """The transaction with his part of the key at this address (his own note, the oldest), or ""."""
    from titan_hcl.utils.genesis_discovery import _extract_shard3_hex
    for sig, notes in reversed(await chain.history(address)):
        if _extract_shard3_hex(notes) and address in (await _read(chain, sig))[0]:
            return sig
    return ""


def bring_record_up_to_date(data_dir: str, line: Line, *, titan_id: str = "", network: str = "mainnet", key_part: str = "") -> bool:
    """`genesis_record.json` as his chain proves it. After a continuation: the address, part and vault of today, and
    beside them what he was born with. On an empty machine it is written new, because it is in no backup. True
    when something changed.
    """
    import os
    from titan_hcl.utils.solana_client import derive_vault_pda
    from solders.pubkey import Pubkey
    path, past = os.path.join(data_dir, "genesis_record.json"), [c for c in line.chapters if c.document]
    record = {}
    if os.path.exists(path):
        with open(path) as f:
            record = json.load(f)
    if not record and not line.birth or record.get("titan_pubkey") == line.newest and len(record.get("continuations") or []) == len(past):
        return False
    first = line.chapters[0].address
    if not record.get("titan_pubkey"):                                       # new, or only the addresses of his birth so far
        record = {**record, "titan_pubkey": first, "titan_id": titan_id, "name": line.birth["name"], "network": network, "genesis_tx": line.birth["tx"], "read_from": "his own notes on the chain"}
    if past:
        record.setdefault("born_with", {"titan_pubkey": first, **{k: record[k] for k in ("shard3_tx", "vault_pda") if record.get(k)}})
        record["continuations"] = [{"number": c.document["number"], "certificate_tx": c.ended_by, **{k: c.document[k] for k in ("date", "reason", "old_address", "new_address")}} for c in past]
        for part in ("shard2_hex", "shard3_encrypted_hex"):                      # parts of the old key
            record.pop(part, None)
    vault = derive_vault_pda(Pubkey.from_string(line.newest))
    record.update(titan_pubkey=line.newest, maker=line.maker or record.get("maker", ""), shard3_tx=past[-1].document["key_part"] if past else key_part, vault_pda=str(vault[0]) if vault else "")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return True
