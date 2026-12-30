"""ChainProvider — one lean async interface for all on-chain I/O."""
from __future__ import annotations

import abc
import asyncio
import hashlib
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Literal, Optional, Union

from titan_hcl.chain.no_key_leaves import refuse_key_material

logger = logging.getLogger(__name__)

HeadStatus = Literal["present", "missing", "unverified"]

# Where a stored file is read, tried in this order. One list for the whole program. A new file is at once at turbo-gateway.com; some large ones from
# before June 2026 answer in time only at gateway.irys.xyz (the service he used then), so it stays.
GATEWAYS = (
    "https://arweave.net",
    "https://turbo-gateway.com",
    "https://gateway.irys.xyz",
    "https://permagate.io",
)
_DEVNET_CACHE = "data/arweave_devnet"
_CHUNK = 1 << 20  # 1 MiB streaming chunk

PutSource = Union[bytes, bytearray, str]  # bytes/bytearray ⇒ data; str ⇒ a path


class ChainProvider(abc.ABC):
    """The only chain verbs the codebase needs. Inject one per process; tests use `FakeChainProvider`."""

    # ── DATA plane — immutable bytes on Arweave ───────────────────
    @abc.abstractmethod
    async def put(self, src: PutSource, *,
                  content_type: str = "application/octet-stream",
                  tags: Optional[dict] = None) -> str:
        """Store `src` (a path → streamed, or bytes → in-memory) and return its tx_id. Honors /3/6."""

    @abc.abstractmethod
    async def get_to_file(self, tx_id: str, dest_path: str) -> bool:
        """Stream the object to `dest_path` in fixed chunks (constant RAM). Returns True on success (file fully written),
        False otherwise.
        """

    @abc.abstractmethod
    async def get_bytes(self, tx_id: str) -> Optional[bytes]:
        """Fetch a SMALL object (memo/JSON) whole. Do NOT use for tarballs — use `get_to_file`."""

    @abc.abstractmethod
    async def head(self, tx_id: str) -> HeadStatus:
        """Reachability without download: `present` (HTTP 200) / `missing` (definitive 404/410) / `unverified`
        (timeout/transient — NOT proven gone). Propagation-tolerant.
        """

    # ── TRUST plane (Solana v3 ZK-memo chain) ─────────────────────
    async def commit_memo(self, memo_text: str, *, state_root: Optional[str] = None,
                          sovereignty_bp: Optional[int] = None) -> Optional[str]:
        raise NotImplementedError("ChainProvider.commit_memo — plan")

    async def read_memo(self, tx_sig: str) -> Optional[str]:
        raise NotImplementedError("ChainProvider.read_memo — plan")

    async def list_memos(self, address: str, *, limit: Optional[int] = None) -> list[str]:
        raise NotImplementedError("ChainProvider.list_memos — plan")

    # ── FUNDING plane (the deposit for Arweave) ──────────────────────────────
    async def balance(self) -> float:
        raise NotImplementedError("ChainProvider.balance — plan")

    async def price(self, size_bytes: int) -> float:
        """What storing a file of this size costs today, in SOL."""
        raise NotImplementedError("ChainProvider.price")

    async def fund(self, amount_sol: float, *, daily_cap_sol: float = 0.0) -> Optional[str]:
        raise NotImplementedError("ChainProvider.fund — plan")


def _is_devnet_tx(tx_id: str) -> bool:
    return isinstance(tx_id, str) and tx_id.startswith("devnet_")


class ArweaveChainProvider(ChainProvider):
    """Real data-plane provider: Arweave through `turbo.Turbo` (mainnet) + local cache (devnet). Absorbs
    `ArweaveStore`'s upload/fetch I/O.
    """

    def __init__(self, *, keypair_path: str, network: str, rpc_url: "str | Callable[[], str]" = "",
                 network_client=None, vault_program_id: Optional[str] = None):
        self._keypair_path = keypair_path
        self._network = (network or "devnet").strip().lower()
        self._server = rpc_url          # a callable: asked each time (`rpc.HisServers`)
        self._devnet = self._network not in ("mainnet", "mainnet-beta")
        # Solana TRUST plane: the signer/sender (a HybridNetworkClient
        # exposing `.pubkey` + `.send_sovereign_transaction`). `commit_memo`
        # REQUIRES it; reads (`read_memo`/`list_memos`) need only `rpc_url`.
        self._network_client = network_client
        self._vault_program_id = vault_program_id

    @property
    def _rpc_url(self) -> str:
        return self._server() if callable(self._server) else self._server

    # ── put ──
    async def put(self, src: PutSource, *,
                  content_type: str = "application/octet-stream",
                  tags: Optional[dict] = None) -> str:
        """The one door to Arweave. Raises `KeyMaterialRefused` before anything leaves when a key, or a part of one, is
        in it.
        """
        tags = tags or {}
        await asyncio.to_thread(refuse_key_material, src if isinstance(src, str) else bytes(src), keypair_path=self._keypair_path)
        if self._devnet:
            return self._devnet_put(src, tags)
        return await self._road().upload(src if isinstance(src, str) else bytes(src), tags={
            "Content-Type": content_type, "App-Name": "Titan-Sovereign-AI", "App-Version": "6.0", **{k: v for k, v in tags.items() if k != "Content-Type"}})

    def _road(self):
        from titan_hcl.chain.turbo import Turbo
        from titan_hcl.utils.solana_client import DEFAULT_MAINNET_RPC
        return Turbo(self._keypair_path, self._rpc_url or DEFAULT_MAINNET_RPC)

    def _devnet_put(self, src: PutSource, tags: dict) -> str:
        data = self._read_src(src)
        store = Path(_DEVNET_CACHE)
        store.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(data).hexdigest()
        tx_id = f"devnet_{h[:43]}"
        (store / f"{tx_id}.data").write_bytes(data)
        try:
            import json
            (store / f"{tx_id}.tags.json").write_text(json.dumps(tags, indent=2))
        except OSError:
            pass
        logger.info("[ChainProvider] devnet put → %s (%d bytes)", tx_id, len(data))
        return tx_id

    @staticmethod
    def _read_src(src: PutSource) -> bytes:
        if isinstance(src, (bytes, bytearray)):
            return bytes(src)
        if isinstance(src, str):
            with open(src, "rb") as f:
                return f.read()
        raise TypeError(f"put src must be bytes or path str, got {type(src).__name__}")

    # ── get_to_file (streamed) ──
    async def get_to_file(self, tx_id: str, dest_path: str) -> bool:
        if _is_devnet_tx(tx_id):
            local = Path(_DEVNET_CACHE) / f"{tx_id}.data"
            if not local.exists():
                return False
            import shutil
            shutil.copyfile(local, dest_path)
            return True
        import asyncio
        import httpx
        os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
        for gw in GATEWAYS:
            for attempt in range(3):
                try:
                    async with httpx.AsyncClient(timeout=300, follow_redirects=True) as c:
                        async with c.stream("GET", f"{gw}/{tx_id}") as resp:
                            if resp.status_code == 200:
                                with open(dest_path, "wb") as fh:
                                    async for chunk in resp.aiter_bytes(_CHUNK):
                                        fh.write(chunk)
                                return True
                            if resp.status_code == 429 or resp.status_code >= 500:
                                await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt)))
                                continue
                            break  # 4xx → next gateway
                except Exception as e:
                    logger.debug("[ChainProvider] get_to_file %s/%s… %s",
                                 gw, tx_id[:12], e)
                    await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt)))
        logger.error("[ChainProvider] get_to_file FAILED %s across %s",
                     tx_id[:16], GATEWAYS)
        return False

    # ── get_bytes (small objects only) ──
    async def get_bytes(self, tx_id: str) -> Optional[bytes]:
        if _is_devnet_tx(tx_id):
            local = Path(_DEVNET_CACHE) / f"{tx_id}.data"
            return local.read_bytes() if local.exists() else None
        import asyncio
        import httpx
        for gw in GATEWAYS:
            for attempt in range(3):
                try:
                    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as c:
                        resp = await c.get(f"{gw}/{tx_id}")
                    if resp.status_code == 200:
                        return resp.content
                    if resp.status_code == 429 or resp.status_code >= 500:
                        await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt)))
                        continue
                    break
                except Exception:
                    await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt)))
        return None

    # ── head (reachability, no download) ──
    async def head(self, tx_id: str, *, timeout: int = 30, attempts: int = 2) -> HeadStatus:
        if _is_devnet_tx(tx_id):
            local = Path(_DEVNET_CACHE) / f"{tx_id}.data"
            return "present" if local.exists() else "missing"
        last = ""
        for gw in GATEWAYS:
            for _ in range(max(1, attempts)):
                try:
                    import asyncio
                    req = urllib.request.Request(f"{gw}/{tx_id}", method="HEAD")
                    def _head_status(r=req):
                        with urllib.request.urlopen(r, timeout=timeout) as resp:
                            return resp.status
                    status = await asyncio.to_thread(_head_status)
                    if 200 <= status < 300:
                        return "present"
                    last = f"HTTP {status}"
                except urllib.error.HTTPError as e:
                    if e.code in (404, 410):
                        return "missing"  # definitive
                    last = f"HTTP {e.code}"
                except Exception as e:
                    last = str(e)[:48]
        logger.debug("[ChainProvider] head(%s) unverified: %s", tx_id[:16], last)
        return "unverified"

    # ── TRUST plane — absorbs the I/O tail of commit_event_v3_chain ──
    async def commit_memo(self, memo_text: str, *, state_root: Optional[str] = None,
                          sovereignty_bp: Optional[int] = None) -> Optional[str]:
        """Send ONE memo-bearing Solana tx. state_root set ⇒ bundle the ZK-Vault commit_state on the same tx (the event
        HEAD). Mirrors the live commit pattern: ixs = [commit_ix, memo_ix] for the head, [memo_ix] for a tail;
        priority="LOW". Memo BUILDING stays in the caller (`build_v3_memo`).
        """
        if self._network_client is None:
            raise RuntimeError(
                "ChainProvider.commit_memo needs a network_client (Solana signer) "
                "— inject one for the trust plane")
        from titan_hcl.utils.solana_client import (
            build_memo_instruction, build_vault_commit_instruction)
        memo_ix = build_memo_instruction(self._network_client.pubkey, memo_text)
        if memo_ix is None:
            logger.error("[ChainProvider] commit_memo: memo ix build failed")
            return None
        ixs = [memo_ix]
        if state_root is not None:
            try:
                root_bytes = bytes.fromhex(state_root)
            except ValueError:
                logger.error("[ChainProvider] commit_memo: state_root not valid hex")
                return None
            commit_ix = build_vault_commit_instruction(
                self._network_client.pubkey, root_bytes,
                int(sovereignty_bp or 0), self._vault_program_id)
            if commit_ix is not None:
                ixs = [commit_ix, memo_ix]  # commit FIRST, then memo (live order)
        return await self._network_client.send_sovereign_transaction(ixs, priority="LOW")

    async def read_memo(self, tx_sig: str) -> Optional[str]:
        from titan_hcl.utils.solana_client import get_memo_for_tx
        return await get_memo_for_tx(tx_sig, rpc_url=self._rpc_url or None)

    async def list_memos(self, address: str, *, limit: Optional[int] = None) -> list[str]:
        """Signatures for `address`, newest→oldest (the resurrection-walk order). `limit=None` walks the WHOLE chain
        (paginated) — required so a sovereign resurrection sees back to the genesis anchor, not just the latest page.
        """
        from titan_hcl.utils.solana_client import get_signatures_for_address
        return await get_signatures_for_address(
            address, rpc_url=self._rpc_url or None, limit=limit)

    # ── FUNDING plane — the deposit for Arweave, bounded ──────────
    async def balance(self) -> float:
        """The deposit in SOL; the test network has no real one (+inf, so the cap and runway logic treats it as
        unlimited).
        """
        return float("inf") if self._devnet else await self._road().balance_sol()

    async def price(self, size_bytes: int) -> float:
        return 0.0 if self._devnet else await self._road().price_sol(size_bytes)

    async def fund(self, amount_sol: float, *, daily_cap_sol: float = 0.0) -> Optional[str]:
        """Top up the deposit by `amount_sol`, BOUNDED: trimmed to the remaining daily cap (when `daily_cap_sol` > 0),
        and every top-up recorded to the audit log atomically. Returns the fund tx, or None (capped to zero / devnet /
        no-tx). The runway/target DECISION (how much, when) is the caller's — this is the bounded primitive.
        """
        if amount_sol <= 0 or self._devnet:
            return None
        if daily_cap_sol > 0:
            _today, today_total, _n = self._fund_today_total()
            remaining = max(0.0, daily_cap_sol - today_total)
            if remaining <= 0:
                logger.info("[ChainProvider] fund: daily cap %.4f reached (today %.4f)",
                            daily_cap_sol, today_total)
                return None
            amount_sol = min(amount_sol, remaining)
        from titan_hcl.chain.turbo import NotNotedYet
        try:
            tx = await self._road().fund(int(round(amount_sol * 1e9)))
        except NotNotedYet as e:
            self._record_fund(amount_sol, e.tx)         # it is paid, so it counts for the day
            raise
        self._record_fund(amount_sol, tx)
        return tx

    # funding-state accumulator (moved from BackupCascade — funding IS chain I/O;
    # config keys live under [chain.fund] per Q-CP-3). Atomic write + audit jsonl.
    @staticmethod
    def _fund_state_dir() -> str:
        return os.path.join("data", "backups")

    def _fund_today_total(self):
        import json
        import time
        path = os.path.join(self._fund_state_dir(), ".auto_fund_daily.json")
        today = time.strftime("%Y-%m-%d", time.gmtime())
        try:
            with open(path) as f:
                st = json.load(f)
            if st.get("date") != today:
                return today, 0.0, 0
            return today, float(st.get("total_sol", 0.0)), int(st.get("tx_count", 0))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return today, 0.0, 0

    def _record_fund(self, amount_sol: float, tx_id: str) -> None:
        import json
        import time
        d = self._fund_state_dir()
        try:
            os.makedirs(d, exist_ok=True)
            today, total, n = self._fund_today_total()
            new = {"date": today, "total_sol": total + amount_sol,
                   "tx_count": n + 1, "last_tx_id": tx_id, "last_ts": time.time()}
            sp = os.path.join(d, ".auto_fund_daily.json")
            tmp = sp + ".tmp"
            with open(tmp, "w") as f:
                json.dump(new, f)
            os.replace(tmp, sp)
            with open(os.path.join(d, "auto_fund_audit.jsonl"), "a") as f:
                f.write(json.dumps({
                    "ts": time.time(), "amount_sol": round(amount_sol, 6),
                    "tx_id": tx_id,
                    "today_total_sol": round(new["total_sol"], 6)}) + "\n")
        except Exception as e:
            logger.warning("[ChainProvider] fund record failed: %s", e)
