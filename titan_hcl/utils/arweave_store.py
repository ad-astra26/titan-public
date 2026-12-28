"""titan_hcl/utils/arweave_store.py — Permanent storage on Arweave via Irys."""
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional
from titan_hcl.params import get_params

logger = logging.getLogger(__name__)


ARWEAVE_GATEWAY = "https://arweave.net"
_ARWEAVE_GATEWAYS = [
    "https://gateway.irys.xyz",
    ARWEAVE_GATEWAY,
    "https://permagate.io",
]


class ArweaveStore:
    """Permanent storage on Arweave via Irys REST API."""

    def __init__(self, keypair_path: str = None, network: str = "devnet"):
        """Args: keypair_path: Path to Solana keypair JSON (for funding/signing) network: "devnet" or "mainnet" —
        determines Irys endpoint
        """
        if network != "devnet" and not keypair_path:
            raise ValueError("on mainnet every upload is signed and paid with a key: keypair_path is missing")
        self._keypair_path = keypair_path
        self._network = network

        logger.info("[ArweaveStore] Initialized (network=%s)", network)

    async def upload_json(
        self,
        data: dict,
        tags: dict = None,
        content_type: str = "application/json",
    ) -> Optional[str]:
        """Upload JSON data permanently to Arweave."""
        payload = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
        return await self._upload_bytes(payload, tags, content_type)

    async def upload_file(
        self,
        filepath: str,
        tags: dict = None,
        content_type: str = "application/octet-stream",
    ) -> Optional[str]:
        """Upload a file permanently to Arweave."""
        if not os.path.exists(filepath):
            logger.error("[ArweaveStore] File not found: %s", filepath)
            return None

        with open(filepath, "rb") as f:
            payload = f.read()

        file_tags = {"filename": os.path.basename(filepath)}
        if tags:
            file_tags.update(tags)

        return await self._upload_bytes(payload, file_tags, content_type)

    async def _upload_bytes(
        self,
        payload: bytes,
        tags: dict = None,
        content_type: str = "application/octet-stream",
    ) -> Optional[str]:
        """Upload through the one door, `ArweaveChainProvider.put` (on the test network it stores on the own disk)."""
        from titan_hcl.chain.no_key_leaves import KeyMaterialRefused
        from titan_hcl.chain.provider import ArweaveChainProvider

        all_tags = {
            "Content-Type": content_type,
            "App-Name": "Titan-Sovereign-AI",
            "App-Version": "4.0",
            "Unix-Time": str(int(time.time())),
            **(tags or {}),
        }
        on_mainnet = self._network != "devnet"
        content_type = all_tags.pop("Content-Type")
        try:
            door = ArweaveChainProvider(keypair_path=self._keypair_path or "", network="mainnet" if on_mainnet else "devnet",
                                        rpc_url=self._get_rpc_url() if on_mainnet else "")
            tx_id = await door.put(payload, content_type=content_type, tags=all_tags)
        except KeyMaterialRefused:
            raise
        except Exception as e:
            logger.error("[ArweaveStore] Upload failed: %s", e)
            return None
        logger.info("[ArweaveStore] Uploaded to Arweave: %s (%d bytes)", tx_id[:16], len(payload))
        return tx_id

    def _get_rpc_url(self) -> str:
        from titan_hcl.chain.rpc import solana_address
        return solana_address(get_params("network"))

    async def fetch(self, tx_id: str) -> Optional[bytes]:
        """Fetch data from Arweave by TX ID."""
        import httpx

        # Devnet: fetch from local store
        if tx_id.startswith("devnet_"):
            local_path = Path("data/arweave_devnet") / f"{tx_id}.data"
            if local_path.exists():
                return local_path.read_bytes()
            return None

        import asyncio
        for gw in _ARWEAVE_GATEWAYS:
            for attempt in range(3):
                try:
                    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
                        resp = await client.get(f"{gw}/{tx_id}")
                    if resp.status_code == 200:
                        return resp.content
                    # transient (5xx / Cloudflare 52x / 429) → backoff + retry; a
                    # plain 4xx (404 etc.) → no retry, fall through to next gateway.
                    if resp.status_code == 429 or resp.status_code >= 500:
                        logger.warning("[ArweaveStore] %s/%s… HTTP %d (attempt %d) — retrying",
                                       gw, tx_id[:12], resp.status_code, attempt + 1)
                        await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt)))
                        continue
                    logger.warning("[ArweaveStore] %s/%s… HTTP %d — next gateway",
                                   gw, tx_id[:12], resp.status_code)
                    break
                except Exception as e:
                    logger.warning("[ArweaveStore] %s fetch error: %s — retry/next", gw, e)
                    await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt)))
        logger.error("[ArweaveStore] Fetch %s FAILED across all gateways %s",
                     tx_id[:16], _ARWEAVE_GATEWAYS)
        return None

    async def fetch_to_file(self, tx_id: str, dest_path: str) -> bool:
        """STREAM a tarball from Arweave to `dest_path` in fixed-size chunks — constant memory regardless of tarball size
        (a sovereign restore fetches multi-hundred-MB component tarballs; loading them whole OOMs a small box). Same
        multi-gateway + retry-with-backoff policy as `fetch`. Returns True on success (file fully written), False
        otherwise.
        """
        import asyncio
        import httpx

        if tx_id.startswith("devnet_"):
            local_path = Path("data/arweave_devnet") / f"{tx_id}.data"
            if local_path.exists():
                import shutil
                shutil.copyfile(local_path, dest_path)
                return True
            return False

        for gw in _ARWEAVE_GATEWAYS:
            for attempt in range(3):
                try:
                    async with httpx.AsyncClient(timeout=300, follow_redirects=True) as client:
                        async with client.stream("GET", f"{gw}/{tx_id}") as resp:
                            if resp.status_code == 200:
                                with open(dest_path, "wb") as fh:
                                    async for chunk in resp.aiter_bytes(1 << 20):  # 1 MiB
                                        fh.write(chunk)
                                return True
                            if resp.status_code == 429 or resp.status_code >= 500:
                                logger.warning("[ArweaveStore] stream %s/%s… HTTP %d (attempt %d) — retrying",
                                               gw, tx_id[:12], resp.status_code, attempt + 1)
                                await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt)))
                                continue
                            logger.warning("[ArweaveStore] stream %s/%s… HTTP %d — next gateway",
                                           gw, tx_id[:12], resp.status_code)
                            break
                except Exception as e:
                    logger.warning("[ArweaveStore] %s stream error: %s — retry/next", gw, e)
                    await asyncio.sleep(min(8.0, 0.5 * (2 ** attempt)))
        logger.error("[ArweaveStore] Stream-fetch %s FAILED across all gateways %s",
                     tx_id[:16], _ARWEAVE_GATEWAYS)
        return False

    async def fetch_json(self, tx_id: str) -> Optional[dict]:
        """Fetch and parse JSON from Arweave."""
        data = await self.fetch(tx_id)
        if data:
            return json.loads(data.decode("utf-8"))
        return None

    def get_permanent_url(self, tx_id: str) -> str:
        """Get the permanent URL for an Arweave TX ID."""
        if tx_id.startswith("devnet_"):
            return f"file://data/arweave_devnet/{tx_id}.data"
        return f"{ARWEAVE_GATEWAY}/{tx_id}"
