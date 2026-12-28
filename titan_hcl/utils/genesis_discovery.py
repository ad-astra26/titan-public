"""What stands on the chain about a Titan's birth: how the note with a part of his key looks, and his birth
certificate (NFT).
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

import base64

_SHARD3_PREFIX = "TITAN_GENESIS_SHARD3:"
_SHARD3_PIPE_PREFIX = "TITAN|SHARD3|"
_SHARD3_HASH_PREFIX = "TITAN_GENESIS_SHARD3_HASH:"
# The GenesisNFT mint name (genesis_ceremony.py mints "Titan Soul Gen 1").
_GENESIS_NFT_NAME_HINTS = ("titan soul", "titan genesis", "sovereign soul")


async def _rpc(client, rpc_url: str, method: str, params: list) -> dict:
    """Single JSON-RPC POST with retry-with-backoff on 429/5xx (free-tier RPCs rate-limit a full-history resurrection
    walk). Raises on persistent failure.
    """
    import asyncio
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    last = None
    for attempt in range(6):
        resp = await client.post(rpc_url, json=payload)
        if resp.status_code == 429 or resp.status_code >= 500:
            last = resp
            await asyncio.sleep(min(10.0, 0.5 * (2 ** attempt)))   # 0.5,1,2,4,8,10
            continue
        resp.raise_for_status()
        return resp.json()
    last.raise_for_status()          # exhausted retries → surface the last error
    return {}


def _extract_shard3_hex(memo: object) -> Optional[str]:
    """Return the encrypted-shard blob as HEX from a Shard-3 memo, or None."""
    if not memo:
        return None
    s = str(memo)
    if _SHARD3_PIPE_PREFIX in s and "data=" in s:
        b64 = s.split("data=", 1)[1].strip().rstrip('"').strip()
        try:
            return base64.b64decode(b64).hex()
        except Exception:
            return None
    # Hash-only variant → the full shard is NOT on-chain.
    if _SHARD3_HASH_PREFIX in s:
        return None
    # Colon/hex format (current ceremony): TITAN_GENESIS_SHARD3:<hex>
    if _SHARD3_PREFIX in s:
        idx = s.index(_SHARD3_PREFIX) + len(_SHARD3_PREFIX)
        hexstr = s[idx:].strip().rstrip('"').strip()
        try:
            bytes.fromhex(hexstr)
            return hexstr
        except Exception:
            return None
    return None


def _is_genesis_asset(asset: dict) -> bool:
    """Heuristic match for the GenesisNFT among a wallet's DAS assets."""
    content = asset.get("content", {}) or {}
    meta = content.get("metadata", {}) or {}
    name = str(meta.get("name", "")).lower()
    return any(h in name for h in _GENESIS_NFT_NAME_HINTS)


async def find_genesis_nfts(titan_pubkey: str, das_rpc_url: str) -> list[dict]:
    """Every asset of the wallet that is named like a birth certificate."""
    import httpx

    async with httpx.AsyncClient(timeout=20) as client:
        try:
            body = await _rpc(client, das_rpc_url, "getAssetsByOwner", [{
                "ownerAddress": titan_pubkey,
                "page": 1, "limit": 1000,
            }])
        except Exception as e:
            logger.info("[genesis_discovery] getAssetsByOwner unavailable "
                        "(non-DAS RPC?): %s", e)
            return []
    if "error" in body:
        logger.info("[genesis_discovery] DAS error (non-DAS RPC?): %s",
                    body.get("error"))
        return []
    items = (body.get("result") or {}).get("items") or []
    found = [asset for asset in items if _is_genesis_asset(asset)]
    if not found:
        logger.warning("[genesis_discovery] No GenesisNFT among %d owned asset(s).", len(items))
    return found


async def get_asset(nft_address: str, das_rpc_url: str) -> Optional[dict]:
    """DAS `getAsset(nft_address)` — direct fetch when the NFT address is known."""
    import httpx

    async with httpx.AsyncClient(timeout=20) as client:
        try:
            body = await _rpc(client, das_rpc_url, "getAsset", [nft_address])
        except Exception as e:
            logger.info("[genesis_discovery] getAsset unavailable: %s", e)
            return None
    if "error" in body:
        return None
    return body.get("result")


def _asset_json_uri(asset: dict) -> Optional[str]:
    """Extract the off-chain metadata URI from a DAS asset."""
    return ((asset.get("content", {}) or {}).get("json_uri")) or None


async def read_nft_identity(asset: dict) -> dict:
    """Fetch the GenesisNFT's `ar://` metadata and parse the identity it commits."""
    import httpx

    out: dict = {}
    uri = _asset_json_uri(asset)
    if not uri:
        return out
    # Normalize ar:// → gateway URL.
    if uri.startswith("ar://"):
        uri = "https://arweave.net/" + uri[len("ar://"):]
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
            resp = await client.get(uri)
            resp.raise_for_status()
            meta = resp.json()
    except Exception as e:
        logger.info("[genesis_discovery] NFT metadata fetch failed (%s): %s",
                    uri, e)
        return out

    out["metadata"] = meta
    # Recovery block — the wallet-only Shard-3 pointer embedded
    # the NFT's own metadata. Present on Titans minted with the recovery block.
    recovery = meta.get("recovery")
    if isinstance(recovery, dict):
        out["recovery"] = recovery
        if recovery.get("shard3_tx"):
            out["shard3_tx"] = recovery["shard3_tx"]
        if recovery.get("vault_pda"):
            out.setdefault("vault_pda", recovery["vault_pda"])
    # Map Metaplex attributes (trait_type/value) onto the identity fields.
    attr_map = {
        "maker": "maker", "creator": "maker",
        "titan pubkey": "titan_pubkey", "titan address": "titan_pubkey",
        "constitution sha-256": "constitution_sha",
        "constitution sha256": "constitution_sha",
        "birth dna sha-256": "birth_dna_sha",
        "birth dna sha256": "birth_dna_sha",
        "architecture": "architecture",
    }
    for attr in meta.get("attributes", []) or []:
        key = str(attr.get("trait_type", "")).strip().lower()
        field = attr_map.get(key)
        if field and field not in out:
            out[field] = attr.get("value")
    return out


async def discover_identity(birth_address: str, das_rpc_url: str, *, maker: Optional[str], nft_address: Optional[str] = None) -> dict:
    """What his birth certificate says of him (constitution, birth DNA). Only for the report; nothing is restored by
    it.
    """
    seen = [await get_asset(nft_address, das_rpc_url)] if nft_address else []
    for asset in [a for a in seen if a] or await find_genesis_nfts(birth_address, das_rpc_url):
        said = await read_nft_identity(asset)
        if said and (maker is None or said.get("maker") == maker):
            return {"nft_address": asset.get("id") or nft_address, **{k: v for k, v in said.items() if v is not None}}
        logger.warning("[genesis_discovery] %s looks like a birth certificate but names another maker; left out", asset.get("id"))
    return {}
