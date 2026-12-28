"""Offline unit tests for the wallet-only genesis discovery."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_REPO = Path(__file__).resolve().parents[1]
sys.path.append(str(_REPO / "scripts"))

from titan_hcl.utils import genesis_discovery as gd  # noqa: E402
from titan_hcl.utils import shamir  # noqa: E402


# ── fake httpx ───────────────────────────────────────────────────────────


class _FakeResp:
    def __init__(self, data, status=200):
        self._data = data
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._data


class _FakeAsyncClient:
    post_handler = None
    get_handler = None

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, json=None):
        return type(self).post_handler(url, json)

    async def get(self, url):
        return type(self).get_handler(url)


def _patch_httpx(post_handler=None, get_handler=None):
    _FakeAsyncClient.post_handler = staticmethod(post_handler) if post_handler else None
    _FakeAsyncClient.get_handler = staticmethod(get_handler) if get_handler else None
    return patch("httpx.AsyncClient", _FakeAsyncClient)


def _run(coro):
    return asyncio.run(coro)


# ── Shard-3 wallet-history walk ──────────────────────────────────────────


def test_the_whole_history_is_read_also_when_it_has_several_pages():
    from titan_hcl.chain.continuation import SolanaReader

    async def rpc(url, method, params, timeout=20):
        if method == "getFirstAvailableBlock":
            return {"result": 0}
        if params[1].get("before"):
            assert params[1]["before"] == "s999"
            return {"result": [{"signature": "failed", "memo": "x", "slot": 2, "err": {"a": 1}}, {"signature": "oldest", "memo": "[3] abc", "slot": 1, "err": None}]}
        return {"result": [{"signature": f"s{i}", "memo": None, "slot": 5000 - i, "err": None} for i in range(1000)]}
    with patch("titan_hcl.utils.solana_client._rpc_post", rpc):
        got = _run(SolanaReader("http://rpc").history("PUBKEY"))
    assert len(got) == 1001 and got[-1] == ("oldest", "[3] abc") and got[0] == ("s0", "")


def test_extract_shard3_handles_both_onchain_formats():
    """"""
    import base64
    blob = bytes(range(93))  # 12 nonce + 65 shard + 16 tag
    pipe = f'[148] TITAN|SHARD3|v=2.0|data={base64.b64encode(blob).decode()}'
    assert gd._extract_shard3_hex(pipe) == blob.hex()
    # current ceremony: TITAN_GENESIS_SHARD3:<hex>
    colon = f'[207] TITAN_GENESIS_SHARD3:{blob.hex()}'
    assert gd._extract_shard3_hex(colon) == blob.hex()
    # hash-only variant → not recoverable on-chain
    assert gd._extract_shard3_hex("TITAN_GENESIS_SHARD3_HASH:deadbeef") is None
    assert gd._extract_shard3_hex("unrelated memo") is None


# ── GenesisNFT DAS enumeration ───────────────────────────────────────────


def test_only_assets_named_like_a_birth_certificate_are_looked_at():
    owned = {"result": {"items": [
        {"id": "RandomMintXYZ", "content": {"metadata": {"name": "Some PFP"}}},
        {"id": "AKZSCcGenesis", "content": {
            "metadata": {"name": "Titan Soul Gen 1"},
            "json_uri": "ar://2biCzkwG"}},
    ]}}

    def post(url, body):
        assert body["method"] == "getAssetsByOwner"
        return _FakeResp(owned)

    with _patch_httpx(post_handler=post):
        assert [a["id"] for a in _run(gd.find_genesis_nfts("PUBKEY", "http://das"))] == ["AKZSCcGenesis"]


def test_an_rpc_without_the_nft_service_is_no_obstacle():
    def post(url, body):
        return _FakeResp({"error": {"code": -32601, "message": "Method not found"}})

    with _patch_httpx(post_handler=post):
        assert _run(gd.find_genesis_nfts("PUBKEY", "http://publicrpc")) == []
        assert _run(gd.discover_identity("PUBKEY", "http://publicrpc", maker="M")) == {}


def test_a_birth_certificate_from_a_stranger_is_left_out():
    """Anybody can send him an NFT with the right name; the one that names his maker is his, wherever it stands in
    the list.
    """
    owned = {"result": {"items": [{"id": i, "content": {"metadata": {"name": "Titan Soul Gen 1"}, "json_uri": f"ar://{i}"}} for i in ("forged", "true")]}}

    def post(url, body):
        return _FakeResp(owned)

    def get(url):
        return _FakeResp({"attributes": [{"trait_type": "Maker", "value": "Stranger" if url.endswith("forged") else "Maker"}]})
    with _patch_httpx(post_handler=post, get_handler=get):
        assert _run(gd.discover_identity("PUBKEY", "http://das", maker="Maker"))["nft_address"] == "true"


def test_read_nft_identity_parses_attributes():
    meta = {"name": "Titan Soul Gen 1", "attributes": [
        {"trait_type": "Maker", "value": "Bsg2swDJ"},
        {"trait_type": "Titan Pubkey", "value": "J1cdk4f1"},
        {"trait_type": "Constitution SHA-256", "value": "b0428705"},
        {"trait_type": "Birth DNA SHA-256", "value": "b9d60845"},
        {"trait_type": "Architecture", "value": "v6-132D"},
    ]}

    def get(url):
        assert "2biCzkwG" in url and url.startswith("https://arweave.net/")
        return _FakeResp(meta)

    asset = {"content": {"json_uri": "ar://2biCzkwG"}}
    with _patch_httpx(get_handler=get):
        ident = _run(gd.read_nft_identity(asset))
    assert ident["maker"] == "Bsg2swDJ"
    assert ident["constitution_sha"] == "b0428705"
    assert ident["birth_dna_sha"] == "b9d60845"
    assert ident["architecture"] == "v6-132D"


# ──.1a: NFT-embedded recovery pointer ────────────────────


def test_genesis_recovery_block_schema():
    from titan_hcl.logic.birth_dna import genesis_recovery_block
    blk = genesis_recovery_block("3KCXvbShard3", vault_pda="BFgbYh", nft_address="AKZSCc")
    assert blk == {"version": "1.0", "shard3_tx": "3KCXvbShard3",
                   "vault_pda": "BFgbYh", "nft_address": "AKZSCc"}
    # shard3_tx is mandatory
    import pytest as _pt
    with _pt.raises(ValueError):
        genesis_recovery_block("")


def test_build_genesis_nft_metadata_embeds_recovery():
    from titan_hcl.logic.birth_dna import (
        build_genesis_nft_metadata, genesis_recovery_block)
    md = build_genesis_nft_metadata(
        "T1", recovery=genesis_recovery_block("3KCXvbShard3"))
    assert md["recovery"]["shard3_tx"] == "3KCXvbShard3"
    assert md["name"].startswith("Titan Genesis")
    assert isinstance(md["attributes"], list) and md["attributes"]
    # without recovery, no recovery key (legacy/incomplete mint)
    md2 = build_genesis_nft_metadata("T1")
    assert "recovery" not in md2


def test_read_nft_identity_extracts_recovery_block():
    meta = {"name": "Titan Soul Gen 1",
            "attributes": [{"trait_type": "Maker", "value": "Bsg2swDJ"}],
            "recovery": {"version": "1.0", "shard3_tx": "S3FROMNFT",
                         "vault_pda": "BFgbYh"}}

    def get(url):
        return _FakeResp(meta)

    asset = {"content": {"json_uri": "ar://meta"}}
    with _patch_httpx(get_handler=get):
        ident = _run(gd.read_nft_identity(asset))
    assert ident["shard3_tx"] == "S3FROMNFT"
    assert ident["vault_pda"] == "BFgbYh"
    assert ident["recovery"]["shard3_tx"] == "S3FROMNFT"


# ── resurrection._parse_shard1: raw (canonical) vs legacy envelope ───────


def test_parse_shard1_raw_canonical_no_envelope():
    import resurrection
    raw = bytes(range(65))  # a 65-byte shard (x-coord + 64 data)
    shard, pubkey = resurrection._parse_shard1(raw.hex())
    assert shard == raw
    assert pubkey is None  # raw shard carries NO pubkey — supplied via --titan-pubkey


def test_parse_shard1_tolerates_legacy_envelope():
    import resurrection
    raw = bytes(range(65))
    env = shamir.create_maker_envelope(raw, "LEGACYPUBKEY", genesis_tx="oldtx")
    shard, pubkey = resurrection._parse_shard1(env)
    assert shard == raw
    assert pubkey == "LEGACYPUBKEY"


def test_parse_shard1_handles_whitespace_wrapped_hex():
    import resurrection
    raw = bytes(range(65))
    wrapped = "  " + "  ".join(raw.hex()[i:i + 8] for i in range(0, len(raw.hex()), 8)) + "\n"
    shard, _ = resurrection._parse_shard1(wrapped)
    assert shard == raw
