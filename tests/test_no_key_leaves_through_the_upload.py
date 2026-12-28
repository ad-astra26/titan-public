"""What goes to Arweave stays there for ever and everybody can read it. One door leads there, and nothing with a
key or a part of a key in it passes.
"""
import asyncio
import base64
import io
import json
import os
import re
import tarfile
from pathlib import Path

import pytest
import zstandard
from solders.keypair import Keypair

from titan_hcl.chain import ArweaveChainProvider
from titan_hcl.chain import provider as provider_mod
from titan_hcl.chain.no_key_leaves import KeyMaterialRefused
from titan_hcl.utils import irys_persistent_client, shamir
from titan_hcl.utils.arweave_store import ArweaveStore
from titan_hcl.utils.own_key_part import save_part

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def his(tmp_path, monkeypatch):
    """A Titan with a key and his own part, and an Arweave that only notes what reaches it."""
    monkeypatch.chdir(tmp_path)
    key = bytes(Keypair())
    parts = shamir.split_secret(key)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/titan_identity_keypair.json").write_text(json.dumps(list(key)))
    save_part(tmp_path / "data", parts[1])
    arrived = []

    class Daemon:
        async def upload_file(self, path, **k):
            return await self.upload_data(Path(path).read_bytes())

        async def upload_data(self, data, **k):
            arrived.append(data)
            return irys_persistent_client.IrysUploadResult(tx_id="tx", url="u", size_bytes=len(data))

    async def daemon(*a, **k):
        return Daemon()
    monkeypatch.setattr(irys_persistent_client, "get_daemon", daemon)
    return key, parts, arrived


def _packed(content: bytes) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        text = b"".join(b"on day %d he read, slept and wrote %d words\n" % (n, n * 7) for n in range(4000))
        for name, body in (("a.bin", os.urandom(300_000)), ("b.txt", text + content + text)):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    return zstandard.ZstdCompressor().compress(raw.getvalue())


def b58(b):
    from titan_hcl.chain.no_key_leaves import base58
    return base58(b)


FORMS = {
    "bytes": lambda b: b, "hex": lambda b: b.hex().encode(), "HEX": lambda b: b.hex().upper().encode(), "base58": lambda b: b58(b).encode(),
    "base64": base64.b64encode, "base64 in the middle": lambda b: base64.b64encode(b"x" + b + b"yz"), "base64url": base64.urlsafe_b64encode,
    "list": lambda b: json.dumps(list(b)).encode(), "short list": lambda b: json.dumps(list(b), separators=(",", ":")).encode(),
    "indented list": lambda b: json.dumps(list(b), indent=2).encode(),
}


@pytest.mark.parametrize("network", ["mainnet", "devnet"])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("what", ["key", "seed", "his part"])
def test_his_key_and_his_part_are_refused_in_every_form(his, form, what, network):
    key, parts, arrived = his
    secret = {"key": key, "seed": key[:32], "his part": parts[1]}[what]
    door = ArweaveChainProvider(keypair_path="data/titan_identity_keypair.json", network=network)
    with pytest.raises(KeyMaterialRefused) as e:
        asyncio.run(door.put(b"before " + FORMS[form](secret) + b" after"))
    assert arrived == [] and not Path("data/arweave_devnet").exists()
    assert secret.hex() not in str(e.value) and b58(secret) not in str(e.value), "the message itself gives nothing away"


@pytest.mark.parametrize("as_file", [True, False])
def test_it_is_found_inside_a_packed_backup(his, as_file, tmp_path):
    _key, parts, arrived = his
    packed = _packed(parts[1].hex().encode())
    assert parts[1].hex().encode() not in packed, "packed, it cannot be seen from outside"
    src = packed
    if as_file:
        src = str(tmp_path / "event.tar.zst")
        Path(src).write_bytes(packed)
    with pytest.raises(KeyMaterialRefused):
        asyncio.run(ArweaveChainProvider(keypair_path="data/titan_identity_keypair.json", network="mainnet").put(src))
    assert arrived == []


def test_it_is_found_across_the_border_of_two_reads(his, monkeypatch):
    from titan_hcl.chain import no_key_leaves
    monkeypatch.setattr(no_key_leaves, "CHUNK", 4096)
    key, _parts, _arrived = his
    door = ArweaveChainProvider(keypair_path="data/titan_identity_keypair.json", network="mainnet")
    for shift in range(3900, 4100, 13):
        with pytest.raises(KeyMaterialRefused):
            asyncio.run(door.put(b"." * shift + json.dumps(list(key), indent=1).encode() + b"." * 9000))


def test_the_birth_record_of_april_would_have_been_refused(his):
    """The record as it was: every address, and his part under its name. Here it is the part of somebody the machine
    does not know.
    """
    _key, _parts, arrived = his
    stranger = shamir.split_secret(bytes(Keypair()))[1]
    record = {"titan_pubkey": "P", "shard3_tx": "T", "shard2_hex": stranger.hex()}
    store = ArweaveStore(keypair_path="data/titan_identity_keypair.json", network="mainnet")
    with pytest.raises(KeyMaterialRefused):
        asyncio.run(store.upload_json(record))
    assert arrived == []


@pytest.mark.parametrize("form", ["hex", "base58", "list", "indented list"])
def test_a_whole_key_of_somebody_else_is_refused_too(his, form):
    with pytest.raises(KeyMaterialRefused):
        asyncio.run(ArweaveChainProvider(keypair_path="data/titan_identity_keypair.json", network="mainnet").put(FORMS[form](bytes(Keypair()))))


def test_the_part_for_the_maker_is_refused(his):
    _key, parts, _arrived = his
    with pytest.raises(KeyMaterialRefused):
        asyncio.run(ArweaveChainProvider(keypair_path="data/titan_identity_keypair.json", network="mainnet").put(
            shamir.create_maker_envelope(parts[0], "P").encode()))


def test_what_is_public_passes(his):
    key, parts, arrived = his
    kp = Keypair.from_bytes(key)
    sig = kp.sign_message(b"x")
    public = json.dumps({"titan_pubkey": str(kp.pubkey()), "pubkey_hex": key[32:].hex(), "tx": str(sig), "sig_hex": bytes(sig).hex(), "shard3_tx": str(sig),
                         "shard3_encrypted_hex": shamir.encrypt_shard3(parts[2], str(kp.pubkey())).hex(), "weights": list(range(64)), "sha512": "ab" * 64}).encode()
    door = ArweaveChainProvider(keypair_path="data/titan_identity_keypair.json", network="mainnet")
    assert asyncio.run(door.put(public)) == "tx" and asyncio.run(door.put(_packed(public))) == "tx"
    assert arrived[0] == public and len(arrived) == 2


def test_a_backup_is_searched_before_it_is_encrypted(his, tmp_path):
    from backup_locks import OpenAsBefore
    from titan_hcl.logic.backup_upload_pipeline import TierShipResult, upload_tier
    _key, parts, _arrived = his
    path = tmp_path / "event.tar.zst"
    path.write_bytes(_packed(parts[1]))
    sent = []

    async def uploader(path, tags):
        sent.append(path)
        return "tx"
    r = TierShipResult(tier="soul")
    r.tarball_path = str(path)
    r = asyncio.run(upload_tier(r, arweave_uploader=uploader, titan_id="luna", event_id="e", event_type="baseline", lock=OpenAsBefore()))
    assert sent == [] and not r.tx_id and "a key is in it" in r.error


def test_there_is_one_door():
    """Whoever wants to upload goes through `ArweaveChainProvider.put`: nobody else speaks to the upload daemon, and
    the helper script cannot upload.
    """
    others = []
    for folder in ("titan_hcl", "scripts", "titan_console"):
        for p in (ROOT / folder).rglob("*.py"):
            text = p.read_text(encoding="utf-8", errors="replace")
            if re.search(r"daemon\.upload_|irys_upload\.js\"?,\s*\"upload|node2\.irys\.xyz/(tx|upload)|[\"']upload_(file|data)[\"']", text):
                others.append(str(p.relative_to(ROOT)))
    assert sorted(others) == ["titan_hcl/chain/provider.py", "titan_hcl/utils/irys_persistent_client.py"]
    assert "uploadFile" not in (ROOT / "scripts/irys_upload.js").read_text() and "irys.upload(" not in (ROOT / "scripts/irys_upload.js").read_text()
    assert provider_mod.refuse_key_material
