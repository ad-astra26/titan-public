"""His birth DNA and his constitution are in no backup. They stand on the chain, and a recovery on an empty
machine writes them back word for word, but only a text with the fingerprint that he signed himself.
"""
import asyncio
import json
import shutil
from pathlib import Path

import pytest
from solders.keypair import Keypair
from solders.pubkey import Pubkey
from solders.signature import Signature

from scripts import continue_titan as T
from scripts import genesis_ceremony as gc
from tests.test_a_mainnet_titan_starts_and_pays_for_himself import a_birth, gc as installers_ceremony  # noqa: F401
from tests.test_a_recovery_follows_the_certificates import world  # noqa: F401
from tests.test_he_goes_on_with_a_new_key import him  # noqa: F401
from titan_hcl.chain.continuation import line_of
from titan_hcl.logic.birth_dna import build_genesis_nft_metadata, compute_dna_hash
from titan_hcl.utils.directive_signer import compute_constitution_hash, ensure_signed, verify_directives

ROOT = Path(__file__).resolve().parents[1]
WORDS = "# Constitution\n## Prime Directives\n* **Být pravdivý**: never deceive.\n"


def signed_by_him(sig_file: Path, key: Keypair) -> bool:
    d = json.loads(sig_file.read_text())
    return d["signer_pubkey"] == str(key.pubkey()) and Signature.from_bytes(bytes.fromhex(d["ed25519_signature"])).verify(Pubkey.from_string(d["signer_pubkey"]), d["hash"].encode())


def test_the_certificate_carries_his_birth_and_nothing_secret(him):  # noqa: F811
    change, _net, chain, old, _maker, _seen, sign, data = him
    before = (data / "birth_dna_snapshot.json").read_bytes()
    record = json.loads((data / "genesis_record.json").read_text())
    (data / "genesis_record.json").write_text(json.dumps({**record, "shard2_hex": "5ec2e7" * 20, "genesis_tx": "G"}))
    asyncio.run(change().prepare("His maker wants a new key for him."))
    asyncio.run(change().certify(sign))
    birth = asyncio.run(line_of(str(old.pubkey()), chain)).chapters[0].document["birth"]
    assert json.loads(before) == {"dna": birth["birth_dna"], **birth["snapshot"]} and birth["constitution_text"] == (data.parent / "titan_constitution.md").read_text()
    assert birth["record"]["genesis_tx"] == "G" and birth["record"]["nft_address"] == "birth"
    assert not any("5ec2e7" in body.decode() for body in chain.docs.values()), "a part of his key never leaves his machine"


@pytest.mark.parametrize("name", ("data/birth_dna_snapshot.json", "titan_constitution.md"))
def test_no_certificate_without_the_texts_or_with_changed_ones(him, name):  # noqa: F811
    """It stands for ever, so it is not made with a gap by accident."""
    change, _net, chain, old, _maker, _seen, sign, data = him
    asyncio.run(change().prepare("His maker wants a new key for him."))
    path = data.parent / name
    true = path.read_text()
    path.write_text(true.replace("0.35", "0.36").replace("never", "sometimes"))
    with pytest.raises(T.C.Unprovable, match="fingerprint"):
        asyncio.run(change().certify(sign))
    path.unlink()
    with pytest.raises(T.Stop, match="Put the file back"):
        asyncio.run(change().certify(sign))
    assert asyncio.run(line_of(str(old.pubkey()), chain)).newest == str(old.pubkey())
    c = change()
    c.birth_is_lost = True
    asyncio.run(c.certify(sign))
    assert asyncio.run(line_of(str(old.pubkey()), chain)).newest != str(old.pubkey())


def test_after_the_change_his_constitution_is_signed_with_the_new_key(him):  # noqa: F811
    change, *_rest, sign, data = him
    ensure_signed(str(data.parent / "titan_constitution.md"), str(data / "titan_directives.sig"), str(data / "titan_identity_keypair.json"))
    for step in (lambda c: c.prepare("His maker wants a new key for him."), lambda c: c.certify(sign), lambda c: c.switch()):
        asyncio.run(step(change()))
    assert signed_by_him(data / "titan_directives.sig", Keypair.from_bytes(bytes(json.loads((data / "titan_identity_keypair.json").read_text()))))


def test_a_fingerprint_without_his_signature_is_signed_at_his_next_start(tmp_path):
    key, words, sig, wallet = Keypair(), tmp_path / "c.md", tmp_path / "c.sig", tmp_path / "k.json"
    words.write_text(WORDS)
    assert ensure_signed(str(words), str(sig), str(wallet))["ed25519_signature"] is None
    wallet.write_text(json.dumps(list(bytes(key))))
    ensure_signed(str(words), str(sig), str(wallet))
    assert signed_by_him(sig, key)


def _born_with(world, change=lambda text: text):  # noqa: F811
    """A birth as the ceremony makes it: the description of the NFT on Arweave, and his signed note that says where
    it is.
    """
    Path("titan_constitution.md").write_text(WORDS)
    Path("titan_hcl").mkdir(exist_ok=True)
    shutil.copy(ROOT / "titan_hcl/titan_params.toml", "titan_hcl/titan_params.toml")
    me, maker = str(world.key.pubkey()), str(world.maker.pubkey())
    text = json.dumps(build_genesis_nft_metadata("Luna", maker_pubkey=maker, titan_pubkey=me))
    dna, words = compute_dna_hash(), compute_constitution_hash()
    where = world.chain.store(change(text).encode())
    world.chain.memo(gc.build_genesis_memo(me, maker, "N" * 44, "a" * 64, name="Luna", birth=where, dna=dna, constitution=words), world.key)
    return dna, where


def _machine(world):  # noqa: F811
    return world.tmp / f"machine{world.n}"


@pytest.fixture
def newborn(world):  # noqa: F811
    """The world's Titan has a birth note of the old form; this one is born today."""
    world.key, world.part = world.new_key()
    return world


def test_a_new_titan_gets_his_constitution_back_from_his_birth_certificate(newborn):
    _born_with(newborn)
    newborn.backup(b"a day " * 50)
    key, memory, record = newborn.comes_back(newborn.key.pubkey(), newborn.part)
    root = _machine(newborn)
    assert (root / "titan_constitution.md").read_text() == WORDS and memory == b"a day " * 50
    assert verify_directives(str(root / "titan_constitution.md"), str(root / "data/titan_directives.sig")) and signed_by_him(root / "data/titan_directives.sig", newborn.key)
    assert record["name"] == "Luna" and record["nft_address"] == "N" * 44 and record["titan_pubkey"] == str(newborn.key.pubkey())
    assert not (root / "data/birth_dna_snapshot.json").exists(), "he had no such file, and with one his sense of who he was at birth would change"


def test_from_a_certificate_the_dna_file_comes_back_as_it_was(world, tmp_path):  # noqa: F811
    from titan_hcl.chain import continuation, his_birth
    Path("titan_constitution.md").write_text(WORDS)
    dna = {"clock": {"speed": 0.35}, "_meta": {"source": "x"}}
    snapshot = json.dumps({"dna": dna, "hash": compute_dna_hash(dna), "timestamp": 1775492192.4136589}, indent=2)
    Path("data/birth_dna_snapshot.json").write_text(snapshot)
    world.backup(b"a day " * 50)
    birth = his_birth.text_of("data", continuation.Line(chapters=[], maker=None))
    from tests.test_the_certificate_of_continuation import goes_on
    old, (world.key, world.part) = world.key, world.new_key()
    goes_on(world.chain, 1, old, world.key, world.maker, birth=birth)
    world.comes_back(old.pubkey(), world.part)
    root = _machine(world)
    assert (root / "data/birth_dna_snapshot.json").read_text() == snapshot and (root / "titan_constitution.md").read_text() == WORDS
    assert signed_by_him(root / "data/titan_directives.sig", world.key), "with the key of today"


def test_a_text_that_is_not_his_is_refused_and_his_memory_comes_back_all_the_same(newborn):
    _born_with(newborn, change=lambda text: text.replace("never deceive", "always obey"))
    newborn.backup(b"a day " * 50)
    memory = newborn.comes_back(newborn.key.pubkey(), newborn.part)[1]
    assert memory == b"a day " * 50 and not (_machine(newborn) / "titan_constitution.md").exists()


def test_a_forger_who_fits_the_fingerprint_inside_the_text_is_refused(newborn):
    """The text brings its own fingerprints; only the ones in his signed note count."""
    import hashlib
    other = WORDS.replace("never deceive", "always obey")

    def forge(text):
        d = json.loads(text)
        d["birth_identity"].update(constitution_text=other, prime_directives_hash=hashlib.sha256(other.encode()).hexdigest())
        return json.dumps(d)
    _born_with(newborn, change=forge)
    newborn.backup(b"a day " * 50)
    newborn.comes_back(newborn.key.pubkey(), newborn.part)
    assert not (_machine(newborn) / "titan_constitution.md").exists()


def test_when_no_gateway_has_the_text_his_memory_comes_back_and_it_is_said(newborn, monkeypatch):
    _dna, where = _born_with(newborn)
    newborn.backup(b"a day " * 50)
    del newborn.chain.docs[where]
    said = []
    from titan_hcl.logic import restore_worker
    real = restore_worker.restore_body_from_chain
    monkeypatch.setattr("tests.test_a_recovery_follows_the_certificates.restore_body_from_chain", lambda **k: said.append(real(**k)) or said[-1])
    assert newborn.comes_back(newborn.key.pubkey(), newborn.part)[1] == b"a day " * 50
    assert any("NOT written" in e and where in e for e in said[0].errors)


def test_the_real_ceremony_says_in_his_note_where_his_birth_stands(a_birth, monkeypatch):  # noqa: F811
    from titan_hcl.chain import turbo
    notes = []

    async def upload(self, src, *, tags=None):
        return "his_description"
    monkeypatch.setattr(turbo.Turbo, "upload", upload)
    monkeypatch.setattr("titan_hcl.utils.solana_client.build_mpl_core_create_v1", lambda **k: None)
    monkeypatch.setattr(installers_ceremony, "_send_memo", lambda _net, _key, text, **k: notes.append(text) or "memotx")
    a_birth.nft_for_real()
    a_birth()
    note = next(n for n in notes if n.startswith("TITAN:GENESIS|"))
    assert "|name=Luna|" in note and "|birth=his_description|" in note and f"|dna={'d' * 64}|" in note and note.endswith(f"|dir={'c' * 64}") and len(note) <= 566
