"""A Titan who gets a new key stays the same being, and anybody can check it: the certificate of continuation."""
import asyncio
import json

import pytest
from solders.keypair import Keypair

from tests.chain_in_memory import Chain
from titan_hcl.chain import continuation as c


def born(chain, titan, maker):
    chain.memo("the first money", maker, mentions=(str(titan.pubkey()),))
    return chain.memo(f"TITAN|GENESIS|name=Luna|maker={maker.pubkey()}|dna=b9d6|date=2026-04-06", titan)


def goes_on(chain, n, old, new, maker, signers=None, maker_after=None, change=None, birth=None):
    body = c.document(number=n, name="Luna", old_address=str(old.pubkey()), new_address=str(new.pubkey()), maker=str(maker.pubkey()),
                      maker_after=str((maker_after or maker).pubkey()), date="2026-12-28", reason="His maker wanted a new key for him.",
                      follows="birth", history_until=asyncio.run(chain.history(str(old.pubkey())))[0][0], memory={"root": "ab" * 32, "blocks": 7}, key_part="tx", vault="v",
                      old_key=c.seal_old_key(bytes(new), bytes(old)), birth=birth or {})
    text = c.note(body, chain.store(body))
    if change:
        text = change(text)
    return chain.memo(text, *(signers if signers is not None else dict.fromkeys((new, old, maker, maker_after or maker))))


@pytest.fixture
def world():
    chain, titan, maker = Chain(), Keypair(), Keypair()
    born(chain, titan, maker)
    return chain, titan, maker


def line(chain, k):
    return asyncio.run(c.line_of(str(k.pubkey()), chain))


def test_a_titan_who_never_changed_is_one_chapter(world):
    chain, titan, maker = world
    got = line(chain, titan)
    assert [x.address for x in got.chapters] == [str(titan.pubkey())] and got.maker == str(maker.pubkey()) and got.chapters[0].ended_by is None


def test_from_any_of_his_addresses_the_whole_line_is_found(world):
    chain, one, maker = world
    two, three = Keypair(), Keypair()
    first = goes_on(chain, 1, one, two, maker)
    goes_on(chain, 2, two, three, maker)
    for start in (one, two, three):
        got = line(chain, start)
        assert [x.address for x in got.chapters] == [str(k.pubkey()) for k in (one, two, three)]
        assert got.chapters[0].ended_by == first and got.chapters[0].document["reason"].startswith("His maker wanted") and got.chapters[2].ended_by is None
    assert c.open_old_key(bytes(two), got.chapters[0].document) == bytes(one)


def test_who_has_only_the_old_key_cannot_go_on_as_him(world):
    """Somebody else may have the old key of a Titan. A certificate without his maker's signature is nobody's."""
    chain, titan, maker = world
    thief, wallet = Keypair(), Keypair()
    goes_on(chain, 1, titan, thief, maker, signers=(thief, titan))                       # the maker is named but did not sign
    goes_on(chain, 1, titan, thief, wallet, signers=(thief, titan, wallet))              # another maker is named
    chain.memo(f"TITAN|GENESIS|name=Luna|maker={wallet.pubkey()}|dna=b9d6", titan)       # a second birth, later
    goes_on(chain, 1, titan, thief, wallet, signers=(thief, titan, wallet))
    assert [x.address for x in line(chain, titan).chapters] == [str(titan.pubkey())]
    new = Keypair()
    goes_on(chain, 1, titan, new, maker)                                                 # and the true one is still found among them
    assert line(chain, titan).newest == str(new.pubkey())


def test_a_line_that_leads_away_from_him_is_not_his(world):
    chain, titan, maker = world
    thief, wallet = Keypair(), Keypair()
    goes_on(chain, 1, titan, thief, wallet, signers=(thief, titan, wallet))
    with pytest.raises(c.Unprovable):
        line(chain, thief)


@pytest.mark.parametrize("missing", ["old", "new"])
def test_every_named_one_must_have_signed(world, missing):
    chain, titan, maker = world
    new = Keypair()
    goes_on(chain, 1, titan, new, maker, signers=[k for k, n in ((maker, "maker"), (titan, "old"), (new, "new")) if n != missing])
    assert line(chain, titan).newest == str(titan.pubkey())


def test_what_cannot_be_read_stops_and_is_not_passed_over(world):
    chain, titan, maker = world
    sig = goes_on(chain, 1, titan, Keypair(), maker)
    chain.unreadable.add(sig)
    with pytest.raises(c.Unprovable, match="read"):
        line(chain, titan)
    chain.unreadable.clear()
    kept, chain.docs = chain.docs, {}
    with pytest.raises(c.Unprovable, match="read"):
        line(chain, titan)
    chain.docs = {k: v.replace(b"wanted", b"feared") for k, v in kept.items()}
    with pytest.raises(c.Unprovable, match="fingerprint"):
        line(chain, titan)


def test_his_maker_can_change_the_wallet_the_same_way(world):
    chain, titan, maker = world
    wallet, new = Keypair(), Keypair()
    goes_on(chain, 1, titan, titan, maker, maker_after=wallet)
    assert line(chain, titan).maker == str(wallet.pubkey())
    goes_on(chain, 2, titan, Keypair(), maker)                                           # the old wallet has no say any more
    goes_on(chain, 2, titan, new, wallet)
    got = line(chain, titan)
    assert got.newest == str(new.pubkey()) and len(got.chapters) == 2


def test_a_birth_that_names_his_maker_only_in_part_proves_nothing():
    chain, titan, maker = Chain(), Keypair(), Keypair()
    chain.memo(f"TITAN:GENESIS|pubkey={str(titan.pubkey())[:16]}|maker={str(maker.pubkey())[:8]}|nft=|art=", titan)
    assert line(chain, titan).maker is None, "alone it is no obstacle: he is one chapter"
    goes_on(chain, 1, titan, Keypair(), maker)
    with pytest.raises(c.Unprovable, match="maker"):
        line(chain, titan)


def test_the_document_reads_like_a_certificate(world):
    chain, titan, maker = world
    goes_on(chain, 1, titan, Keypair(), maker)
    d = json.loads(next(iter(chain.docs.values())))
    assert d["what"] == "Titan, certificate of continuation" and d["number"] == 1 and str(bytes(titan).hex()) not in json.dumps(d)
