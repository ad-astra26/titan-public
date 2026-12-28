"""Whoever comes back after years has his part and an address, and perhaps a server of Solana that forgets. A
recovery then finds the whole history elsewhere, or says that it did not; it never takes a short list for the
whole one.
"""
import asyncio
import base64

import pytest
from solders.keypair import Keypair

from tests.chain_in_memory import Chain
from tests.test_the_certificate_of_continuation import born, goes_on
from titan_hcl.chain import continuation as c
from titan_hcl.chain import rpc

HIS, PUBLIC, OTHER = "https://his.example/v2/SECRETKEY", "https://public.example", "https://other.example"
AGAIN = RuntimeError("RPC getSignaturesForAddress error: {'code': -32019, 'message': 'Failed to query long-term storage; please try again'}")


class Servers:
    """The same chain, as several servers show it."""

    def __init__(self, chain):
        self.chain, self.first, self.newest_only, self.hides, self.fails, self.slot, self.gives, self.needs = chain, {}, {}, {}, {}, {}, {}, {}

    async def answer(self, url, method, params, timeout=20):
        if timeout < self.needs.get(url, 0):
            raise TimeoutError
        if self.fails.get((url, method)):
            raise self.fails[url, method].pop()
        if method == "getFirstAvailableBlock":
            return {"result": self.first.get(url, 0)}
        if method == "getTransaction":
            sig = self.gives.get(url, params[0])
            return {"result": None if sig in self.hides.get(url, ()) else {"transaction": [base64.b64encode(self.chain.txs[sig]).decode(), "base64"]}}
        when = {sig: 420_000_000 + i for i, sig in enumerate(self.chain.txs)}
        rows = [{"signature": s, "memo": n, "err": None, "slot": self.slot.get((url, s), when[s])} for s, n in await self.chain.history(params[0]) if s not in self.hides.get(url, ())]
        return {"result": rows[:self.newest_only.get(url)]}


@pytest.fixture
def world(monkeypatch):
    chain, titan, maker, new = Chain(), Keypair(), Keypair(), Keypair()
    birth = born(chain, titan, maker)
    certificate = goes_on(chain, 1, titan, new, maker)
    for i in range(3):
        chain.memo(f"later {i}", titan)
    servers = Servers(chain)
    monkeypatch.setattr("titan_hcl.utils.solana_client._rpc_post", servers.answer)
    monkeypatch.setattr(rpc, "ARCHIVES", {"mainnet": (PUBLIC, OTHER)})
    monkeypatch.setattr(c.SolanaReader, "PAUSE", 0)
    reader = c.SolanaReader(HIS)
    reader.document = chain.document
    return servers, reader, titan, new, birth, certificate


def newest(reader, k):
    return asyncio.run(c.line_of(str(k.pubkey()), reader)).newest


def test_a_server_that_forgets_does_not_make_his_old_address_the_newest(world):
    servers, reader, titan, new, _birth, _certificate = world
    servers.first[HIS], servers.newest_only[HIS] = 486_696_214, 3
    servers.hides[HIS] = set(list(servers.chain.txs)[:-3])
    assert newest(reader, titan) == str(new.pubkey())
    alone = c.SolanaReader(HIS)
    for url in (PUBLIC, OTHER):
        servers.fails[url, "getSignaturesForAddress"] = [AGAIN] * 9
    with pytest.raises(c.Unprovable, match="only the newest notes"):
        newest(alone, titan)


def test_what_one_server_hides_another_one_shows(world):
    servers, reader, titan, new, _birth, certificate = world
    servers.hides[HIS] = {certificate}
    servers.hides[PUBLIC] = servers.hides[OTHER] = set(list(servers.chain.txs)[-2:])        # nobody has all of it
    assert newest(reader, titan) == str(new.pubkey())


def test_a_busy_server_is_asked_again(world):
    servers, reader, titan, new, _birth, _certificate = world
    for url in (HIS, OTHER):
        servers.first[url] = 486_696_214
    servers.fails[PUBLIC, "getSignaturesForAddress"] = [AGAIN, AGAIN]
    servers.needs[PUBLIC] = 25
    servers.fails[PUBLIC, "getFirstAvailableBlock"] = [TimeoutError()]
    assert newest(reader, titan) == str(new.pubkey())


def test_when_nobody_has_the_whole_history_it_stops_and_names_no_secret(world):
    servers, reader, titan, *_ = world
    for url in (HIS, PUBLIC, OTHER):
        servers.first[url] = 486_696_214
    with pytest.raises(c.Unprovable) as e:
        newest(reader, titan)
    assert "his.example" in str(e.value) and "public.example" in str(e.value) and "SECRETKEY" not in str(e.value) and "--rpc-url" in str(e.value)


def test_servers_that_contradict_each_other_stop_it(world):
    """The oldest birth note names his maker. A server that says a later one is older could make somebody else his
    maker.
    """
    servers, reader, titan, _new, birth, _certificate = world
    servers.slot[OTHER, birth] = 430_000_000
    with pytest.raises(c.Unprovable, match="contradict"):
        newest(reader, titan)


def test_another_transaction_than_the_one_asked_for_does_not_count(world):
    servers, reader, _titan, _new, birth, certificate = world
    servers.gives[HIS] = certificate
    servers.hides[PUBLIC] = {birth}
    assert asyncio.run(reader.transaction(birth)) == servers.chain.txs[birth]
    servers.hides[OTHER] = {birth}
    with pytest.raises(RuntimeError, match="another transaction"):
        asyncio.run(reader.transaction(birth))


def test_an_error_names_the_server_and_not_its_address(monkeypatch):
    """The address of a private server holds a credential; an error lands in logs and on screens."""
    import httpx
    from titan_hcl.utils import solana_client
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **k: real(transport=httpx.MockTransport(lambda _r: httpx.Response(403)), **k))
    with pytest.raises(RuntimeError) as e:
        asyncio.run(solana_client._rpc_post("https://node.example/v2/hidden-part", "getBalance", []))
    assert "node.example" in str(e.value) and "403" in str(e.value) and "hidden-part" not in f"{e.value!r}{e.value.__cause__}{e.value.__context__}"
