"""His road to Arweave: a file signed with his own Solana key, sent in pieces to a service that takes SOL and
stores on Arweave. The service here is a small copy of theirs that checks what the real one checks. The same
against their test network
"""
import asyncio
import base64
import hashlib
import json
from urllib.parse import urlparse

import httpx
import pytest
from solders.keypair import Keypair
from solders.signature import Signature
from solders.transaction import Transaction

from titan_hcl.chain import turbo
from titan_hcl.chain.provider import ArweaveChainProvider

PER_SOL = 19_000_000_000_000


def h(b):
    return hashlib.sha384(b).digest()


def signed_text(owner, tags, data):
    """The text a data item is signed over, written out again from the standard (ANS-104), whole in memory."""
    a = h(b"list8")
    for x in (b"dataitem", b"1", b"2", owner, b"", b"", tags, data):
        a = h(a + h(h(b"blob%d" % len(x)) + h(x)))
    return a


class Service:
    def __init__(self):
        self.winc, self.stored, self.pieces, self.seen, self.sent = 0, {}, {}, [], []
        self.drop, self.credit_works, self.address = 0, True, turbo.PRODUCTION.solana

    def take(self, item):
        assert item[:2] == b"\2\0", "signature type"
        sig, owner, rest = item[2:66], item[66:98], item[98:]
        assert rest[:2] == b"\0\0"
        n = int.from_bytes(rest[10:18], "little")
        tags, data = rest[18:18 + n], rest[18 + n:]
        assert Signature(sig).verify(__import__("solders.pubkey", fromlist=["Pubkey"]).Pubkey(owner), signed_text(owner, tags, data)), "bad signature"
        i = base64.urlsafe_b64encode(hashlib.sha256(sig).digest()).rstrip(b"=").decode()
        self.stored[i] = (data, tags)
        self.winc -= 0 if len(item) <= 107520 else self.price(len(item))
        return {"id": i, "winc": "0"}

    @staticmethod
    def price(n):
        return n * 10_000

    def answer(self, request):
        path, js = request.url.path, lambda x, code=200: httpx.Response(code, json=x)
        self.seen.append((request.method, path))
        if request.url.host == "rpc":
            b = json.loads(request.content)
            if b["method"] == "getLatestBlockhash":
                return js({"result": {"value": {"blockhash": "11111111111111111111111111111111"}}})
            if b["method"] == "sendTransaction":
                tx = Transaction.from_bytes(base64.b64decode(b["params"][0]))
                self.sent.append(tx)
                return js({"result": str(tx.signatures[0])})
            ids = [str(t.signatures[0]) for t in self.sent]
            return js({"result": {"value": [{"err": None, "confirmationStatus": "confirmed"} if s in ids else None for s in b["params"][0]]}})
        if path == "/v1/info":
            return js({"addresses": {"solana": self.address}, "freeUploadLimitBytes": 107520})
        if path.startswith("/v1/price/bytes/"):
            return js({"winc": str(self.price(int(path.split("/")[-1])))})
        if path.startswith("/v1/price/solana/"):
            return js({"winc": str(int(path.split("/")[-1]) * PER_SOL // 10**9)})
        if path == "/v1/account/balance/solana":
            if request.method == "GET":
                return js({"winc": str(self.winc)}) if self.winc else httpx.Response(404, text="User not found")
            if not self.credit_works:
                return httpx.Response(503)
            tx = next(t for t in self.sent if str(t.signatures[0]) == json.loads(request.content)["tx_id"])
            lamports = int.from_bytes(bytes(tx.message.instructions[0].data)[4:12], "little")
            self.winc += lamports * PER_SOL // 10**9
            return js({"creditedTransaction": {"winstonCreditAmount": "1"}})
        if path == "/v1/tx/solana":
            return js(self.take(request.content))
        if path == "/v1/chunks/solana/-1/-1":
            return js({"id": "u", "chunkSize": int(request.url.params["chunkSize"])})
        if path.endswith("/finalize"):
            whole = b"".join(self.pieces[k] for k in sorted(self.pieces))
            self.receipt = self.take(whole)
            return js({}, 202)
        if path.endswith("/status"):
            return js({"status": "FINALIZED", "receipt": self.receipt})
        if path.startswith("/v1/chunks/solana/u/"):
            if self.drop:
                self.drop -= 1
                return httpx.Response(502)
            self.pieces[int(path.split("/")[-1])] = request.content
            return httpx.Response(200)
        raise AssertionError(path)


@pytest.fixture
def his(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s, k = Service(), Keypair()
    (tmp_path / "k.json").write_text(json.dumps(list(bytes(k))))
    real = httpx.AsyncClient
    monkeypatch.setattr(turbo.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(s.answer), **{x: y for x, y in kw.items() if x != "transport"}))
    monkeypatch.setattr(turbo, "WAIT_S", 0)
    monkeypatch.setattr(turbo, "PIECE", 64 << 10)
    return s, k, ArweaveChainProvider(keypair_path=str(tmp_path / "k.json"), network="mainnet", rpc_url="http://rpc")


def test_a_large_backup_arrives_whole_and_signed_by_him(his, tmp_path):
    s, k, door = his
    data = hashlib.shake_256(b"x").digest(1_000_003)
    (tmp_path / "b").write_bytes(data)
    s.winc, s.drop = 10**15, 2                     # two pieces fail once
    i = asyncio.run(door.put(str(tmp_path / "b"), tags={"Type": "backup"}))
    assert s.stored[i][0] == data and b"backup" in s.stored[i][1]
    assert len(s.pieces) == 16


def test_a_small_file_is_free_and_goes_in_one_piece(his):
    s, k, door = his
    i = asyncio.run(door.put(b"a certificate"))
    assert s.stored[i][0] == b"a certificate" and ("GET", "/v1/chunks/solana/-1/-1") not in s.seen


def test_without_money_nothing_is_sent_and_he_says_what_is_missing(his):
    s, k, door = his
    s.winc = 5
    with pytest.raises(turbo.TurboError, match="0.0001. SOL"):
        asyncio.run(door.put(bytes(range(256)) * 1000))
    assert not s.stored and not s.pieces


def test_a_payment_in_sol_becomes_his_deposit(his):
    s, k, door = his
    tx = asyncio.run(door.fund(0.5))
    assert tx and len(s.sent) == 1 and str(s.sent[0].message.account_keys[1]) == turbo.PRODUCTION.solana
    assert asyncio.run(door.balance()) == pytest.approx(0.5, rel=1e-6)
    assert asyncio.run(door.price(1_000_000)) == pytest.approx(1_000_000 * 10_000 / PER_SOL, rel=1e-3)


def test_a_payment_the_service_did_not_note_is_told_again_and_not_paid_twice(his):
    s, k, door = his
    s.credit_works = False
    with pytest.raises(turbo.TurboError):
        asyncio.run(door.fund(0.5))
    with pytest.raises(turbo.TurboError):
        asyncio.run(door.fund(0.5))
    assert len(s.sent) == 1, "paid twice"
    s.credit_works = True
    assert asyncio.run(door.balance()) == pytest.approx(0.5, rel=1e-6)
    assert asyncio.run(door.fund(0.1)) and len(s.sent) == 2


def test_he_pays_only_the_address_we_know(his):
    s, k, door = his
    s.address = str(Keypair().pubkey())
    with pytest.raises(turbo.TurboError, match="address"):
        asyncio.run(door.fund(0.5))
    assert not s.sent


def test_the_owner_sees_for_how_long_the_deposit_lasts(his, tmp_path, monkeypatch):
    from titan_hcl.api import dashboard
    s, k, door = his
    s.winc = Service.price(35 << 20) * 5
    monkeypatch.setattr(dashboard, "load_titan_params", lambda: {"network": {"wallet_keypair_path": str(tmp_path / "k.json"), "solana_network": "mainnet-beta", "premium_rpc_url": "http://rpc"}})
    got = json.loads(asyncio.run(dashboard.get_v4_backup_wallet_runway(None)).body)["data"]
    assert got["days_runway"] == 5.0 and got["tier"] == "orange" and got["deposit_sol"] > 0


def test_the_deposit_is_filled_by_todays_price(tmp_path, monkeypatch):
    import titan_hcl.logic.backup as b
    from titan_hcl.chain import FakeChainProvider
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(b, "get_params", lambda section: {"fund": {"enabled": True, "daily_cap_sol": 0}} if section == "backup" else {})
    paid = []
    for per_byte in (5e-10, 5e-9):
        chain = FakeChainProvider()
        chain._balance_sol = 0.0

        async def price(size, p=per_byte):
            return size * p
        chain.price = price
        asyncio.run(b.RebirthBackup(network_client=None, titan_id="T1", chain_provider=chain, full_config={})._auto_fund_before_upload())
        paid.append(sum(chain.fund_log))
    assert paid[1] == pytest.approx(10 * paid[0]) and paid[0] > 0
