"""The server he asks about Solana is changed while he runs: his next question goes to the new one. Which network
he lives on, his wallet and his maker are not changed that way: they belong to his birth.
"""
import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import msgpack
import pytest
from solders.keypair import Keypair

from tests.test_config_phaseb_get_params import _write_slot, shm  # noqa: F401

HERE = Path(__file__).resolve().parents[1] / "titan_hcl"


class _Server:
    def __init__(self, lamports):
        self.asked = []
        me = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                me.asked.append(asked["method"])
                says = {"getSignaturesForAddress": [], "getHealth": "ok"}.get(asked["method"], {"context": {"slot": 1}, "value": lamports})
                body = json.dumps({"jsonrpc": "2.0", "id": asked["id"], "result": says}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture
def he(shm, tmp_path):  # noqa: F811
    first, second = _Server(1_000_000_000), _Server(2_000_000_000)
    wallet = tmp_path / "wallet.json"
    wallet.write_text(json.dumps(list(bytes(Keypair()))))
    now = {"solana_network": "devnet", "premium_rpc_url": first.url, "public_rpc_urls": [first.url], "wallet_keypair_path": str(wallet), "maker_pubkey": "m"}
    slot = _write_slot(shm, "network", now)

    def change(**what):
        now.update(what)
        slot.write_variable(msgpack.packb(now, use_bin_type=True))
        first.asked.clear(), second.asked.clear()
    yield SimpleNamespace(first=first, second=second, change=change, now=now)
    for s in (first, second):
        s.server.shutdown()
        s.server.server_close()


def _purse():
    from titan_hcl.core.network import HybridNetworkClient
    client = HybridNetworkClient()

    async def ask():
        kept = await client._get_rpc_client()                   # the one it keeps for sending
        await kept.get_balance(client.pubkey)
    return ask


def _letterbox():
    from titan_hcl.logic.wallet_observer import WalletObserver
    from titan_hcl.chain.rpc import HisServers
    him, maker = str(Keypair().pubkey()), str(Keypair().pubkey())
    return WalletObserver(titan_pubkey=him, maker_pubkey=maker, rpc_url=HisServers().address).poll


def _truth():
    from titan_hcl.chain.rpc import HisServers
    from titan_hcl.synthesis.oracles.solana_rpc_oracle import SolanaRpcOracle
    oracle = SolanaRpcOracle(servers=HisServers().all)

    async def ask():
        await asyncio.to_thread(oracle.latest_funding_feepayer, str(Keypair().pubkey()))
    return ask


def _archive():
    from titan_hcl.chain import ArweaveChainProvider
    from titan_hcl.chain.rpc import HisServers
    door = ArweaveChainProvider(keypair_path="", network="devnet", rpc_url=HisServers().address)

    async def ask():
        await door.list_memos(str(Keypair().pubkey()), limit=1)
    return ask


def _memo():
    from titan_hcl.logic.agency.helpers.memo_inscribe import MemoInscribeHelper
    helper = MemoInscribeHelper()

    async def ask():
        import httpx
        async with httpx.AsyncClient() as client:
            await client.post(helper._rpc_url, json={"id": 1, "method": "getBalance"})
    return ask


@pytest.mark.parametrize("who", [_purse, _letterbox, _truth, _archive, _memo],
                         ids=["his_purse", "his_letterbox", "his_truth", "his_archive", "his_memo"])
def test_the_next_question_goes_to_the_new_server(he, who):
    async def day():
        ask = who()
        await ask()
        assert he.first.asked and not he.second.asked
        he.change(premium_rpc_url=he.second.url)                # the one that answered him until now still stands behind it
        await ask()
        assert he.second.asked and not he.first.asked
        # a server named without one of his maker's own
        he.change(premium_rpc_url="", public_rpc_urls=[he.first.url])
        await ask()
        assert he.first.asked and not he.second.asked
    asyncio.run(day())


def test_he_does_not_move_to_another_network_while_he_runs(he):
    from titan_hcl.chain.rpc import HisServers
    his = HisServers()
    he.change(solana_network="mainnet-beta", premium_rpc_url=he.second.url)
    assert his.address() == he.first.url, "one part of him would send on the main network what another part means for the test network"
    he.change(solana_network="devnet")
    assert his.address() == he.second.url


def test_nobody_in_him_keeps_an_address():
    kept = [f"{p.relative_to(HERE)}:{i}" for p in HERE.rglob("*.py") for i, line in enumerate(p.read_text().splitlines(), 1)
            if "HybridNetworkClient(config=" in line or "Network(config=" in line]
    assert kept == []


def test_the_list_of_settings_says_so():
    import tomllib
    said = {k.split(".")[1]: v["reload"] for k, v in tomllib.loads((HERE / "config_schema.toml").read_text())["config"].items() if k.startswith("network.")}
    now = {k for k, v in said.items() if v == "hot"}
    assert now == {"premium_rpc_url", "public_rpc_urls"}, said
