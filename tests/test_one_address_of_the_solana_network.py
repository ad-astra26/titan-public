"""Which server of the Solana network he talks to is chosen in one place, and no setting of a new Titan is an
invented value.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN, TEST = "https://api.mainnet-beta.solana.com", "https://api.devnet.solana.com"


@pytest.mark.parametrize("net, address", [
    ({"premium_rpc_url": "https://mine", "public_rpc_urls": ["https://all"]}, "https://mine"),
    ({"premium_rpc_url": "", "public_rpc_urls": ["https://all"]}, "https://all"),
    ({"premium_rpc_url": "", "public_rpc_urls": [], "solana_network": "devnet"}, TEST),
    ({"solana_network": "mainnet-beta"}, MAIN), ({}, MAIN), (None, MAIN),
])
def test_his_makers_address_first_then_the_public_one(net, address):
    from titan_hcl.chain.rpc import solana_address
    assert solana_address(net) == address


def test_nobody_chooses_for_himself():
    reads = re.compile(r"""\.get\(\s*["']premium_rpc_url["']""")
    found = [str(f.relative_to(ROOT)) for f in (ROOT / "titan_hcl").rglob("*.py") if reads.search(f.read_text())]
    assert sorted(found) == ["titan_hcl/chain/rpc.py", "titan_hcl/core/network.py"], "network.py tries both lists itself, address by address"


def test_those_who_ask_get_it(setting, monkeypatch, tmp_path):
    import titan_hcl.logic.agency.helpers.memo_inscribe as memo
    import titan_hcl.utils.arweave_store as store
    setting("network", premium_rpc_url="", public_rpc_urls=["https://all"])
    assert store.ArweaveStore.__new__(store.ArweaveStore)._get_rpc_url() == "https://all"
    assert memo.MemoInscribeHelper()._rpc_url == "https://all"


def test_no_setting_of_a_new_titan_is_an_invented_value():
    text = (ROOT / "titan_hcl" / "config.toml.example").read_text()
    assert not re.findall(r'^\s*[\w.]+\s*=\s*".*YOUR_.*$', text, re.M)
    tomllib.loads(text)
