"""Who asks Titan for his address gets the one of the key he signs with today, from the one place that knows it:
after a change of key nobody has to correct a copy.
"""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from solders.keypair import Keypair

from titan_hcl.api import dashboard

ROOT = Path(__file__).resolve().parents[1]


class Quiet:
    """A part of him that has nothing to say."""
    def __getattr__(self, _name):
        return None

    def __call__(self, *_a, **_k):
        return None


@pytest.fixture
def ask(monkeypatch):
    his = str(Keypair().pubkey())
    state = SimpleNamespace(network=SimpleNamespace(pubkey=his, balance=0.5, is_available=True, rpc_urls=[]), mood_engine=None, memory=None, soul=None,
                            spirit=SimpleNamespace(_shm=SimpleNamespace(read_metabolism_state=dict, read_consciousness_age=dict), get_coordinator=dict),
                            epoch=SimpleNamespace(current=lambda: 7), commands=Quiet(), cache=Quiet(), guardian=Quiet(), config={})
    app = FastAPI()
    app.state.titan_state = state
    app.include_router(dashboard.router)
    with TestClient(app) as web:
        def get(path):
            said = web.get(path).json()
            assert said["status"] == "ok", said
            return said["data"]
        yield his, get


def test_his_status_says_his_address(ask):
    his, get = ask
    assert get("/status")["address"] == his


def test_another_titan_who_asks_hears_his_address_and_not_that_of_another_wallet_on_the_machine(ask):
    his, get = ask
    assert get("/v1/kin/identity")["solana_pubkey"] == his


@pytest.mark.skipif(not (ROOT / "titan-observatory").exists(), reason="the website is not part of this copy")
def test_no_page_of_the_website_holds_a_copy_of_it():
    known = ("J1cdk4f1", "BGQ53rqz")
    pages = [p for d in ("app", "components", "lib") for p in (ROOT / "titan-observatory" / d).rglob("*.ts*")]
    assert len(pages) > 100
    assert [str(p.relative_to(ROOT)) for p in pages if re.search("|".join(known), p.read_text())] == []
