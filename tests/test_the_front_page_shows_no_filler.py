"""What the front page of the website says about him is his, or it is not said: no zero and no 0.5 that somebody
once wrote in for a value nobody delivered.
"""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from titan_hcl.api import dashboard
from tests.test_he_tells_his_own_address import Quiet


@pytest.fixture
def ask():
    parts = {"dreaming": {"cycle_count": 5529}, "meta_reasoning": {"current_emotion": "wonder", "emotion_confidence": 0.96}}
    state = SimpleNamespace(network=None, mood_engine=SimpleNamespace(get_mood_label=lambda: None, get_mood_valence=lambda: None), memory=None, soul=None, config={}, epoch=SimpleNamespace(current=lambda: 7), commands=Quiet(), cache=Quiet(),
                            guardian=Quiet(), spirit=SimpleNamespace(_shm=SimpleNamespace(read_metabolism_state=dict, read_consciousness_age=dict), get_coordinator=lambda: parts))
    app = FastAPI()
    app.state.titan_state = state
    app.include_router(dashboard.router)

    def get(path):
        said = web.get(path).json()
        assert said["status"] == "ok", said
        return said["data"]
    with TestClient(app) as web:
        yield get


def test_it_says_how_often_he_dreamt(ask):
    assert ask("/status")["lifetime"]["dream_cycles"] == 5529


def test_his_mood_is_the_word_he_feels_and_a_number_nobody_measured_is_missing(ask):
    mood = ask("/status/mood")
    assert (mood["mood_label"], mood["neuromod_confidence"]) == ("Wonder", 0.96)
    assert mood["current_score"] is None and mood["mood_delta"] is None


def test_the_mood_command_says_the_same(monkeypatch):
    import asyncio

    from titan_hcl.channels import commands

    class Web:
        def __init__(self, **_k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *_a): return None
        async def get(self, _url):
            return SimpleNamespace(status_code=200, json=lambda: {"data": {"mood_label": "Wonder", "neuromod_confidence": 0.96, "current_score": None, "mood_delta": None}})
    monkeypatch.setattr(commands.httpx, "AsyncClient", Web)
    assert asyncio.run(commands.CommandRegistry("http://him")._cmd_mood("", "u")) == "Current mood: Wonder (96% clear)"
