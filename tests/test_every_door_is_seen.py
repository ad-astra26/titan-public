"""Whoever asks which addresses his API has gets all of them, in the old and in the new way FastAPI keeps them."""
from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from titan_hcl.api import create_app
from titan_hcl.api.doors import every_door


def _app(tmp):
    him = SimpleNamespace(_full_config={"api": {"internal_key": "k"}}, bus=None, guardian=None, soul=None, params={"api": {"internal_key": "k"}})
    app = create_app(him, None, {"data_dir": str(tmp)})
    app.state.titan_hcl = him
    return app


def test_the_addresses_of_all_his_routers_are_there(titan_data_dir):
    doors = {r.path for r in every_door(_app(titan_data_dir))}
    assert len(doors) > 200 and {"/chat", "/health", "/v6/dreaming"} <= doors


def test_his_own_list_of_addresses_finds_them_open(titan_data_dir):
    """`/v6/manifest` compares what is written down with what is open. Not one row without its door, or it has looked
    at nothing.
    """
    drift = TestClient(_app(titan_data_dir), client=("127.0.0.1", 40000)).get("/v6/manifest", headers={"X-Titan-Internal-Key": "k"}).json()["drift"]
    assert drift["manifest_rows_without_live_route"] == []
