"""Five keys a live Titan's configuration holds must be declared in the config schema."""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

SCHEMA = Path(__file__).resolve().parents[1] / "titan_hcl" / "config_schema.toml"

LIVE_KEYS = {
    # key: (type, sensitive) — each is read by product code
    "inference.ollama_cloud_fast_models": ("list", False),     # titan_hcl/inference/ollama_cloud.py
    "inference.ollama_cloud_heavy_models": ("list", False),
    "inference.ollama_cloud_light_models": ("list", False),
    "social_x.x_premium_enabled": ("bool", False),             # titan_hcl/logic/social_x_gateway.py
    "console.telegram_bot_token": ("str", True),               # titan_hcl/utils/maker_telegram.py (secrets file)
}


@pytest.fixture(scope="module")
def declared() -> dict:
    return tomllib.loads(SCHEMA.read_text(encoding="utf-8"))["config"]


@pytest.mark.parametrize("key", sorted(LIVE_KEYS))
def test_the_key_is_declared_with_its_type(declared, key):
    assert key in declared, f"{key} is read by the product and unknown to the schema: the config service refuses every change"
    ty, sensitive = LIVE_KEYS[key]
    assert declared[key]["type"] == ty and declared[key]["sensitive"] is sensitive
    assert declared[key]["reload"] == ("restart_required" if key.startswith("inference.ollama") else "hot") and declared[key]["owner"]
