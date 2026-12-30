"""Now the command says which settings wait for a restart; those of his model no longer do
(`test_a_changed_model_works_at_once.py`).
"""
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from setup_titan import config  # noqa: E402

DECLARED = tomllib.loads((ROOT / "titan_hcl" / "config_schema.toml").read_text())


@pytest.fixture
def install(tmp_path):
    home = tmp_path / "titan_hcl"
    home.mkdir()
    for f in ("config.toml.example", "config_schema.toml", "titan_params.toml"):
        (home / f.replace(".example", "")).write_text((ROOT / "titan_hcl" / f).read_text())
    return tmp_path


@pytest.mark.parametrize("change, needs", [("inference.ollama_cloud_heavy_model=tiny", False), ("inference.inference_provider=openrouter", False), ("api.port=7800", True),
                                           ("agency.llm_budget_per_hour=10", False)])
def test_the_command_says_it(install, capsys, change, needs):
    assert config.cmd_set(install, change) == 0
    assert ("systemctl restart titan.service" in capsys.readouterr().out) is needs


def test_what_builds_his_model_is_declared_as_working_at_once():
    said = {k: v["reload"] for k, v in DECLARED["config"].items() if k.startswith("inference.") and k.count(".") == 1}
    assert said and set(said.values()) == {"hot"}, said
