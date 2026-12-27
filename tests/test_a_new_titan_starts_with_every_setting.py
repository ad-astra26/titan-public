"""A new Titan is seeded from `config.toml.example`. What is missing there he does not have."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from tests.settings_not_in_the_example import NOBODY_READS_IT, NOT_IN_THE_EXAMPLE

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "titan_hcl" / "config.toml.example"


def _flatten(d: dict, prefix: str = "") -> dict:
    out: dict = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        elif isinstance(v, list) and v and all(isinstance(e, dict) for e in v):
            for e in v:
                out.update(_flatten(e, f"{key}[]"))
        else:
            out[key] = v
    return out


@pytest.fixture(scope="module")
def example() -> dict:
    return tomllib.loads(EXAMPLE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def declared() -> set:
    return set(tomllib.loads((ROOT / "titan_hcl" / "config_schema.toml").read_text(encoding="utf-8"))["config"])


def test_every_declared_setting_is_in_the_example_or_has_a_reason(example, declared):
    missing = sorted(declared - set(_flatten(example)) - set(NOT_IN_THE_EXAMPLE))
    assert not missing, f"a new Titan would start without {len(missing)} setting(s): {missing[:30]}"


def test_the_list_of_reasons_is_not_stale(example, declared):
    one_titans_own = {k for k in NOT_IN_THE_EXAMPLE if re.search(r"\.T\d\.", k)}          # declared only where that Titan lives
    gone = sorted(set(NOT_IN_THE_EXAMPLE) - declared - one_titans_own)
    there = sorted(set(NOT_IN_THE_EXAMPLE) & set(_flatten(example)))
    assert not gone and not there, f"no longer declared: {gone}; in the example after all: {there}"


def test_what_is_called_unread_is_unread():
    names = {k.rsplit(".", 1)[1] for k, why in NOT_IN_THE_EXAMPLE.items() if why == NOBODY_READS_IT}
    names -= {"ollama_model", "ollama_host"}          # other sections have a setting of that name
    asks = re.compile(r"""(?:get\(\s*|\[)["'](%s)["']""" % "|".join(sorted(names)))
    found = [f"{p.relative_to(ROOT)}: {m[1]}" for p in (ROOT / "titan_hcl").rglob("*.py")
             for m in asks.finditer(p.read_text(encoding="utf-8"))]
    assert not found, f"read after all — it belongs into the example: {found}"


@pytest.mark.parametrize("section", ["", "observatory", "social_graph", "events_teacher", "consciousness"])
def test_his_databases_have_their_single_writer(example, section):
    from titan_hcl.persistence.config import IMWConfig
    node = example["persistence"][section] if section else example["persistence"]
    cfg = IMWConfig.from_dict(node)
    assert cfg.enabled and cfg.mode == "canonical" and cfg.tables_canonical


@pytest.mark.parametrize("said, style", [
    ("hello", "greeting"), ("do you remember me", "personal"),
    ("can you explain how rain forms", "reasoning"), ("nice weather today", "casual")])
def test_his_answers_have_their_sizes(example, said, style):
    from titan_hcl.modules.chat_tier_config import ChatTierClassifier
    tier = ChatTierClassifier.from_config({"chat": example["chat"]}).classify(said).tier
    assert tier.name == style and tier.max_tokens


def test_he_is_not_told_that_he_is_one_of_ours(example):
    text = EXAMPLE.read_text(encoding="utf-8")
    ours = re.findall(r"\bT[123]\b|iamtitan|titanai\b|\bour fleet\b|D-SPEC-\d+|SPEC §|\b[rR]FP\b|RFP_\w+|\bINV-\w+|\bMaker 20\d\d"
                      r"|\b20\d\d-\d\d-\d\d\b|PLAN_\w+", text)
    assert not ours, f"the settings a stranger reads speak of our own Titans or papers: {sorted(set(ours))}"
    assert not example["social_x"]["engagement_partition_enabled"], "alone, he would leave two of three people to others"


def test_nothing_goes_out_to_x_before_someone_switches_it_on(example):
    assert example["social_x"]["enabled"] is False and example["social_x"]["auto_follow"]["enabled"] is False


def test_a_new_titan_is_reached_only_from_his_own_machine(example):
    """Reading his API is open to everybody who reaches the port (`api/outside_door.py`): on a rented server that was
    the whole internet.
    """
    import ipaddress
    assert ipaddress.ip_address(example["api"]["host"]).is_loopback


def test_nobody_outside_reaches_him_unless_the_settings_say_so():
    """The settings name the address; where one is missing, three places in Python and the kernel opened his door to
    everybody.
    """
    import re
    left = [str(f.relative_to(ROOT)) for f in (ROOT / "titan_hcl").rglob("*.py") if re.search(r"""\.get\(\s*["']host["'],\s*["']0\.0\.0\.0""", f.read_text())]
    assert not left
    kernel = (ROOT / "titan-rust/crates/titan-kernel-rs/src/kernel.rs").read_text()
    assert "IpAddr::from([0u8" not in kernel and 'unwrap_or_else(|| "0.0.0.0"' not in kernel, "its own test: api_listen_ip"
