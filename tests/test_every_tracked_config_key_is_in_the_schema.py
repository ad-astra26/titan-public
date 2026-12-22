"""Every configuration key a TRACKED file ships is declared in the canonical schema."""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "titan_hcl"
SHIPPED = {"params": ROOT / "titan_params.toml", "config": ROOT / "config.toml.example"}


def _flatten(d: dict, prefix: str = "") -> set[str]:
    out: set[str] = set()
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out |= _flatten(v, key)
        elif isinstance(v, list) and v and all(isinstance(e, dict) for e in v):
            for e in v:
                out |= _flatten(e, f"{key}[]")
        else:
            out.add(key)
    return out


def _load(p: Path) -> dict:
    return tomllib.loads(p.read_text(encoding="utf-8"))


@pytest.mark.parametrize("space", sorted(SHIPPED))
def test_every_key_the_tracked_file_ships_has_a_schema_entry(space):
    declared = set(_load(ROOT / "config_schema.toml")[space])
    shipped = _flatten(_load(SHIPPED[space]))
    assert len(shipped) > 100, f"{SHIPPED[space].name} looks empty ({len(shipped)} keys) — the check would prove nothing"
    unknown = sorted(shipped - declared)
    assert not unknown, (f"{SHIPPED[space].name} ships {len(unknown)} key(s) the schema does not declare — the config "
                         f"service would refuse every change on a Titan that holds them: {unknown}")
