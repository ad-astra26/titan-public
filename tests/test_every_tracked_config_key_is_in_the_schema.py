"""Every configuration key a TRACKED file ships is declared in the canonical schema."""
from __future__ import annotations

import pytest

from scripts.check_settings_schema import SCHEMA, SHIPPED, names, read


@pytest.mark.parametrize("space", sorted(SHIPPED))
def test_every_key_the_tracked_file_ships_has_a_schema_entry(space):
    shipped = names(read(SHIPPED[space]))
    assert len(shipped) > 100, f"{SHIPPED[space]} looks empty ({len(shipped)} keys) — the check would prove nothing"
    unknown = sorted(shipped - set(read(SCHEMA)[space]))
    assert not unknown, f"{SHIPPED[space]} ships {len(unknown)} key(s) the schema does not declare — the kernel would not start: {unknown}"
