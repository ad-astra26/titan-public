""""""
from __future__ import annotations

import pytest


@pytest.fixture
def base_archetype(tmp_path):
    from titan_hcl.logic.social_x_gateway import SocialXGateway
    from titan_hcl.logic.social_x.archetypes.base import ArchetypeBase
    from titan_hcl.logic.social_x.schema_migrations import apply_social_x_migrations

    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[social_x]\nenabled = true\nuser_name = "your_x_handle"\n'
        'self_handles = ["iamtitantech"]\n'
    )
    db = str(tmp_path / "x.db")
    gw = SocialXGateway(db_path=db, config_path=str(cfg),
                        telemetry_path=str(tmp_path / "t.jsonl"))
    gw._boot_time = 0
    apply_social_x_migrations(db)  # ensure actions table exists (empty)
    return ArchetypeBase(gateway=gw, social_x_db_path=db)


def test_b2_cooldown_is_24h():
    from titan_hcl.logic.social_x.archetypes.base import DEFAULT_AUTHOR_COOLDOWN_S
    assert DEFAULT_AUTHOR_COOLDOWN_S == 24 * 3600


def test_b1_self_handles_from_config(base_archetype):
    handles = base_archetype._self_handles()
    assert "your_x_handle" in handles      # from user_name
    assert "iamtitantech" in handles    # from self_handles list


def test_b1_self_handles_seed_cooldown_set(base_archetype):
    """With an empty actions table, the cooldown set is exactly the self-handles — so the outer archetypes' `if
    author in cooldown` always skips our own account.
    """
    cd = base_archetype.authors_on_cooldown(titan_id="T1")
    assert "your_x_handle" in cd
    assert "iamtitantech" in cd


def test_b1_author_on_cooldown_true_for_self(base_archetype):
    assert base_archetype.author_on_cooldown("iamtitantech", titan_id="T1") is True
    assert base_archetype.author_on_cooldown("your_x_handle", titan_id="T1") is True
    # a normal external account with no prior engagement is NOT on cooldown
    assert base_archetype.author_on_cooldown("some_random_user", titan_id="T1") is False
