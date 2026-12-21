"""Tests for"""

import asyncio

import pytest

from titan_hcl.logic.backup import RebirthBackup


# ── — PERSONALITY_PATHS canonical inventory ──────────────────────


def _personality_path_set():
    return {p[0] for p in RebirthBackup.PERSONALITY_PATHS}


@pytest.mark.parametrize("dropped", [
    "titan_constitution.md",
    "data/titan_directives.sig",
    "data/genesis_record.json",
    "data/genesis_nft_metadata.json",
    "data/birth_dna_snapshot.json",
    "data/titan_identity.json",
    "data/runtime_keypair.json",
    "data/zk_queue/pending.json",
    "data/sage_memory/buffer_metadata.json",
    "data/sage_memory/meta.json",
    "data/timechain/contract_stats.json",
])
def test_personality_drops_static_birth_and_ephemeral_files(dropped):
    """11 entries dropped from PERSONALITY_PATHS."""
    assert dropped not in _personality_path_set(), (
        f"{dropped!r} should be dropped from PERSONALITY_PATHS per (OR ephemeral / reconstructable)"
    )


def test_personality_readds_chronicle_after_writer_restored():
    """"""
    assert "titan_chronicles.md" in _personality_path_set(), (
        "titan_chronicles.md should be back in PERSONALITY_PATHS now that the chronicle writer is restored"
    )


@pytest.mark.parametrize("added", [
    "data/word_recipes.json",
    "data/outer_interface_state.json",
    "data/prediction/novelty_state.json",
    "data/word_resonance_dynamic.json",
    "data/dim_history/assessment_history.json",
    "data/meta_teacher/adoption_metrics.json",
    "data/mini_reasoning/",
    "data/titan_vm_v2/",
])
def test_personality_adds_critical_substrate_files(added):
    """8 entries added to PERSONALITY_PATHS."""
    assert added in _personality_path_set(), (
        f"{added!r} should be added to PERSONALITY_PATHS"
    )


# ── — config.toml conditional inclusion ──────────────

def test_config_toml_listed_in_personality_paths():
    """config.toml is statically listed (for the restore inverse-map) even though the producer gate decides
    inclusion.
    """
    paths = {p[0] for p in RebirthBackup.PERSONALITY_PATHS}
    assert "titan_hcl/config.toml" in paths, (
        "titan_hcl/config.toml must be in PERSONALITY_PATHS so "
        "backup_restore.build_arc_to_target can map it back on restore"
    )


@pytest.mark.parametrize("flag,expected", [
    (True, True),     # explicitly enabled → config.toml in the tarball
    (False, False),   # explicitly disabled → excluded
    (None, False),    # flag absent → DEFAULT is opt-OUT (false) — the safe default
])
def test_config_toml_backup_gate(tmp_path, monkeypatch, flag, expected):
    """The opt-in gate: create_personality_archive includes config.toml ONLY when [backup].backup_config_toml is true
    (default false). PERSONALITY_PATHS are cwd-relative, so build a minimal tree with just config.toml present.
    """
    import tarfile
    import titan_hcl.logic.backup as _backup_mod
    (tmp_path / "titan_hcl").mkdir()
    (tmp_path / "titan_hcl" / "config.toml").write_text('[api]\ninternal_key = ""\n')
    monkeypatch.chdir(tmp_path)

    _real_get_params = _backup_mod.get_params

    def _fake_get_params(section):
        if section == "backup":
            base = dict(_real_get_params("backup") or {})
            if flag is None:
                base.pop("backup_config_toml", None)   # absent → default opt-OUT
            else:
                base["backup_config_toml"] = flag
            return base
        return _real_get_params(section)

    monkeypatch.setattr(_backup_mod, "get_params", _fake_get_params)
    rb = RebirthBackup(network_client=None, titan_id="T1")
    out = tmp_path / "personality.tar.gz"
    rb.create_personality_archive(output_path=str(out), arweave_tier=False)
    with tarfile.open(out, "r:gz") as t:
        names = set(t.getnames())
    assert ("config.toml" in names) is expected, (
        f"backup_config_toml={flag!r}: config.toml in tarball should be {expected}"
    )


# ── — WEEKLY_EXTRA_PATHS canonical inventory ─────────────────────


def _weekly_path_set():
    return {p[0] for p in RebirthBackup.WEEKLY_EXTRA_PATHS}


@pytest.mark.parametrize("dropped", [
    "data/timechain/",          # → dedicated TIMECHAIN_PATHS
    "data/meditation_memos/",   # on-chain Solana memos
    "data/daily_nfts/",         # on-chain NFTs
    "data/testaments/",         # already on-chain AND on Arweave
    "data/backup_records/",     # reconstructable from unified manifest
])
def test_weekly_drops_redundant_or_dedicated_paths(dropped):
    """5 entries dropped from WEEKLY_EXTRA_PATHS."""
    assert dropped not in _weekly_path_set(), (
        f"{dropped!r} should be dropped from WEEKLY_EXTRA_PATHS"
    )


def test_weekly_adds_sage_memory_full_dir():
    """`data/sage_memory/` FULL DIR replaces the 2 pointer-only entries previously in PERSONALITY_PATHS; closes the
    half-broken state where pointer JSONs were in tarball but.memmap data was not.
    """
    assert "data/sage_memory/" in _weekly_path_set()


# ── — NEW TIMECHAIN_PATHS list ────────────────────────────────────


def test_timechain_paths_lists_7_chain_bin_files():
    """separate physical tarball, 7 chain.bin files."""
    t_set = {p[0] for p in RebirthBackup.TIMECHAIN_PATHS}
    for fork in ("conversation", "declarative", "episodic", "main",
                 "meta", "procedural", "system"):
        assert f"data/timechain/chain_{fork}.bin" in t_set


def test_timechain_paths_includes_index_db_and_auxiliary():
    """index.db (sqlite over chains) + auxiliary maker_proposals."""
    t_set = {p[0] for p in RebirthBackup.TIMECHAIN_PATHS}
    assert "data/timechain/index.db" in t_set
    assert "data/timechain/auxiliary/maker_proposals.db" in t_set


def test_timechain_paths_count_matches_spec():
    """7 chain.bin + index.db + maker_proposals.db = 9."""
    assert len(RebirthBackup.TIMECHAIN_PATHS) == 9




@pytest.mark.usefixtures("unified_backup_enabled")
def test_cas_locks_are_lazy_constructed():
    """Locks must be created lazily on first async use (not in sync __init__) so RebirthBackup can be instantiated at
    plugin boot before the event loop exists.
    """
    rb = RebirthBackup(network_client=None, titan_id="T1",
                       arweave_store=None, full_config={})
    assert rb._personality_cas_lock is None
    assert rb._soul_cas_lock is None
    assert rb._timechain_cas_lock is None
    # First call should construct
    lock = rb._get_personality_cas_lock()
    assert lock is not None
    assert isinstance(lock, asyncio.Lock)
    # Second call should return same instance
    assert rb._get_personality_cas_lock() is lock




@pytest.fixture
def unified_backup_enabled(config_served_from_file):
    """The same dict is served through the path the product reads."""
    config_served_from_file({"backup": {"unified_v2_enabled": True}})


def _unified_v2_rb(monkeypatch, ship_counter, tmp_path, *, shipped=True, raises=False):
    # The gate (and a real ship) read/write the manifest at base_dir="data"
    # RELATIVE to CWD — chdir to an isolated tmp so the fake never touches the
    # real data/ tree, and "today's event already landed?" is a clean check.
    (tmp_path / "data").mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path)
    rb = RebirthBackup(network_client=None, titan_id="T1",
                       arweave_store=None, full_config={
                           "backup": {"unified_v2_enabled": True},
                       })

    async def _fake_run(*a, **kw):
        ship_counter["n"] += 1
        await asyncio.sleep(0.02)  # widen the concurrent race window
        if raises:
            raise RuntimeError("simulated pipeline failure")
        if shipped:
            from titan_hcl.logic.backup_unified_manifest import (
                UnifiedManifest, make_event)
            try:
                m = UnifiedManifest.load(titan_id="T1", base_dir="data")
            except Exception:
                m = UnifiedManifest("T1", base_dir="data")
            if not m.events:
                m.append_event(make_event(
                    event_id="evt-today", event_type="baseline",
                    prev_event_id=None, baseline_trigger="first_event",
                    personality={"tx_id": "ar_p", "merkle_root": "p",
                                 "size_bytes": 1, "diff_mode": "baseline"},
                    timechain={"tx_id": "ar_t", "merkle_root": "t",
                               "size_bytes": 1, "diff_mode": "baseline"},
                    zk_commit_tx="fakesig"))
                m.save()
        return shipped

    monkeypatch.setattr(rb, "_inline_build_and_ship_v2", _fake_run)
    monkeypatch.setattr(rb, "_alert_backup_failure", lambda *a, **kw: None)
    monkeypatch.setattr(rb, "_save_backup_state", lambda *a, **kw: None)
    return rb


@pytest.mark.asyncio
@pytest.mark.usefixtures("unified_backup_enabled")
async def test_unified_v2_ships_once_per_day_across_concurrent_meditations(monkeypatch, tmp_path):
    """10 concurrent MEDITATION_COMPLETE in one UTC day → exactly 1 ship."""
    counter = {"n": 0}
    rb = _unified_v2_rb(monkeypatch, counter, tmp_path, shipped=True)
    payload = {"success": True, "epoch": 1, "promoted": 0}
    await asyncio.gather(*[rb.on_meditation_complete(payload) for _ in range(10)])
    assert counter["n"] == 1, (
        f"unified_v2 daily gate should ship exactly once across 10 concurrent "
        f"meditations; observed {counter['n']}. Regression: backup-v2 "
        f"multi-fire (2+ Arweave backups/day) re-opened."
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("unified_backup_enabled")
async def test_unified_v2_second_meditation_same_day_is_skipped(monkeypatch, tmp_path):
    """Sequential meditations the same day → only the 1st ships."""
    counter = {"n": 0}
    rb = _unified_v2_rb(monkeypatch, counter, tmp_path, shipped=True)
    payload = {"success": True, "epoch": 1, "promoted": 0}
    await rb.on_meditation_complete(payload)
    await rb.on_meditation_complete(payload)
    await rb.on_meditation_complete(payload)
    assert counter["n"] == 1


def _today_utc():
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")


@pytest.mark.asyncio
@pytest.mark.usefixtures("unified_backup_enabled")
async def test_unified_v2_releases_day_on_failure_so_next_retries(monkeypatch, tmp_path):
    """A raising pipeline must RELEASE the claimed day (date != today) so the next meditation retries today's backup."""
    counter = {"n": 0}
    rb = _unified_v2_rb(monkeypatch, counter, tmp_path, raises=True)
    rb._last_personality_date = ""  # cold start (no prior backup)
    payload = {"success": True, "epoch": 1, "promoted": 0}
    await rb.on_meditation_complete(payload)        # raises → day released
    assert rb._last_personality_date != _today_utc()  # claim rolled back
    # Second meditation can now retry (it will attempt the pipeline again).
    await rb.on_meditation_complete(payload)
    assert counter["n"] == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("unified_backup_enabled")
async def test_unified_v2_releases_day_on_no_ship_so_next_retries(monkeypatch, tmp_path):
    """shipped=False (no-change OR non-raising failure) must also release the day — today's backup wasn't produced,
    so a later meditation can still land exactly one backup.
    """
    counter = {"n": 0}
    rb = _unified_v2_rb(monkeypatch, counter, tmp_path, shipped=False)
    rb._last_personality_date = ""  # cold start
    payload = {"success": True, "epoch": 1, "promoted": 0}
    await rb.on_meditation_complete(payload)
    assert rb._last_personality_date != _today_utc()
    await rb.on_meditation_complete(payload)
    assert counter["n"] == 2
