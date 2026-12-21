"""v6/synthesis/skills/* observatory routes (D--PHASE8)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest


# Set TITAN_DATA_DIR to a tmpdir BEFORE importing the handler module
# so the snapshot path resolves there.
@pytest.fixture()
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TITAN_DATA_DIR", str(tmp_path))
    return tmp_path


def _write_snapshot(data_dir: Path, payload: dict) -> Path:
    p = data_dir / "skills_snapshot.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def _flush_snapshot_cache():
    """Tests share process; clear the mtime cache between tests."""
    from titan_hcl.api import synthesis_skill_handlers
    synthesis_skill_handlers._SNAPSHOT_CACHE.clear()


# ── list ───────────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_list_missing_snapshot_returns_empty(isolated_data_dir):
    _flush_snapshot_cache()
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_list
    request = MagicMock()
    resp = await get_v6_synthesis_skills_list(request)
    assert resp["ok"] is True
    assert resp["snapshot"] == "missing"
    assert resp["count"] == 0
    assert resp["skills"] == []


@pytest.mark.anyio
async def test_list_returns_skills(isolated_data_dir):
    _flush_snapshot_cache()
    _write_snapshot(isolated_data_dir, {
        "version": 1, "ts": time.time(), "count": 2,
        "skills": [
            {"skill_id": "s1", "name": "skill 1", "utility_score": 0.7},
            {"skill_id": "s2", "name": "skill 2", "utility_score": 0.4},
        ],
    })
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_list
    resp = await get_v6_synthesis_skills_list(MagicMock())
    assert resp["ok"] is True
    assert resp["snapshot"] == "ok"
    assert resp["count"] == 2
    assert len(resp["skills"]) == 2


@pytest.mark.anyio
async def test_list_stale_snapshot(isolated_data_dir, monkeypatch):
    _flush_snapshot_cache()
    p = _write_snapshot(isolated_data_dir, {
        "version": 1, "ts": time.time(), "count": 0, "skills": [],
    })
    # Backdate mtime past staleness threshold
    old = time.time() - 700
    os.utime(p, (old, old))
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_list
    resp = await get_v6_synthesis_skills_list(MagicMock())
    assert resp["snapshot"] == "stale"


@pytest.mark.anyio
async def test_list_corrupt_snapshot(isolated_data_dir):
    _flush_snapshot_cache()
    p = isolated_data_dir / "skills_snapshot.json"
    p.write_text("{not json", encoding="utf-8")
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_list
    resp = await get_v6_synthesis_skills_list(MagicMock())
    assert resp["snapshot"] == "corrupt"
    assert resp["skills"] == []


# ── detail ─────────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_detail_missing_skill_id_returns_error(isolated_data_dir):
    _flush_snapshot_cache()
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_detail
    req = MagicMock()
    req.query_params = {}
    resp = await get_v6_synthesis_skills_detail(req)
    assert resp["ok"] is False
    assert "skill_id" in resp.get("error", "")


@pytest.mark.anyio
async def test_detail_returns_skill(isolated_data_dir):
    _flush_snapshot_cache()
    _write_snapshot(isolated_data_dir, {
        "version": 1, "ts": time.time(), "count": 1,
        "skills": [{"skill_id": "skill_X", "name": "X", "utility_score": 0.5}],
    })
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_detail
    req = MagicMock()
    req.query_params = {"skill_id": "skill_X"}
    resp = await get_v6_synthesis_skills_detail(req)
    assert resp["ok"] is True
    assert resp["skill"]["skill_id"] == "skill_X"


@pytest.mark.anyio
async def test_detail_returns_null_when_not_found(isolated_data_dir):
    _flush_snapshot_cache()
    _write_snapshot(isolated_data_dir, {
        "version": 1, "ts": time.time(), "count": 0, "skills": [],
    })
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_detail
    req = MagicMock()
    req.query_params = {"skill_id": "missing"}
    resp = await get_v6_synthesis_skills_detail(req)
    assert resp["ok"] is True
    assert resp["skill"] is None


# ── recent ─────────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_recent_no_index_db_returns_empty(isolated_data_dir):
    _flush_snapshot_cache()
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_recent
    resp = await get_v6_synthesis_skills_recent(MagicMock())
    assert resp["ok"] is True
    assert resp["source"] == "no_index_db"
    assert resp["passes"] == []


def _chain_with_meta_batches(data_dir: Path, batches: list[tuple[float, list[dict]]]):
    """A REAL chain under `<data_dir>/timechain` — genesis, then one meta-fork batch block per entry (`(timestamp,
    tx_summaries)`), written by the product's own `TimeChain.commit_block`.
    """
    from titan_hcl.logic.timechain import FORK_META, BlockPayload, TimeChain
    tc = TimeChain(data_dir=str(data_dir / "timechain"), titan_id="TZ")
    tc.create_genesis({"maker_pubkey": "test", "soul_hash": "0" * 64})
    for ts, summaries in batches:
        block = tc.commit_block(
            fork_id=FORK_META, epoch_id=1,
            payload=BlockPayload(thought_type="meta", source="dream",
                                 content={"tx_summaries": summaries}, tags=["v2_batch"]),
            pot_nonce=0, chi_spent=0.0, neuromod_state={}, timestamp=ts)
        assert block is not None
    return tc


@pytest.mark.anyio
async def test_recent_reads_mining_passes_from_the_meta_forks_batch_blocks(isolated_data_dir):
    """A mining pass is sealed INSIDE a meta-fork batch block (the block's own row says `v2_batch`, never
    `skill_mining_pass`), so the route walks the fork's blocks and reads each block's summaries from the chain
    file.
    """
    _flush_snapshot_cache()
    now = time.time()
    _chain_with_meta_batches(isolated_data_dir, [
        (now - 100, [{"type": "skill_mining_pass", "hash": "h_pass_1", "tags": ["skill_mining_pass"]},
                     {"type": "tool_call", "hash": "h_other"}]),
        (now - 50, [{"type": "skill_mining_pass", "hash": "h_pass_2", "tags": ["skill_mining_pass"]}]),
        (now - 25, [{"type": "tool_call", "hash": "h_other_2"}]),
    ])
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_recent
    resp = await get_v6_synthesis_skills_recent(MagicMock())
    assert resp["ok"] is True and resp["source"] == "chain_v2"
    # the two passes, most recent first; the tool_call summaries are not passes
    assert [p["tx_hash"] for p in resp["passes"]] == ["h_pass_2", "h_pass_1"]
    assert resp["passes"][0]["ts"] == pytest.approx(now - 50, abs=1.0)


# ── coverage ───────────────────────────────────────────────────────────


def _worker_exports_coverage(data_dir: Path, tool_calls: list[dict], tmp_path: Path, *, now: float) -> None:
    """The coverage block is COMPUTED by the synthesis worker (`CoverageAnalyzer` over the v2-aware reader) and
    written to `oracles_snapshot.json` by `OracleSnapshotExporter`; the route only reads that file. So the test
    runs the real producer over these tool-call TXs and lets the route read what it wrote — a key renamed on
    either side fails here.
    """
    from queue import Queue

    import duckdb
    from titan_hcl.synthesis.oracle_coverage import CoverageAnalyzer
    from titan_hcl.synthesis.oracle_gate import OracleGate, OracleGateConfig
    from titan_hcl.synthesis.oracle_router import OracleRouter, OracleSpendStore
    from titan_hcl.synthesis.oracle_snapshot import OracleSnapshotExporter
    from titan_hcl.synthesis.outer_memory_writer import OuterMemoryWriter

    gate_config = OracleGateConfig(balance_sol_baseline=1.0, admit_threshold=0.15,
                                   default_daily_sol_budget=0.1, daily_sol_budget={})
    spend = OracleSpendStore(duckdb.connect(str(tmp_path / "synthesis.duckdb")))
    router = OracleRouter(gate=OracleGate(gate_config), spend_store=spend,
                          outer_memory_writer=OuterMemoryWriter(Queue(), src="test_p8"),
                          balance_provider=lambda: 1.0)
    analyzer = CoverageAnalyzer(
        tool_call_reader=lambda since_ts, cap: [t for t in tool_calls if t["ts"] >= since_ts],
        batch_reader=lambda since_ts, cap: [],
        now_fn=lambda: now, default_window_seconds=24 * 3600.0)
    exported = OracleSnapshotExporter(
        router=router, spend_store=spend, gate_config=gate_config, coverage_analyzer=analyzer,
        snapshot_path=str(data_dir / "oracles_snapshot.json")).export(now=now)
    assert exported is True


@pytest.mark.anyio
async def test_coverage_without_a_snapshot_says_so_and_reports_zero(isolated_data_dir):
    _flush_snapshot_cache()
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_coverage
    resp = await get_v6_synthesis_skills_coverage(MagicMock())
    assert resp["ok"] is True
    assert (resp["source"], resp["snapshot"]) == ("oracles_snapshot", "missing")
    assert resp["coverage_ratio"] == 0.0 and resp["denominator"] == 0


@pytest.mark.anyio
async def test_coverage_computes_ratio(isolated_data_dir, tmp_path):
    _flush_snapshot_cache()
    now = time.time()
    _worker_exports_coverage(isolated_data_dir, [
        {"tx_hash": "h1", "ts": now - 100, "scored_by": "oracle"},
        {"tx_hash": "h2", "ts": now - 50, "scored_by": "llm"},
        {"tx_hash": "h3", "ts": now - 30, "scored_by": None},
    ], tmp_path, now=now)
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_coverage
    resp = await get_v6_synthesis_skills_coverage(MagicMock())
    assert resp["snapshot"] != "missing"
    assert resp["denominator"] == 3
    assert resp["numerator"] == 2
    assert resp["coverage_ratio"] == pytest.approx(2 / 3)
    assert resp["scored_by_breakdown"] == {"oracle": 1, "llm": 1, "null": 1}
    assert resp["window_hours"] == 24.0
    assert resp["a6_gate_passes"] is False          # 67% is below the 95% gate


@pytest.mark.anyio
async def test_coverage_excludes_outside_window(isolated_data_dir, tmp_path):
    """Only TXs within the analyzer's window count."""
    _flush_snapshot_cache()
    now = time.time()
    _worker_exports_coverage(isolated_data_dir, [
        {"tx_hash": "in_window", "ts": now - 3600, "scored_by": "oracle"},
        {"tx_hash": "out_of_window", "ts": now - 48 * 3600, "scored_by": "oracle"},
    ], tmp_path, now=now)
    from titan_hcl.api.synthesis_skill_handlers import get_v6_synthesis_skills_coverage
    resp = await get_v6_synthesis_skills_coverage(MagicMock())
    assert resp["denominator"] == 1
    assert resp["numerator"] == 1
    assert resp["a6_gate_passes"] is True


# ── Route table + dashboard registration ───────────────────────────────


def test_routes_registered_in_v6():
    from titan_hcl.api import v6 as v6_module
    routes = {r[0] for r in v6_module._T if isinstance(r, tuple)}
    assert "/v6/synthesis/skills" in routes
    assert "/v6/synthesis/skills/detail" in routes
    assert "/v6/synthesis/skills/recent" in routes
    assert "/v6/synthesis/skills/coverage" in routes


def test_handlers_re_exported_by_dashboard():
    from titan_hcl.api import dashboard
    for fname in (
        "get_v6_synthesis_skills_list",
        "get_v6_synthesis_skills_detail",
        "get_v6_synthesis_skills_recent",
        "get_v6_synthesis_skills_coverage",
    ):
        assert hasattr(dashboard, fname), f"dashboard missing {fname}"
