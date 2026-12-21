"""the per-reply sovereignty scores are Titan's history."""
from __future__ import annotations

import json
import pathlib
import queue
import re
import threading
import time

import duckdb
import pytest

from titan_hcl import bus
from titan_hcl.core.direct_memory import TitanDuckDB
from titan_hcl.modules.synthesis_worker import synthesis_worker_main


DAY = 86400.0
REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def db_path(tmp_path):
    """A store file shaped the way production creates it, closed again."""
    p = tmp_path / "synthesis.duckdb"
    db = TitanDuckDB(str(p))
    db._conn.close()
    return str(p)


@pytest.fixture(autouse=True)
def _own_shm(monkeypatch, tmp_path):
    monkeypatch.setenv("TITAN_SHM_ROOT", str(tmp_path / "shm"))


@pytest.fixture(autouse=True)
def titan_root(monkeypatch, tmp_path):
    """A checkout-shaped root of this test's own: the worker writes its metrics snapshot to `<root>/data`
    (TITAN_DATA_DIR), where the readers look for it.
    """
    root = tmp_path / "root"
    (root / "data").mkdir(parents=True)
    monkeypatch.setenv("TITAN_DATA_DIR", str(root / "data"))
    return root


def _snapshot(root) -> dict:
    path = root / "data" / "synthesis_metrics_snapshot.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("sovereignty") or {}
    except (OSError, ValueError):
        return {}


def _wait_for(pred, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.1)
    return False


def _seed(db_path: str, ddl: str, insert: str, rows: list) -> None:
    con = duckdb.connect(db_path)
    con.execute(ddl)
    con.executemany(insert, rows)
    con.close()


def _boot_and_stop(db_path: str, during=None) -> None:
    """Boot the real worker, wait until its first recompute pass, run `during` (given the worker's inbox), shut it
    down cleanly.
    """
    recv_q: queue.Queue = queue.Queue()
    send_q: queue.Queue = queue.Queue()
    config = {"titan_id": "test", "memory_db_path": db_path,
              "recompute_interval_s": 0.5}
    t = threading.Thread(target=synthesis_worker_main,
                         args=(recv_q, send_q, "synthesis_test", config),
                         daemon=True, name="synthesis_marks_history")
    t.start()
    seen: list = []
    deadline = time.time() + 30.0
    while time.time() < deadline:
        while not send_q.empty():
            seen.append(send_q.get_nowait().get("type"))
        if bus.SYNTHESIS_RECOMPUTE_DONE in seen:
            break
        time.sleep(0.1)
    try:
        assert bus.SYNTHESIS_RECOMPUTE_DONE in seen, (
            f"the worker never finished a recompute pass (boot failed?): {seen}")
        if during is not None:
            during(recv_q)
    finally:
        recv_q.put({"type": bus.MODULE_SHUTDOWN, "payload": {}})
        t.join(timeout=15.0)
    assert not t.is_alive(), "the worker did not shut down"


def _rows(db_path: str, sql: str) -> list:
    con = duckdb.connect(db_path, read_only=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


# ── the boot keeps what it finds ─────────────────────────────────────────────

def test_a_boot_keeps_every_mark_however_old(db_path):
    """Marks 20, 30 and 400 days old are all still there after a boot: 0 deleted."""
    now = time.time()
    old = [(now - 20 * DAY - i, 0.10 + 0.01 * i, 0.05, 0.40) for i in range(5)]
    old += [(now - 30 * DAY, 0.20, 0.10, 0.50), (now - 400 * DAY, 0.30, 0.20, 0.60)]
    _seed(db_path,
          "CREATE TABLE sovereignty_marks (ts DOUBLE, s DOUBLE, e DOUBLE, v DOUBLE)",
          "INSERT INTO sovereignty_marks VALUES (?, ?, ?, ?)", old)

    _boot_and_stop(db_path)

    kept = _rows(db_path, "SELECT ts, s, e, v FROM sovereignty_marks ORDER BY ts")
    assert len(kept) == len(old), (
        f"the boot deleted {len(old) - len(kept)} of {len(old)} marks — a per-reply "
        "score is computed once, at the reply, and nothing can recompute it")
    assert kept == sorted(old)


def test_a_table_from_before_the_components_is_migrated_with_its_rows(db_path):
    """The (ts, s) store gains e and v; its rows keep their scores."""
    now = time.time()
    legacy = [(now - 50 * DAY - i, 0.25 + 0.05 * i) for i in range(3)]
    _seed(db_path, "CREATE TABLE sovereignty_marks (ts DOUBLE, s DOUBLE)",
          "INSERT INTO sovereignty_marks VALUES (?, ?)", legacy)

    _boot_and_stop(db_path)

    kept = _rows(db_path, "SELECT ts, s, e, v FROM sovereignty_marks ORDER BY ts")
    assert [(r[0], r[1]) for r in kept] == sorted(legacy), (
        "a column change dropped the marks instead of migrating them")
    assert all(r[2] == 0.0 and r[3] == 0.0 for r in kept), (
        "a migrated mark has no components: they read 0.0, never NULL")


def test_a_table_that_cannot_be_migrated_is_kept_aside_not_dropped(db_path):
    """The old count-ratio store has no score to migrate: it is renamed and kept."""
    now = time.time()
    ratio = [(now - 200 * DAY, "needed", "cited_recall"),
             (now - 199 * DAY, "satisfied", "cited_recall")]
    _seed(db_path,
          "CREATE TABLE sovereignty_marks (ts DOUBLE, mark_type VARCHAR, kind VARCHAR)",
          "INSERT INTO sovereignty_marks VALUES (?, ?, ?)", ratio)

    _boot_and_stop(db_path)

    tables = [r[0] for r in _rows(
        db_path, "SELECT table_name FROM information_schema.tables "
                 "WHERE table_name LIKE 'sovereignty_marks%' ORDER BY 1")]
    aside = [t for t in tables if t != "sovereignty_marks"]
    assert "sovereignty_marks" in tables and len(aside) == 1, (
        f"expected the current table plus ONE kept-aside table, found {tables}")
    assert _rows(db_path, f'SELECT ts, mark_type, kind FROM "{aside[0]}" ORDER BY ts') \
        == sorted(ratio), "the rows of the table that could not be migrated are gone"
    cols = {r[0] for r in _rows(
        db_path, "SELECT column_name FROM information_schema.columns "
                 "WHERE table_name = 'sovereignty_marks'")}
    assert cols == {"ts", "s", "e", "v"}


def test_a_reply_is_appended_to_the_history(db_path, titan_root):
    """A reply's score reaches the table through the worker's own message loop."""
    now = time.time()
    _seed(db_path,
          "CREATE TABLE sovereignty_marks (ts DOUBLE, s DOUBLE, e DOUBLE, v DOUBLE)",
          "INSERT INTO sovereignty_marks VALUES (?, ?, ?, ?)",
          [(now - 20 * DAY, 0.10, 0.05, 0.40)])

    def one_reply(inbox):
        inbox.put({"type": bus.KNOWLEDGE_MOMENT, "payload": {
            "ts": now, "s_reply": 0.5, "e_reply": 0.4, "v_reply": 0.7}})
        # The snapshot showing the reply means the worker handled the message;
        # the row itself is flushed by the clean shutdown that follows.
        assert _wait_for(lambda: ((_snapshot(titan_root).get("windows") or {})
                                  .get("24h") or {}).get("replies") == 1, timeout=45.0)

    _boot_and_stop(db_path, during=one_reply)

    kept = _rows(db_path, "SELECT s, e, v FROM sovereignty_marks ORDER BY ts")
    assert kept == [(0.10, 0.05, 0.40), (0.5, 0.4, 0.7)]


# ── the class: no statement in the product removes a mark ────────────────────

def test_no_product_statement_deletes_or_drops_the_marks():
    """Not one `DELETE FROM` / `DROP TABLE` / `TRUNCATE` on the marks in the product."""
    removes = re.compile(
        r"(DELETE\s+FROM|DROP\s+TABLE(\s+IF\s+EXISTS)?|TRUNCATE(\s+TABLE)?)\s+"
        r"[\"'`]?(sovereignty_marks|(?-i:\{TABLE\}))", re.IGNORECASE)
    found = []
    for path in sorted((REPO / "titan_hcl").rglob("*.py")):
        own_module = path.name == "sovereignty_marks.py"
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = removes.search(line)
            # `{TABLE}` is this table only inside its own module.
            if m and (own_module or "{TABLE}" not in m.group(0)):
                found.append(f"{path.relative_to(REPO)}:{n}: {line.strip()}")
    assert not found, (
        "the per-reply sovereignty scores are history \u2014 these statements remove them:\n  " + "\n  ".join(found))


# ── the `all` window is the whole history ────────────────────────────────────

def test_the_all_window_counts_every_stored_mark(db_path, titan_root):
    """7 stored marks aged 20-400 days + 1 new reply: `all` reports 8, and their mean."""
    now = time.time()
    old = [(now - 20 * DAY - i, 0.10 + 0.01 * i, 0.05, 0.40) for i in range(5)]
    old += [(now - 30 * DAY, 0.20, 0.10, 0.50), (now - 400 * DAY, 0.30, 0.20, 0.60)]
    _seed(db_path,
          "CREATE TABLE sovereignty_marks (ts DOUBLE, s DOUBLE, e DOUBLE, v DOUBLE)",
          "INSERT INTO sovereignty_marks VALUES (?, ?, ?, ?)", old)
    seen = {}

    def one_reply(inbox):
        inbox.put({"type": bus.KNOWLEDGE_MOMENT, "payload": {
            "ts": now, "s_reply": 0.5, "e_reply": 0.4, "v_reply": 0.7}})

        def counted():
            seen.update(_snapshot(titan_root))
            return ((seen.get("windows") or {}).get("24h") or {}).get("replies") == 1
        assert _wait_for(counted), f"the reply never reached the snapshot: {seen}"

    _boot_and_stop(db_path, during=one_reply)

    all_time = seen["windows"]["all"]
    scores = [r[1] for r in old] + [0.5]
    assert all_time["replies"] == 8, (
        f"`all` reports {all_time['replies']} replies; the table holds 8 — "
        "it is the last week held in memory, not all time")
    assert all_time["sovereignty"] == pytest.approx(sum(scores) / 8, abs=1e-4)
    assert all_time["e"] == pytest.approx((5 * 0.05 + 0.10 + 0.20 + 0.4) / 8, abs=1e-4)
    assert seen["windows"]["24h"]["sovereignty"] == pytest.approx(0.5, abs=1e-4)


# ── "no recent reply" is not zero ────────────────────────────────────────────

def _twenty_day_silence(db_path):
    """"""
    now = time.time()
    last_week = [(now - 20 * DAY - 3600.0 * i, 0.10 + 0.02 * i, 0.05, 0.40)
                 for i in range(5)]                       # newest first
    older = [(now - 30 * DAY, 0.90, 0.90, 0.90)]          # outside that week
    _seed(db_path,
          "CREATE TABLE sovereignty_marks (ts DOUBLE, s DOUBLE, e DOUBLE, v DOUBLE)",
          "INSERT INTO sovereignty_marks VALUES (?, ?, ?, ?)", last_week + older)
    return now, last_week


def _boot_and_read(db_path, titan_root, during=None, until=None) -> dict:
    """Boot, optionally act, then read the snapshot once `until(sovereignty)` holds — a condition, never a sleep:
    under a loaded box the export pass that carries a reply can be seconds away (it failed twice in the parallel
    suite with a fixed 1.5 s wait).
    """
    seen = {}
    until = until or (lambda sov: "windows" in sov)

    def read(inbox):
        if during is not None:
            during(inbox)
        assert _wait_for(lambda: until(_snapshot(titan_root)), timeout=45.0), (
            f"the snapshot never reached the expected state: {_snapshot(titan_root)}")
        seen.update(_snapshot(titan_root))

    _boot_and_stop(db_path, during=read)
    return seen


def test_after_a_long_silence_the_snapshot_says_no_value_and_the_last_known(
        db_path, titan_root):
    """7d holds no reply → null, never 0.0; `last_known` = the week that ended at the last reply (5 marks, mean
    0.14), with that reply's timestamp.
    """
    now, last_week = _twenty_day_silence(db_path)

    sov = _boot_and_read(db_path, titan_root)

    for w in ("24h", "7d"):
        win = sov["windows"][w]
        assert win["replies"] == 0
        assert win["sovereignty"] is None and win["e"] is None and win["v"] is None, (
            f"the empty {w} window reports {win['sovereignty']!r} — an absent value "
            "must not read as a score of zero")
        assert win["trend"] is None
    last = sov["last_known"]
    assert last is not None, "the snapshot carries no last known score"
    assert last["replies"] == 5
    assert last["sovereignty"] == pytest.approx(0.14, abs=1e-4)
    assert last["e"] == pytest.approx(0.05, abs=1e-4)
    assert last["as_of"] == pytest.approx(last_week[0][0], abs=1e-3)
    assert sov["windows"]["all"]["replies"] == 6


def test_every_reader_gets_the_last_known_score_with_its_age(db_path, titan_root):
    """The one read function: s = 0.14 (1400 bp on-chain), stale, ~20 days old."""
    from titan_hcl.synthesis.sovereignty_readout import (
        read_rolling_sovereignty, rolling_sovereignty_bp)
    now, last_week = _twenty_day_silence(db_path)

    _boot_and_read(db_path, titan_root)
    got = read_rolling_sovereignty(str(titan_root))

    assert got["s"] == pytest.approx(0.14, abs=1e-4), (
        f"after a 20-day silence every reader gets s={got['s']} — the on-chain "
        "commit, the inner state and the page would all say Titan has no sovereignty")
    assert got["stale"] is True
    assert got["as_of"] == pytest.approx(last_week[0][0], abs=1e-3)
    assert got["age_s"] == pytest.approx(20 * DAY, abs=120.0)
    assert got["replies"] == 5
    assert rolling_sovereignty_bp(str(titan_root)) == 1400


def test_a_fresh_reply_is_the_score_again(db_path, titan_root):
    """One reply after the silence: readers get the live 7d window, not the old one."""
    from titan_hcl.synthesis.sovereignty_readout import read_rolling_sovereignty
    now, _ = _twenty_day_silence(db_path)

    def one_reply(inbox):
        inbox.put({"type": bus.KNOWLEDGE_MOMENT, "payload": {
            "ts": now, "s_reply": 0.5, "e_reply": 0.4, "v_reply": 0.7}})

    sov = _boot_and_read(
        db_path, titan_root, during=one_reply,
        until=lambda s: ((s.get("windows") or {}).get("7d") or {}).get("replies") == 1)
    got = read_rolling_sovereignty(str(titan_root))

    assert sov["windows"]["7d"]["replies"] == 1
    assert sov["windows"]["7d"]["trend"] is None, (
        "the week before held no reply: there is nothing to compare with, "
        "so the trend is absent — not +the whole score")
    assert got["s"] == pytest.approx(0.5, abs=1e-4)
    assert got["stale"] is False and got["window"] == "7d"
    assert got["age_s"] == pytest.approx(0.0, abs=120.0)


def test_a_titan_that_never_replied_reads_zero_because_then_zero_is_true(
        db_path, titan_root):
    from titan_hcl.synthesis.sovereignty_readout import (
        read_rolling_sovereignty, rolling_sovereignty_bp)

    sov = _boot_and_read(db_path, titan_root)
    got = read_rolling_sovereignty(str(titan_root))

    assert sov["last_known"] is None
    assert sov["windows"]["all"] == {
        "replies": 0, "sovereignty": None, "e": None, "v": None, "trend": None}
    assert got["s"] == 0.0 and got["replies"] == 0
    assert got["stale"] is False and got["as_of"] is None
    assert rolling_sovereignty_bp(str(titan_root)) == 0
