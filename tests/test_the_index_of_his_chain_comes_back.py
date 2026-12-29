"""The index of his chain is a database, and part of it stands nowhere else (how he felt at each block). A daily
backup gives it back exactly; what an old or torn backup brings is put in order, and made anew from the chain
only when nothing else is left.
"""
import sqlite3
from pathlib import Path

import pytest

from tests.test_a_recovery_follows_the_certificates import World
from titan_hcl.logic.timechain import FORK_DECLARATIVE, FORK_EPISODIC, BlockPayload, TimeChain, make_index_whole

FELT = {"DA": 0.7, "ACh": 0.5, "NE": 0.3, "5HT": 0.5, "GABA": 0.5, "endorphin": 0.5}


def lives(tc, n, start=0):
    for i in range(start, start + n):
        assert tc.commit_block(FORK_DECLARATIVE if i % 3 else FORK_EPISODIC, epoch_id=i, pot_nonce=1, chi_spent=0.001, neuromod_state=FELT, payload=BlockPayload(
            thought_type=f"kind{i % 7}", source="test", content={"n": i}, significance=0.5, tags=[f"t{i % 11}"]))


def rows(folder):
    with sqlite3.connect(Path(folder) / "index.db") as c:
        assert c.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        return sorted(c.execute("SELECT block_hash, fork_id, block_height, thought_type, neuromod_da, tags, file_offset FROM block_index"))


@pytest.fixture
def chain(tmp_path):
    tc = TimeChain(data_dir=str(tmp_path / "timechain"), titan_id="luna")
    tc.create_genesis({"birth": True})
    lives(tc, 60)
    return tmp_path / "timechain"


def test_a_daily_backup_gives_the_index_back_exactly(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch)
    tc = TimeChain(data_dir="data/timechain", titan_id="luna")
    tc.create_genesis({"birth": True})
    lives(tc, 200)
    world.backup()
    lives(tc, 200, start=200)
    world.backup(daily=True)
    before = rows("data/timechain")
    world.comes_back(world.key.pubkey(), world.part)
    assert rows(tmp_path / f"machine{world.n}/data/timechain") == before and len(before) == 401


def test_a_block_without_a_row_gets_one_and_the_others_keep_what_only_they_hold(chain):
    before = rows(chain)
    with sqlite3.connect(chain / "index.db") as c:
        c.execute("DELETE FROM block_index WHERE epoch_id >= 50")
    assert make_index_whole(str(chain), "luna") == "10 blocks entered that were missing in it"
    after = rows(chain)
    assert [r[:4] + r[5:] for r in after] == [r[:4] + r[5:] for r in before] and sum(r[4] == FELT["DA"] for r in after) == sum(r[4] == FELT["DA"] for r in before) - 10
    assert make_index_whole(str(chain), "luna") == ""


def test_a_torn_index_is_put_in_order_without_losing_how_he_felt(chain):
    before = rows(chain)
    with sqlite3.connect(chain / "index.db") as c:      # the fault of the backup of June 2026: rows that a lookup table does not know
        c.execute("PRAGMA writable_schema=ON")
        kept = c.execute("SELECT sql FROM sqlite_master WHERE name='idx_bi_type'").fetchone()[0]
        c.execute("UPDATE sqlite_master SET sql='CREATE INDEX idx_bi_type ON block_index(source)' WHERE name='idx_bi_type'")
    with sqlite3.connect(chain / "index.db") as c:
        c.execute("REINDEX idx_bi_type")
        c.execute("PRAGMA writable_schema=ON")
        c.execute("UPDATE sqlite_master SET sql=? WHERE name='idx_bi_type'", (kept,))
    with sqlite3.connect(chain / "index.db") as c:
        assert c.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
    assert make_index_whole(str(chain), "luna") == "put in order"
    assert rows(chain) == before


@pytest.mark.parametrize("left", [b"not a database at all" * 500, None])
def test_an_index_that_is_lost_is_made_from_the_chain(chain, left):
    before = rows(chain)
    for f in chain.glob("index.db*"):
        f.unlink()
    if left:
        (chain / "index.db").write_bytes(left)
    assert make_index_whole(str(chain), "luna").startswith("made anew from the chain")
    assert [r[:4] for r in rows(chain)] == [r[:4] for r in before]
