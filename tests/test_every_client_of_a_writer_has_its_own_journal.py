"""An unconfirmed write is kept in a journal until the writer has it. Two parts of one process that write to the
same database each have their own.
"""
import dataclasses

import pytest

from tests.test_imw_end_to_end import _spawn_daemon, tmp_cfg  # noqa: F401 (fixture)
from titan_hcl.persistence.journal import CallerJournal, scan_orphan_journals
from titan_hcl.persistence.writer_client import InnerMemoryWriterClient


@pytest.fixture
def two(tmp_cfg):  # noqa: F811
    _, stop = _spawn_daemon(tmp_cfg)
    clients = [InnerMemoryWriterClient(tmp_cfg, caller_name=n, _from_get_client=True) for n in ("words", "sentences")]
    yield clients
    for c in clients:
        c.close()
    stop()


def _kept(path) -> list[str]:
    journal = CallerJournal(str(path), pid=1)
    try:
        return [rec["req_id"] for _, _, rec in journal.iter_unacked()]
    finally:
        journal.close()


def test_what_two_parts_of_a_process_have_not_yet_confirmed_is_all_kept(two, tmp_cfg):  # noqa: F811
    for n in range(6):
        for client in two:
            client._journal.append(f"{client._caller.split(':')[0]}-{n}", "INSERT INTO t (v) VALUES (?)", [n] * (1 + 7 * n))
    kept = [r for c in two for r in _kept(c._journal._path)]
    assert sorted(kept) == sorted(f"{who}-{n}" for who in ("words", "sentences") for n in range(6))


def test_also_two_with_the_same_name_do_not_share_one(tmp_cfg):  # noqa: F811
    _, stop = _spawn_daemon(tmp_cfg)
    first, second = (InnerMemoryWriterClient(tmp_cfg, caller_name="observatory_db", _from_get_client=True) for _ in range(2))
    try:
        assert first._journal._path != second._journal._path
    finally:
        first.close()
        second.close()
    again = InnerMemoryWriterClient(tmp_cfg, caller_name="observatory_db", _from_get_client=True)
    try:
        assert again._journal._path == first._journal._path, "the next one goes on with what the last one left"
    finally:
        again.close()
        stop()


def test_the_writer_finds_what_an_ended_process_left(two, tmp_cfg):  # noqa: F811
    mine = {str(c._journal._path) for c in two}
    pid = int(two[0]._caller.split(":")[1])
    prefix = dataclasses.asdict(tmp_cfg)["socket_path"].rsplit("/", 1)[1].removesuffix(".sock")
    for path in mine:       # as if the process had ended: a number no process has
        with open(path, "rb") as f, open(path.replace(f"_{pid}.jrn", "_4194999.jrn"), "wb") as g:
            g.write(f.read())
    found = {str(p) for p, owner in scan_orphan_journals(tmp_cfg.journal_dir, instance_prefix=prefix) if owner == 4194999}
    assert found == {p.replace(f"_{pid}.jrn", "_4194999.jrn") for p in mine} and len(found) == 2
