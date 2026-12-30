"""A stop never leaves a half-written block, and his chain is closed at every end, also when a signal alone ends
it.
"""
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

from tests.test_every_module_saves_on_its_way_out import _end_by_signal
from titan_hcl.logic.timechain import TimeChain, walk_chain_file

REPO = Path(__file__).resolve().parents[1]

WRITER = textwrap.dedent("""
    import os, signal, sys
    from titan_hcl.core import worker_shutdown
    from titan_hcl.logic.timechain import BlockPayload, TimeChain
    chain = TimeChain(sys.argv[1], titan_id="ENDS")
    chain.create_genesis({"titan_id": "ENDS"}) if not chain.has_genesis else None
    def write(n):
        return chain.commit_block(fork_id=chain.resolve_fork_id("episodic"), epoch_id=n, pot_nonce=1, chi_spent=0.0, neuromod_state={},
                                  payload=BlockPayload(thought_type="episodic", source="test", content={"n": n}))
    write(1)
    to_index = chain._index_and_update_tip
    def the_signal_comes_here(*a):
        os.kill(os.getpid(), signal.SIGTERM)
        to_index(*a)
    worker_shutdown.install_worker_sigterm_handler()
    chain._index_and_update_tip = the_signal_comes_here
    try:
        write(2)
        print("not stopped")
    except worker_shutdown.StopRequested:
        chain._index_and_update_tip = to_index
        write(3)                                    # what a save at the end may do
        print("stopped")
""")


def _in_the_file(data: Path, name: str) -> list[int]:
    return [p.header.block_height for p in walk_chain_file(data / f"chain_{name}.bin") if p.kind == "block"]


def _in_the_index(data: Path, name: str) -> list[int]:
    fork = TimeChain(str(data), titan_id="ENDS").resolve_fork_id(name)
    with sqlite3.connect(f"file:{data / 'index.db'}?mode=ro", uri=True) as c:
        return [h for (h,) in c.execute("SELECT block_height FROM block_index WHERE fork_id=? ORDER BY block_height", (fork,))]


def test_a_stop_waits_until_a_started_block_is_in_the_index_too(tmp_path):
    done = subprocess.run([sys.executable, "-c", WRITER, str(tmp_path)], cwd=REPO, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"})
    assert done.stdout.strip() == "stopped", done.stdout + done.stderr[-1500:]
    written = _in_the_file(tmp_path, "episodic")
    assert written == sorted(set(written)) and len(written) == 3, written
    assert _in_the_index(tmp_path, "episodic") == written
    assert TimeChain(str(tmp_path), titan_id="ENDS").verify_all()[0]


def _closing_blocks(data: Path) -> list[dict]:
    chain = TimeChain(str(data), titan_id="ENDS")
    ok, said = chain.verify_all()
    assert ok, said
    blocks = [chain._read_block_at_offset(0, p.offset) for p in walk_chain_file(data / "chain_main.bin") if p.kind == "block"]
    return [b.payload.content for b in blocks if b.payload.content.get("sealed_by") == "shutdown"]


def test_his_chain_is_closed_when_a_signal_ends_it(tmp_path):
    epoch = {"type": "EPOCH_TICK", "src": "spirit", "dst": "all", "payload": {"epoch_id": 4711}}
    words = _end_by_signal(tmp_path, "timechain", "timechain_worker", [], [epoch])
    closing = _closing_blocks(tmp_path / "data/timechain")
    assert len(closing) == 1, words[-2500:]


def test_a_chain_that_never_heard_of_his_time_is_not_closed_with_a_made_up_one(tmp_path):
    _end_by_signal(tmp_path, "timechain", "timechain_worker", [])
    assert _closing_blocks(tmp_path / "data/timechain") == []
