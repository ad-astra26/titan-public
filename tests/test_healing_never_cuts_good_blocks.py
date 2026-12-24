"""The TimeChain worker's own check reports a finding; it never rewrites or cuts his chain."""
import queue
import socket
import threading
import time as real_time

import pytest

from titan_hcl import bus, params
from titan_hcl.logic.timechain import FORK_DECLARATIVE, FORK_MAIN, BlockPayload, TimeChain
from titan_hcl.logic.timechain_integrity import ChainIntegrity
from titan_hcl.logic import worker_publisher_runner
from titan_hcl.modules import timechain_worker

NEUROMODS = {"DA": 0.5, "ACh": 0.5, "NE": 0.5, "5HT": 0.5, "GABA": 0.2, "endorphin": 0.3}


class Clock:
    """The real time, plus what the test has let pass."""

    def __init__(self):
        self.ahead = 0.0

    def time(self):
        return real_time.time() + self.ahead

    def __getattr__(self, name):
        return getattr(real_time, name)


class QuietBus(queue.Queue):
    """Nobody says anything for seven hours; then the worker is asked to stop."""

    def __init__(self, clock):
        super().__init__()
        self.clock, self.asked = clock, 0

    def get(self, block=True, timeout=None):
        self.asked += 1
        if self.asked == 1:
            self.clock.ahead = 7 * 3600.0
            raise queue.Empty
        return {"type": bus.MODULE_SHUTDOWN, "src": "test", "dst": "timechain", "payload": {}, "ts": self.clock.time()}


class BusyBus(QuietBus):
    """Somebody always says something: the worker never waits a moment. Seven hours pass meanwhile."""

    def get(self, block=True, timeout=None):
        self.asked += 1
        if self.asked == 1:
            self.clock.ahead = 7 * 3600.0
        kind = bus.EPOCH_TICK if self.asked < 6 else bus.MODULE_SHUTDOWN
        return {"type": kind, "src": "test", "dst": "timechain", "payload": {"epoch_id": self.asked}, "ts": self.clock.time()}


def _commit(chain, fork, number):
    payload = BlockPayload(thought_type="declarative", source="test", content={"word": f"word-{number}"},
                           significance=0.5, confidence=0.5, tags=[], db_ref=f"vocabulary:word-{number}")
    return chain.commit_block(fork_id=fork, epoch_id=number, payload=payload, pot_nonce=1, chi_spent=0.001,
                              neuromod_state=NEUROMODS)


def _alter_a_block(folder, name, height):
    """One letter inside a sealed block is another one now."""
    path = folder / f"chain_{name}.bin"
    content = path.read_bytes()
    word = f"vocabulary:word-{height}".encode()
    assert content.count(word) >= 1
    at = content.rindex(word)
    path.write_bytes(content[:at] + b"V" + content[at + 1:])


def _files(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.rglob("*.bin"))}


@pytest.fixture
def chain_with_an_interrupted_write(tmp_path, monkeypatch, titan_data_dir):
    """"""
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "data" / "timechain"
    chain = TimeChain(data_dir=str(folder), titan_id="T-CHAIN-TEST", auto_sidechain=False)
    chain.create_genesis({"titan_id": "T-CHAIN-TEST"})
    for fork in (FORK_MAIN, FORK_DECLARATIVE):
        for number in range(1, 6):
            whole = _commit(chain, fork, number)
        with open(chain._get_chain_file_path(fork), "ab") as f:
            f.write(whole.to_bytes()[:-20])
        for number in range(6, 11):
            _commit(chain, fork, number)
    return folder


@pytest.fixture
def told(monkeypatch):
    """What reaches the Maker's Telegram."""
    texts = []
    monkeypatch.setenv("TITAN_TELEGRAM_BOT_TOKEN", "test")
    monkeypatch.setenv("TITAN_TELEGRAM_CHAT_ID", "test")
    from titan_hcl.utils import maker_alert, telegram_send
    monkeypatch.setattr(telegram_send, "send_telegram", lambda token, chat, text, **kw: texts.append(text) or True)
    maker_alert.reset_rate_limit()
    yield texts
    maker_alert.reset_rate_limit()


def _run_the_worker_past_its_check(monkeypatch, bus_of=QuietBus):
    clock, sent = Clock(), queue.Queue()
    # The whole worker, but the API it asks for his balance is a port of this test where nobody answers.
    settings, nobody = params.get_params, socket.socket()
    nobody.bind(("127.0.0.1", 0))
    monkeypatch.setattr(params, "get_params", lambda section: (
        {**settings("api"), "port": nobody.getsockname()[1]} if section == "api" else settings(section)))
    monkeypatch.setattr(timechain_worker, "time", clock)
    # Its publisher thread has no end of its own: it would go on into the tests that come after.
    monkeypatch.setattr(worker_publisher_runner, "run_worker_publisher", lambda **_: None)
    worker = threading.Thread(target=timechain_worker.timechain_worker_main,
                              args=(bus_of(clock), sent, "timechain", {}), daemon=True)
    worker.start()
    worker.join(60)
    nobody.close()
    assert not worker.is_alive(), "the worker did not stop"
    assert clock.ahead, "the worker never asked for a message"
    return [sent.get_nowait() for _ in range(sent.qsize())]


def test_the_six_hour_check_leaves_every_byte_and_tells_the_maker(
        chain_with_an_interrupted_write, told, monkeypatch):
    for name in ("main", "declarative"):
        _alter_a_block(chain_with_an_interrupted_write, name, 9)
    before = _files(chain_with_an_interrupted_write)
    _run_the_worker_past_its_check(monkeypatch)
    after = _files(chain_with_an_interrupted_write)
    for name, content in before.items():
        assert after[name].startswith(content), f"{name}: {len(content)} bytes before, {len(after[name])} after"
    for _ in range(50):
        if told:
            break
        real_time.sleep(0.05)
    assert len(told) == 1, told
    assert "main" in told[0] and "declarative" in told[0], told[0]
    assert "nothing was changed" in told[0].lower(), told[0]


def test_the_six_hour_check_does_not_wait_for_a_quiet_moment(chain_with_an_interrupted_write, told, monkeypatch):
    """"""
    _alter_a_block(chain_with_an_interrupted_write, "main", 9)
    sent = _run_the_worker_past_its_check(monkeypatch, BusyBus)
    for _ in range(50):
        if told:
            break
        real_time.sleep(0.05)
    assert len(told) == 1 and "main" in told[0], told
    assert len([m for m in sent if m["type"] == bus.TIMECHAIN_CHECKPOINT]) == 1, "the hourly checkpoint"


def test_a_check_that_found_nothing_says_that_it_ran(chain_with_an_interrupted_write, told, monkeypatch, caplog):
    with caplog.at_level("INFO", logger="TimeChainWorker"):
        _run_the_worker_past_its_check(monkeypatch, BusyBus)
    ran = [r.getMessage() for r in caplog.records if "six-hour check" in r.getMessage()]
    assert len(ran) == 1 and "healthy" in ran[0], ran
    assert told == []


def test_rewriting_a_chain_needs_a_person_who_asks_for_it(chain_with_an_interrupted_write):
    before = _files(chain_with_an_interrupted_write)
    integrity = ChainIntegrity(data_dir=str(chain_with_an_interrupted_write), titan_id="T-CHAIN-TEST")
    with pytest.raises(PermissionError):
        integrity.heal()
    assert _files(chain_with_an_interrupted_write) == before


# ── A write that was interrupted is no damage: whoever walks a chain finds the blocks behind it ──

def _at(folder, height):
    """Where the main chain's block of this height begins, as the index says."""
    import sqlite3
    with sqlite3.connect(folder / "index.db") as db:
        return db.execute("SELECT file_offset FROM block_index WHERE fork_id=0 AND block_height=?", (height,)).fetchone()[0]


def _open(folder):
    return TimeChain(data_dir=str(folder), titan_id="T-CHAIN-TEST", auto_sidechain=False)


def test_an_interrupted_write_is_named_and_is_no_damage(chain_with_an_interrupted_write):
    integrity = ChainIntegrity(data_dir=str(chain_with_an_interrupted_write), titan_id="T-CHAIN-TEST")
    report = integrity.scan_fork(FORK_MAIN)
    assert report.valid, report.detail
    assert (report.total_blocks, report.corruption_type) == (11, "interrupted_write"), report
    assert _open(chain_with_an_interrupted_write).verify_fork(FORK_MAIN) == (True, "Fork 0 valid (11 blocks)")


def test_the_worker_has_nothing_to_tell_when_only_a_write_was_interrupted(
        chain_with_an_interrupted_write, told, monkeypatch):
    _run_the_worker_past_its_check(monkeypatch)
    real_time.sleep(0.3)
    assert told == []


def test_an_altered_block_behind_an_interrupted_write_is_still_found(chain_with_an_interrupted_write):
    _alter_a_block(chain_with_an_interrupted_write, "main", 9)
    integrity = ChainIntegrity(data_dir=str(chain_with_an_interrupted_write), titan_id="T-CHAIN-TEST")
    report = integrity.scan_fork(FORK_MAIN)
    assert (report.valid, report.corruption_type, report.corruption_height) == (False, "payload_tamper", 9), report
    assert report.salvageable_after == 1
    valid, why = _open(chain_with_an_interrupted_write).verify_fork(FORK_MAIN)
    assert not valid and "height 9" in why


def test_a_block_whose_length_was_altered_hides_nothing_behind_it(chain_with_an_interrupted_write):
    """The length of block 8 now says a gigabyte: that block is damaged, the two after it are not."""
    path = chain_with_an_interrupted_write / "chain_main.bin"
    at = _at(chain_with_an_interrupted_write, 8) + 128
    content = path.read_bytes()
    path.write_bytes(content[:at] + b"\x40" + content[at + 1:])
    report = ChainIntegrity(data_dir=str(chain_with_an_interrupted_write),
                            titan_id="T-CHAIN-TEST").scan_fork(FORK_MAIN)
    assert (report.valid, report.corruption_height, report.salvageable_after) == (False, 8, 2), report


def test_a_chain_that_lost_its_end_is_not_called_an_interrupted_write(chain_with_an_interrupted_write):
    path = chain_with_an_interrupted_write / "chain_main.bin"
    path.write_bytes(path.read_bytes()[:-20])
    report = ChainIntegrity(data_dir=str(chain_with_an_interrupted_write),
                            titan_id="T-CHAIN-TEST").scan_fork(FORK_MAIN)
    assert (report.valid, report.corruption_type, report.corruption_height) == (False, "truncated", 10), report


@pytest.mark.parametrize("cut", [20, 200, 330])
def test_he_goes_on_at_the_right_height_after_being_stopped_in_the_middle_of_a_write(
        chain_with_an_interrupted_write, cut):
    folder = chain_with_an_interrupted_write
    path = folder / "chain_main.bin"
    at = _at(folder, 10)
    whole = path.read_bytes()[at:]
    with open(path, "ab") as f:          # block 11 was being written and he was stopped
        f.write(whole[:len(whole) - cut] if cut < len(whole) else whole[:10])
    again = _open(folder)
    assert again.get_fork_tip(FORK_MAIN)[0] == 10
    block = _commit(again, FORK_MAIN, 11)
    assert block.header.block_height == 11
    assert again.verify_fork(FORK_MAIN) == (True, "Fork 0 valid (12 blocks)")


def test_two_interrupted_writes_in_a_row_are_both_stepped_over(chain_with_an_interrupted_write):
    folder = chain_with_an_interrupted_write
    path = folder / "chain_main.bin"
    whole = path.read_bytes()[_at(folder, 10):]
    with open(path, "ab") as f:
        for _ in range(2):  # each time block 11 follows block 10, and each time he is stopped
            f.write(_as_block_11(whole)[:-20])
    chain = _open(folder)
    _commit(chain, FORK_MAIN, 11)
    _commit(chain, FORK_MAIN, 12)
    assert _open(folder).verify_fork(FORK_MAIN) == (True, "Fork 0 valid (13 blocks)")


def _as_block_11(block_10):
    import hashlib
    from titan_hcl.logic.timechain import Block
    block = Block.from_bytes(block_10)
    block.header.block_height, block.header.prev_hash = 11, hashlib.sha256(block_10[:128]).digest()
    return block.to_bytes()


def test_a_new_index_knows_the_blocks_behind_an_interrupted_write(chain_with_an_interrupted_write):
    chain = _open(chain_with_an_interrupted_write)
    before = [chain.get_block(FORK_MAIN, h).block_hash for h in range(11)]
    chain.rebuild_index()
    after = [b and b.block_hash for b in (chain.get_block(FORK_MAIN, h) for h in range(11))]
    assert after == before and chain.get_fork_tip(FORK_MAIN)[0] == 10


def test_a_reader_of_the_chain_sees_the_blocks_behind_an_interrupted_write(chain_with_an_interrupted_write):
    from titan_hcl.synthesis.chain_reader import iter_block_contents
    heights = [h for h, *_ in iter_block_contents(chain_with_an_interrupted_write / "chain_main.bin")]
    assert heights == list(range(11))


def test_a_repair_by_hand_keeps_what_an_interrupted_write_stands_before(chain_with_an_interrupted_write):
    """Block 9 is altered: the repair may replace what comes from there on, never blocks 6 to 8."""
    chain = _open(chain_with_an_interrupted_write)
    good = [chain.get_block(FORK_MAIN, h).block_hash for h in range(9)]
    _alter_a_block(chain_with_an_interrupted_write, "main", 9)
    ChainIntegrity(data_dir=str(chain_with_an_interrupted_write),
                   titan_id="T-CHAIN-TEST").heal(a_person_asked=True)
    again = _open(chain_with_an_interrupted_write)
    assert [again.get_block(FORK_MAIN, h).block_hash for h in range(9)] == good
