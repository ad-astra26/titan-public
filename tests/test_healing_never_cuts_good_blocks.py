"""The TimeChain worker's own check reports a finding; it never rewrites or cuts his chain."""
import queue
import socket
import threading
import time as real_time

import pytest

from titan_hcl import bus, params
from titan_hcl.logic.timechain import FORK_DECLARATIVE, FORK_MAIN, BlockPayload, TimeChain
from titan_hcl.logic.timechain_integrity import ChainIntegrity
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


def _commit(chain, fork, number):
    payload = BlockPayload(thought_type="declarative", source="test", content={"word": f"word-{number}"},
                           significance=0.5, confidence=0.5, tags=[], db_ref=f"vocabulary:word-{number}")
    return chain.commit_block(fork_id=fork, epoch_id=number, payload=payload, pot_nonce=1, chi_spent=0.001,
                              neuromod_state=NEUROMODS)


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


def _run_the_worker_past_its_check(monkeypatch):
    clock, sent = Clock(), queue.Queue()
    # The whole worker, but the API it asks for his balance is a port of this test where nobody answers.
    settings, nobody = params.get_params, socket.socket()
    nobody.bind(("127.0.0.1", 0))
    monkeypatch.setattr(params, "get_params", lambda section: (
        {**settings("api"), "port": nobody.getsockname()[1]} if section == "api" else settings(section)))
    monkeypatch.setattr(timechain_worker, "time", clock)
    worker = threading.Thread(target=timechain_worker.timechain_worker_main,
                              args=(QuietBus(clock), sent, "timechain", {}), daemon=True)
    worker.start()
    worker.join(60)
    nobody.close()
    assert not worker.is_alive(), "the worker did not stop"
    assert clock.ahead, "the worker never came to its quiet branch"


def test_the_six_hour_check_leaves_every_byte_and_tells_the_maker(
        chain_with_an_interrupted_write, told, monkeypatch):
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


def test_rewriting_a_chain_needs_a_person_who_asks_for_it(chain_with_an_interrupted_write):
    before = _files(chain_with_an_interrupted_write)
    integrity = ChainIntegrity(data_dir=str(chain_with_an_interrupted_write), titan_id="T-CHAIN-TEST")
    with pytest.raises(PermissionError):
        integrity.heal()
    assert _files(chain_with_an_interrupted_write) == before
