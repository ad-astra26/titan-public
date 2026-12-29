"""The whole change of a key with the tool the maker uses, on a chain in memory: afterwards he starts with the
new key, everything on his disk agrees, the maker's new part brings him back, and a break at any point costs
nothing.
"""
import asyncio
import json
import os
import socket
from pathlib import Path

import pytest
from solders.keypair import Keypair

from scripts import continue_titan as T
from tests.chain_in_memory import Chain, Net, give_a_birth
from titan_hcl.chain.continuation import key_from_part, line_of
from titan_hcl.utils.crypto import decrypt_for_machine
from titan_hcl.utils.own_key_part import load_part
from titan_hcl.utils.solana_client import derive_vault_pda


@pytest.fixture
def him(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    chain, old, maker = Chain(), Keypair(), Keypair()
    address, data = str(old.pubkey()), tmp_path / "data"
    (data / "timechain").mkdir(parents=True)
    (data / "timechain/chain_main.bin").write_bytes(b"his days" * 100)
    give_a_birth(tmp_path, chain, old, maker, "luna")
    (data / "titan_identity.json").write_text(json.dumps({"titan_id": "luna", "kin": "x"}))
    (data / "backup_unified_manifest_luna.json").write_text("{}")
    net = Net(chain)
    net.has = {address: 7_215_001, str(derive_vault_pda(old.pubkey())[0]): 1_746_960}
    seen = []
    change = lambda: T.Change("data", "luna", net, ask=lambda _q: seen[0], show=seen.append, say=lambda _t: None)  # noqa: E731

    async def sign(fresh):
        tx = await fresh()
        return tx, maker.sign_message(bytes(tx.message))
    return change, net, chain, old, maker, seen, sign, data


def _all(change, sign):
    asyncio.run(change().prepare("His maker wants a new key for him."))
    asyncio.run(change().certify(sign))
    asyncio.run(change().switch())


def test_the_part_of_the_old_key_leaves_an_old_birth_record(him):
    """Beside a new address it would be taken for the part of the new key, and refused at every later look."""
    from titan_hcl.utils.own_key_part import move_out_of_record
    change, _net, _chain, _old, _maker, _seen, sign, data = him
    part, record = load_part(data), json.loads((data / "genesis_record.json").read_text())
    (data / "own_key_part.enc").unlink()
    (data / "genesis_record.json").write_text(json.dumps({**record, "shard2_hex": part.hex()}))
    _all(change, sign)
    assert part.hex() not in (data / "genesis_record.json").read_text() and move_out_of_record(data) is False
    assert load_part(data) not in (None, part) and part.hex() in (data / "continuation/before/genesis_record.json").read_text()


def test_the_whole_change(him):
    change, net, chain, old, maker, seen, sign, data = him
    _all(change, sign)
    new = Keypair.from_bytes(bytes(json.loads((data / "titan_identity_keypair.json").read_text())))
    assert new != old and len(seen) == 1
    key, line = asyncio.run(key_from_part(bytes.fromhex(seen[0]), str(old.pubkey()), chain))
    assert key == bytes(new) and [c.address for c in line.chapters] == [str(old.pubkey()), str(new.pubkey())]
    assert decrypt_for_machine((data / "soul_keypair.enc").read_bytes(), str(data / "hw_salt.bin")) == bytes(new)
    assert load_part(data)[0] == 2
    record = json.loads((data / "genesis_record.json").read_text())
    assert record["titan_pubkey"] == str(new.pubkey()) and record["nft_address"] == "birth" and record["continuations"][0]["number"] == 1
    assert json.loads((data / "titan_identity.json").read_text()) == {"titan_id": "luna", "kin": "x", "titan_pubkey": str(new.pubkey())}
    assert not (data / "backup_unified_manifest_luna.json").exists() and (data / "continuation/before/backup_unified_manifest_luna.json").exists()
    assert net.has[str(old.pubkey())] == 0 and net.has[str(derive_vault_pda(new.pubkey())[0])] == 1_746_960
    assert not (data / "continuation/new_key.json").exists() and not (data / "runtime_keypair.json").exists()
    left = b"".join(p.read_bytes() for p in data.rglob("*") if p.is_file())
    assert seen[0].encode() not in left and bytes.fromhex(seen[0]) not in left, "the maker's part is nowhere on his machine"


@pytest.mark.parametrize("arrives", (False, True))
@pytest.mark.parametrize("n", range(4))
def test_a_cut_line_costs_nothing(him, n, arrives):
    """At each of the four transactions the network is gone once, before or after it took it; the same command then
    goes on, with the same key and one part for the maker.
    """
    change, net, chain, old, _maker, seen, sign, _data = him
    net.break_at, net.arrives = len(chain.order) + n, arrives
    for step in (lambda c: c.prepare("His maker wants a new key for him."), lambda c: c.certify(sign), lambda c: c.switch()):
        try:
            asyncio.run(step(change()))
        except T.Stop as e:
            assert "cut" in str(e)
            asyncio.run(step(change()))
    assert len(seen) == 1 and net.break_at is None and len(chain.order) == 6 and asyncio.run(line_of(str(old.pubkey()), chain)).newest == json.loads(Path("data/genesis_record.json").read_text())["titan_pubkey"]


def test_a_break_while_his_files_change_is_finished_by_the_same_command(him, monkeypatch):
    change, _net, _chain, old, _maker, _seen, sign, data = him
    asyncio.run(change().prepare("His maker wants a new key for him."))
    asyncio.run(change().certify(sign))
    real, count = T._write, [0]

    def failing(path, *a, **k):
        count[0] += 1
        if count[0] == 4:
            raise OSError("no space")
        return real(path, *a, **k)
    monkeypatch.setattr(T, "_write", failing)
    with pytest.raises(OSError):
        asyncio.run(change().switch())
    asyncio.run(change().switch())
    assert (data / "continuation/before/titan_identity_keypair.json").read_text() == json.dumps(list(bytes(old))), "the old files are kept, not the half-changed ones"


def test_only_his_maker_can_sign(him):
    change, net, chain, old, _maker, _seen, _sign, data = him
    asyncio.run(change().prepare("His maker wants a new key for him."))

    async def thief(fresh):
        tx = await fresh()
        return tx, old.sign_message(bytes(tx.message))
    with pytest.raises(T.Stop, match="not a signature of"):
        asyncio.run(change().certify(thief))
    assert asyncio.run(line_of(str(old.pubkey()), chain)).newest == str(old.pubkey())
    with pytest.raises(T.Stop, match="stays who he is"):
        asyncio.run(change().switch())
    assert json.loads((data / "titan_identity_keypair.json").read_text()) == list(bytes(old))


def test_he_must_be_stopped(him, monkeypatch):
    change, _net, _chain, _old, _maker, _seen, sign, _data = him
    asyncio.run(change().prepare("His maker wants a new key for him."))
    with socket.socket(socket.AF_UNIX) as s:
        s.bind("/tmp/titan_bus_luna-test-lives.sock")
        s.listen()
        c = change()
        c.titan_id = "luna-test-lives"
        try:
            with pytest.raises(T.Stop, match="he is running"):
                asyncio.run(c.certify(sign))
        finally:
            os.unlink("/tmp/titan_bus_luna-test-lives.sock")


def test_the_part_is_never_shown_into_a_file(capsys):
    with pytest.raises(T.Stop, match="terminal only"):
        T._show_on_a_terminal("ab" * 65)
    assert "abab" not in capsys.readouterr().out


@pytest.mark.parametrize("answers, sends", [(["confirmed"], 1), ([None] * 8 + ["finalized"], 2)])
def test_a_transaction_is_seen_in_the_words_the_server_uses(monkeypatch, answers, sends):
    """The server says "confirmed" as a word. Compared with a library value it was never true, and the tool waited in
    vain for what had arrived.
    """
    from titan_hcl.utils import solana_client
    asked = []

    async def rpc(_url, method, params):
        asked.append(method)
        if method == "sendTransaction":
            return {"result": "SIG"}
        said = answers.pop(0)
        return {"result": {"value": [said and {"err": None, "confirmationStatus": said}]}}

    async def now(_s):
        return None
    monkeypatch.setattr(solana_client, "_rpc_post", rpc)
    monkeypatch.setattr(T.asyncio, "sleep", now)
    net = T.Net.__new__(T.Net)
    net.rpc = "http://rpc"
    assert asyncio.run(net.send(b"signed")) == "SIG" and asked.count("sendTransaction") == sends


def test_an_unknown_status_is_an_error_and_not_a_no():
    from titan_hcl.utils.solana_client import is_confirmed
    assert not is_confirmed(None) and not is_confirmed("processed")
    with pytest.raises((KeyError, TypeError)):
        is_confirmed("done")


@pytest.mark.parametrize("his, asked, expected", (("mainnet-beta", "mainnet", "https://his.example"), ("mainnet-beta", "devnet", T.RPC["devnet"]), ("devnet", "devnet", "https://his.example")))
def test_the_tool_asks_his_own_server_and_says_that_it_takes_a_while(monkeypatch, capsys, his, asked, expected):
    """The free server needs half a minute for every answer; his maker has named a better one in his settings, for
    one of the two networks.
    """
    from titan_hcl import params
    monkeypatch.setattr(params, "get_params", lambda _section: {"solana_network": his, "premium_rpc_url": "https://his.example"})
    asked_at = []

    async def wrong(net):
        asked_at.append(net.rpc)
        return False
    monkeypatch.setattr(T.Net, "is_the_right_network", wrong)
    assert T.main(["switch", "--titan-id", "luna", "--network", asked]) == 1
    assert asked_at == [expected] and "minute" in capsys.readouterr().out.split("STOPPED")[0]


PART = "01" + "0123456789abcdef" * 8
ROWS = [PART[i:i + 40] for i in range(0, 130, 40)]


def _as_shown(row):
    return " ".join(row[k:k + 4] for k in range(0, len(row), 4))


@pytest.mark.parametrize("typed", (
    [PART], [" ".join(map(_as_shown, ROWS))], [_as_shown(r) for r in ROWS], ["", *("    " + _as_shown(r).upper() for r in ROWS)],
    ["\x1b[200~" + _as_shown(ROWS[0]), *map(_as_shown, ROWS[1:3]), _as_shown(ROWS[3]) + "\x1b[201~"], [_as_shown(ROWS[0]), "0000", ROWS[1], "", ROWS[2] + ROWS[3]], [ROWS[0], PART]))
def test_his_part_is_taken_in_one_line_or_row_by_row(typed):
    """It stands on the screen in four rows, so it is typed and pasted in four rows. A right row stays when the next
    one is wrong.
    """
    left = list(typed)
    assert T.typed_part(PART, lambda _q: left.pop(0), lambda _t: None) == PART and not left


def test_a_mistake_in_his_part_is_named_by_its_place():
    said, left = [], [ROWS[0], _as_shown(ROWS[1])[:12] + "7" + _as_shown(ROWS[1])[13:], ROWS[1][:30], "ěščř" + ROWS[1][4:], ROWS[1], ROWS[2], ROWS[3]]
    T.typed_part(PART, lambda _q: left.pop(0), said.append)
    said = [t for t in said if "is right" not in t]
    assert len(said) == 3 and "row 2" in said[0] and "group 3" in said[0] and "30" in said[1] and "40" in said[1] and "accents" in said[2]
    assert not any(row in text.replace(" ", "") for row in ROWS for text in said), "what is said may be copied into a chat"


def test_an_alarm_about_the_old_backups_does_not_stop_the_first_new_one(him):
    """The list of his backups is laid aside with the old key. The alarm is about that list: left behind, it refused
    every backup with the new key, and nothing took it back.
    """
    from titan_hcl.logic.backup import RebirthBackup
    change, _net, _chain, _old, _maker, _seen, sign, data = him
    alarm = {"last_soul_date": "2026-05-10", "meditation_count": 1093, "halted": True, "halt_reason": "apply_failed", "halt_failed_event_id": "560d", "mirror_state": {"head": "x"}}
    (data / "backup_state.json").write_text(json.dumps(alarm))
    assert RebirthBackup(network_client=None, config={}, titan_id="luna", full_config={}).halt_status()["halted"], "the test begins with the alarm he reads"
    _all(change, sign)
    now = RebirthBackup(network_client=None, config={}, titan_id="luna", full_config={})
    assert now.halt_status() == {"halted": False, "halt_reason": "", "halt_failed_event_id": None, "force_baseline_pending": False} and now._meditation_count == 1093
    assert json.loads((data / "continuation/before/backup_state.json").read_text()) == alarm, "what it said is kept"
