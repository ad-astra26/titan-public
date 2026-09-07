""""""
from __future__ import annotations

import asyncio

import pytest

from titan_hcl.utils import solana_client as sc

MEMO_PID = sc.MEMO_PROGRAM_ID

REAL_SIG = ("663qBUdiJE66oqQDgfRnVubBhWWTXxVQdNQ5p7socwvDnPrps2hZxbCmubxaD8"
            "SJLkzTZFdzoaAmjzMyofwKNxxv")
REAL_MEMO = ("v=2;event_id=560d18cfb8634f5180cb12e635cdbe21;"
             "root=f518812982628dd71c9f30aca14e2c2a;prev=genesis")


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


# ── the fetcher must not collapse "not found" into "no memo" ───────────────

def test_a_transaction_the_node_cannot_serve_RAISES(monkeypatch):
    """`result: null` means the node does not have this transaction — pruned ledger, lagging replica, rate-limited.
    It does NOT mean the transaction carries no memo, and the function's own docstring already promises it 'raises
    only on transport / RPC error'.
    """
    async def fake_post(url, method, params):
        return {"result": None}

    monkeypatch.setattr(sc, "_rpc_post", fake_post)
    with pytest.raises(RuntimeError, match="not available|not found"):
        _run(sc.get_memo_for_tx("SIG", rpc_url="http://x"))


def test_a_fetched_transaction_with_no_memo_still_returns_None(monkeypatch):
    """The contract the resurrection walk depends on must NOT change: a transaction that really was read and really
    has no memo is None, so the walk skips it.
    """
    async def fake_post(url, method, params):
        return {"result": {"transaction": {"message": {"instructions": [
            {"program": "system", "programId": "11111111111111111111111111111111"},
        ]}}, "meta": {"logMessages": []}}}

    monkeypatch.setattr(sc, "_rpc_post", fake_post)
    assert _run(sc.get_memo_for_tx("SIG", rpc_url="http://x")) is None


def test_a_real_memo_is_still_returned_intact(monkeypatch):
    async def fake_post(url, method, params):
        return {"result": {"transaction": {"message": {"instructions": [
            {"program": "spl-memo", "programId": MEMO_PID, "parsed": REAL_MEMO},
        ]}}}}

    monkeypatch.setattr(sc, "_rpc_post", fake_post)
    assert _run(sc.get_memo_for_tx(REAL_SIG, rpc_url="http://x")) == REAL_MEMO


# ── the verifier must not call an unread proof a wrong proof ───────────────

def _event():
    return {"event_id": "560d18cfb8634f5180cb12e635cdbe21",
            "zk_commit_tx": REAL_SIG}


def _verify(memo_value):
    from titan_hcl.logic.backup_restore import verify_event_zk_commit

    async def _fetch(_sig):
        return memo_value

    return _run(verify_event_zk_commit(
        _event(),
        "f518812982628dd71c9f30aca14e2c2a",
        _fetch,
        None,
    ))


@pytest.mark.parametrize("absent", [None, "", "   "])
def test_an_absent_memo_halts_as_DISCONNECT_never_as_MISMATCH(absent):
    """THE claim. Nothing was read, so nothing can be said about the proof."""
    with pytest.raises(RuntimeError) as ei:
        _verify(absent)
    from titan_hcl.logic.backup_restore import (
        HALT_ZK_DISCONNECT, HALT_ZK_MEMO_MISMATCH)
    assert HALT_ZK_DISCONNECT in str(ei.value)
    assert HALT_ZK_MEMO_MISMATCH not in str(ei.value), (
        "an unread memo was reported as a CORRUPT one — this is the defect "
        "that halted T1's backups for 79 days")


def test_a_memo_that_was_read_and_disagrees_is_STILL_a_mismatch():
    """The negative control: the fix must not make the verifier permissive. A memo that really was read and really
    does not parse is a genuine content failure and must still halt.
    """
    with pytest.raises(ValueError) as ei:
        _verify("this is definitely not a titan zk memo")
    from titan_hcl.logic.backup_restore import HALT_ZK_MEMO_MISMATCH
    assert HALT_ZK_MEMO_MISMATCH in str(ei.value)


def test_the_real_2026_05_29_memo_verifies_cleanly():
    """Regression anchor, offline. The memo the halt called unparseable is parsed here from its recorded on-chain
    bytes — if this ever goes red, the parser has regressed, not the chain.
    """
    _verify(REAL_MEMO)      # must not raise
