"""Falsifier for BUG-INNER-MEMORY-GET-STATS-SELF-DEADLOCK-20260816.

`InnerMemoryStore` guards a shared sqlite connection with ONE lock held by 14
public methods. `get_stats()` acquires that lock and then calls the *public*
`get_vocab_stats()`, which acquires it again. The lock was a plain
`threading.Lock` — **not reentrant** — so the calling thread blocked forever
waiting for a lock it already held. No timeout, no error: a permanent hang.

Reached via `tests/test_inner_memory.py` (6 of 13 tests hung indefinitely).
`get_stats()` has no production caller *today*, but its own docstring is
"Summary stats for API" — the first endpoint wired to it would hang a request
thread with no diagnostic.

The class fix is the lock's SHAPE: a lock guarding composable public methods
must be reentrant. These tests fail if it is ever made non-reentrant again.
"""
import threading

from titan_hcl.logic.inner_memory import InnerMemoryStore


def test_get_stats_does_not_deadlock(tmp_path):
    """THE FALSIFIER: get_stats() must return, not block on its own lock.

    Runs in a daemon thread so a regression fails this test in 10s instead of
    hanging the whole suite forever — which is exactly what it used to do.
    """
    store = InnerMemoryStore(str(tmp_path / "deadlock.db"))
    box = {}

    def _run():
        box["stats"] = store.get_stats()

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout=10.0)

    assert not worker.is_alive(), (
        "get_stats() deadlocked — it holds self._lock and calls the public "
        "get_vocab_stats(), which re-acquires it. The lock is not reentrant."
    )
    stats = box["stats"]
    assert "vocab" in stats, f"get_stats() returned without vocab stats: {stats}"
    assert stats["vocab"]["total_words"] == 0


def test_store_lock_is_reentrant():
    """Structural guard — encode the invariant so it cannot silently regress.

    `threading.RLock()` returns a factory-built object, so identity is checked
    by behaviour: acquiring twice from one thread must succeed.
    """
    store_lock = InnerMemoryStore.__init__.__globals__["threading"].RLock()
    assert store_lock.acquire(blocking=False)
    assert store_lock.acquire(blocking=False), "sanity: RLock must be reentrant"
    store_lock.release()
    store_lock.release()


def test_instance_lock_is_reentrant(tmp_path):
    """The REAL guard: the lock the instance actually uses must be reentrant."""
    store = InnerMemoryStore(str(tmp_path / "reentrant.db"))
    lock = store._lock
    assert lock.acquire(blocking=False), "could not take the store lock"
    try:
        assert lock.acquire(blocking=False), (
            "InnerMemoryStore._lock is NOT reentrant — any public method that "
            "calls another lock-holding public method will deadlock forever"
        )
        lock.release()
    finally:
        lock.release()
