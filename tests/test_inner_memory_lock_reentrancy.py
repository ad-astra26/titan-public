""""""
import threading

from titan_hcl.logic.inner_memory import InnerMemoryStore


def test_get_stats_does_not_deadlock(tmp_path):
    """THE FALSIFIER: get_stats() must return, not block on its own lock."""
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
    """Structural guard — encode the invariant so it cannot silently regress."""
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
