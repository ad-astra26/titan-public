"""Tests for ModuleSpec.broadcast_topics — per-worker broadcast filter."""
from titan_hcl.guardian_hcl import ModuleSpec


def test_broadcast_topics_default_empty():
    """Default ModuleSpec has empty broadcast_topics — legacy subscribe-all."""
    def noop(*args, **kwargs): pass
    spec = ModuleSpec(name="test", entry_fn=noop)
    assert spec.broadcast_topics == []


def test_broadcast_topics_explicit_list():
    """Explicit list passes through unchanged."""
    def noop(*args, **kwargs): pass
    spec = ModuleSpec(
        name="test",
        entry_fn=noop,
        broadcast_topics=["MEDITATION_COMPLETE", "BACKUP_TRIGGER_MANUAL"],
    )
    assert spec.broadcast_topics == ["MEDITATION_COMPLETE", "BACKUP_TRIGGER_MANUAL"]


def test_broadcast_topics_independent_per_spec():
    """Default factory must yield distinct lists per ModuleSpec instance."""
    def noop(*args, **kwargs): pass
    a = ModuleSpec(name="a", entry_fn=noop)
    b = ModuleSpec(name="b", entry_fn=noop)
    a.broadcast_topics.append("X")
    assert b.broadcast_topics == []  # b should not pick up a's mutation


def test_module_wrapper_signature_accepts_topics():
    """_module_wrapper takes broadcast_topics as 7th positional arg."""
    import inspect
    from titan_hcl.guardian_hcl import _module_wrapper
    sig = inspect.signature(_module_wrapper)
    params = list(sig.parameters.keys())
    assert "broadcast_topics" in params, f"broadcast_topics missing from: {params}"


def test_setup_worker_bus_accepts_topics_kwarg():
    """setup_worker_bus accepts topics= keyword (kw-only after env=)."""
    import inspect
    from titan_hcl.core.worker_bus_bootstrap import setup_worker_bus
    sig = inspect.signature(setup_worker_bus)
    assert "topics" in sig.parameters, f"topics missing from: {list(sig.parameters)}"
    assert sig.parameters["topics"].kind == inspect.Parameter.KEYWORD_ONLY


def test_without_the_bus_socket_there_is_no_silent_fallback_to_queues(tmp_path):
    """That silent fallback caused split-brain: a worker talking to queues nobody served while the kernel's broker
    carried the real bus. Now a worker that cannot reach the broker refuses to start — and says which of the three
    settings is missing, whatever topics it asked for.
    """
    import multiprocessing
    import pytest
    from titan_hcl.core.worker_bus_bootstrap import (
        ENV_BUS_KEYPAIR_PATH, ENV_BUS_SOCKET_PATH, ENV_BUS_TITAN_ID, setup_worker_bus)
    rq, sq = multiprocessing.Queue(), multiprocessing.Queue()
    with pytest.raises(RuntimeError) as none_set:
        setup_worker_bus("test_worker", rq, sq, env={}, topics=["FOO", "BAR"])
    for name in (ENV_BUS_SOCKET_PATH, ENV_BUS_TITAN_ID, ENV_BUS_KEYPAIR_PATH):
        assert name in str(none_set.value)

    with pytest.raises(RuntimeError) as one_missing:
        setup_worker_bus("test_worker", rq, sq, topics=["FOO"],
                         env={ENV_BUS_SOCKET_PATH: str(tmp_path / "bus.sock"), ENV_BUS_TITAN_ID: "T9"})
    assert ENV_BUS_KEYPAIR_PATH in str(one_missing.value)
    assert ENV_BUS_SOCKET_PATH not in str(one_missing.value).split("missing:")[1]

    # All three set, but no readable identity keypair there: still a refusal, never queues.
    with pytest.raises(RuntimeError, match="identity"):
        setup_worker_bus("test_worker", rq, sq, topics=["FOO"],
                         env={ENV_BUS_SOCKET_PATH: str(tmp_path / "bus.sock"), ENV_BUS_TITAN_ID: "T9",
                              ENV_BUS_KEYPAIR_PATH: str(tmp_path / "no_such_keypair.json")})
