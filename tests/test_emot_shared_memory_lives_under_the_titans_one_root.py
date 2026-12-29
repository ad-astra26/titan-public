"""Emot shared memory lives under the Titan's ONE shared-memory root — resolved when it is used, never at import."""
from __future__ import annotations

import os

import pytest

from titan_hcl.logic import emot_bundle_protocol, emot_shm_protocol
from titan_hcl.logic.emot_bundle_protocol import BundleReader, BundleWriter
from titan_hcl.logic.emot_shm_protocol import ShmEmotReader, ShmEmotWriter


@pytest.fixture
def root() -> str:
    given = os.environ["TITAN_SHM_ROOT"]              # conftest: every test has shared memory of its own
    assert not given.startswith("/dev/shm/titan_T1")
    return given


def _a_state(writer: ShmEmotWriter) -> None:
    writer.write_state(dominant_idx=3, is_active=True, cgn_registered=True, V_beta=0.25, V_blended=0.5,
                       cluster_confidence=0.75, cluster_distance=0.125, total_updates=7,
                       cross_insights_sent=1, cross_insights_received=2)


def test_the_three_emot_paths_are_under_the_root_this_process_was_given(root):
    assert emot_shm_protocol._default_state_path() == os.path.join(root, "emot_state.bin")
    assert emot_shm_protocol._default_grounding_path() == os.path.join(root, "emot_grounding.bin")
    assert emot_bundle_protocol.default_bundle_path() == os.path.join(root, "emot_latent_bundle.bin")
    # …and an explicit id does not escape it either: the root is the Titan's, whatever it is called.
    assert emot_shm_protocol._default_state_path("SOMEONE") == os.path.join(root, "emot_state.bin")


def test_a_writer_built_with_no_path_writes_under_the_root_and_a_reader_built_the_same_way_reads_it(root):
    _a_state(ShmEmotWriter())
    assert os.path.getsize(os.path.join(root, "emot_state.bin")) == emot_shm_protocol.STATE_SIZE
    assert os.path.getsize(os.path.join(root, "emot_grounding.bin")) == emot_shm_protocol.GROUNDING_SIZE
    state = ShmEmotReader().read_state()
    assert state is not None and state["dominant_idx"] == 3 and state["total_updates"] == 7


def test_the_latent_bundle_is_written_under_the_root_and_read_back_from_it(root):
    writer = BundleWriter(titan_id="T_ROOT_TEST")
    writer.write(encoder_id=0)
    assert os.path.getsize(os.path.join(root, "emot_latent_bundle.bin")) == emot_bundle_protocol.BUNDLE_SIZE
    assert BundleReader().read() is not None


def test_nothing_is_decided_when_the_module_is_imported():
    """A path frozen at import is the address of whatever Titan the import happened next to."""
    for module, names in ((emot_shm_protocol, ("DEFAULT_STATE_PATH", "DEFAULT_GROUNDING_PATH")),
                          (emot_bundle_protocol, ("DEFAULT_BUNDLE_PATH",))):
        for name in names:
            assert not hasattr(module, name), f"{module.__name__}.{name} is a path computed at import"


def test_the_product_gives_the_emot_worker_no_path_of_its_own(tmp_path, monkeypatch):
    """The catalog the kernel's Python peers build (`scripts/titan_hcl.py`, `scripts/guardian_hcl.py`) hands the emot
    worker the Titan's id and nothing that says where shared memory is.
    """
    monkeypatch.setenv("TITAN_SHM_ROOT", str(tmp_path))
    from titan_hcl.bus import DivineBus
    from titan_hcl.module_catalog import build_catalog
    from titan_hcl.orchestrator import Orchestrator

    bus = DivineBus()
    orch = Orchestrator(bus, config={}, subscribe_guardian=False)
    build_catalog(bus, orch, titan_id="T_CATALOG_TEST")
    config = orch._modules["emot_cgn"].spec.config
    assert config["titan_id"] == "T_CATALOG_TEST"
    carrying_a_path = {k: v for k, v in config.items() if isinstance(v, str) and "/dev/shm" in v}
    assert not carrying_a_path, carrying_a_path


class _Queue:
    """The two ends of the worker's bus, as the worker uses them."""

    def __init__(self):
        import queue
        self._q = queue.Queue()

    def put(self, msg):
        self._q.put(msg)

    def put_nowait(self, msg):
        self._q.put_nowait(msg)

    def get(self, timeout=None):
        return self._q.get(timeout=timeout)

    def empty(self):
        return self._q.empty()


def test_the_worker_run_with_the_catalogs_own_config_publishes_its_three_files_under_the_root(root, tmp_path, titan_data_dir):
    """The whole path: the catalog the product builds → the config it gives the emot worker → the worker's entry
    function → three files on disk. They are under the root, and nowhere a path was built by hand.
    """
    import threading
    import time

    from titan_hcl.bus import DivineBus
    from titan_hcl.core.module_state import ModuleStateReader
    from titan_hcl.module_catalog import build_catalog
    from titan_hcl.modules.emot_cgn_worker import emot_cgn_worker_main
    from titan_hcl.orchestrator import Orchestrator

    bus = DivineBus()
    orch = Orchestrator(bus, config={}, subscribe_guardian=False)
    build_catalog(bus, orch, titan_id="T_WIRING_TEST")
    config = dict(orch._modules["emot_cgn"].spec.config,
                  emot_cgn_save_dir=str(tmp_path / "emot_cgn"),            # persistence is not this test's subject
                  inner_memory_db_path=str(tmp_path / "inner_memory.db"))

    recv, send = _Queue(), _Queue()
    worker = threading.Thread(target=emot_cgn_worker_main, args=(recv, send, "emot_cgn", config), daemon=True)
    worker.start()
    reader = ModuleStateReader(module_name="emot_cgn")
    seen, deadline = None, time.time() + 20.0
    while time.time() < deadline and seen != "booted":
        seen = getattr(reader.read(), "state", None)
        time.sleep(0.05)
    reader.close()
    recv.put({"type": "MODULE_SHUTDOWN", "src": "guardian", "dst": "emot_cgn", "ts": time.time(), "payload": {}})
    worker.join(timeout=15.0)
    assert seen == "booted", f"the worker never booted (last state read: {seen!r})"
    assert not worker.is_alive()

    assert sorted(f for f in os.listdir(root) if f.startswith("emot_")) == [
        "emot_grounding.bin", "emot_latent_bundle.bin", "emot_state.bin"]
