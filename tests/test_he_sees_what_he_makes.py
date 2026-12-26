"""What he makes must come before his eyes: the folder his works are copied to is the folder the media worker
looks into.
"""
import os
import queue
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _spec(monkeypatch, tmp_path):
    monkeypatch.setenv("TITAN_SHM_ROOT", str(tmp_path / "shm"))
    from titan_hcl.bus import DivineBus
    from titan_hcl.module_catalog import build_catalog
    from titan_hcl.orchestrator import Orchestrator
    bus = DivineBus()
    orch = Orchestrator(bus, config={}, subscribe_guardian=False)
    build_catalog(bus, orch, titan_id="T_CATALOG_TEST")
    return orch._modules["media"].spec


def test_a_picture_he_makes_reaches_his_mind(tmp_path, monkeypatch):
    """The product's own three parts: the helper that makes the picture, the catalog that names the folder, the
    worker that looks.
    """
    from titan_hcl import bus
    from titan_hcl.logic.agency.helpers.art_generate import ArtGenerateHelper
    spec = _spec(monkeypatch, tmp_path)
    inside = os.path.relpath(os.path.realpath(spec.config["queue_dir"]), ROOT)       # the same place in a project that is only this test's
    looked_at = tmp_path / "project" / inside
    (tmp_path / "project/data/media_queue").mkdir(parents=True)
    helper = ArtGenerateHelper(output_dir=str(tmp_path / "project/data/studio_exports"))
    import asyncio
    made = asyncio.run(helper.execute({"style": "flow_field"}))
    assert made["success"], made
    assert list((tmp_path / "project/data/media_queue").glob("*.*")), "his work was not copied"

    inbox, sent = queue.Queue(), queue.Queue()
    worker = threading.Thread(target=spec.entry_fn, args=(inbox, sent, "media", {**spec.config, "queue_dir": str(looked_at)}), daemon=True)
    worker.start()
    try:
        while True:
            message = sent.get(timeout=20)
            if message["type"] == bus.SENSE_VISUAL and message["dst"] == "mind":
                break
    except queue.Empty:
        pytest.fail(f"he never saw it; the worker looks into {inside}")
    finally:
        inbox.put({"type": bus.MODULE_SHUTDOWN, "src": "test", "dst": "media", "payload": {}})
        worker.join(10)
    assert len(message["payload"]["features"]) == 5 and message["payload"]["source"] == "self"


def test_a_folder_beside_his_project_is_not_made_but_reported(tmp_path):
    from titan_hcl.modules import media_worker
    wrong = tmp_path / "nowhere" / "media_queue"
    main = getattr(media_worker.media_worker_main, "__wrapped__", media_worker.media_worker_main)
    with pytest.raises(FileNotFoundError, match="there is no data folder"):
        main(queue.Queue(), queue.Queue(), "media", {"queue_dir": str(wrong)})
    assert not wrong.parent.exists()
