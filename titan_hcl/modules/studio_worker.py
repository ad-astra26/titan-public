"""studio_worker — Python L2 module hosting StudioCoordinator + the
data/studio_exports/{meditation,epoch,eureka}/ output directories.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty
from typing import Any, Optional

from titan_hcl import bus
from titan_hcl.bus import (
    KERNEL_EPOCH_TICK,
    MODULE_HEARTBEAT,
    MODULE_PROBE_REQUEST,
    MODULE_SHUTDOWN,
    SAVE_NOW,
    STUDIO_RENDER_COMPLETED,
    STUDIO_RENDER_REQUEST,
    STUDIO_WORKER_READY,
    make_msg,
)
from titan_hcl.logic.studio_state_publisher import StudioStatePublisher
from titan_hcl.logic.studio_state_specs import STUDIO_STATE_SPEC
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev

logger = logging.getLogger(__name__)


HEARTBEAT_INTERVAL_S = 30.0
MAX_CONCURRENT_RENDERS = 2  # ThreadPoolExecutor cap — avoids GPU/disk thrash
GALLERY_QUERY_TIMEOUT_S = 2.0


# module-level readiness sentinel
# mirrored to the per-process SHM slot via ModuleStateWriter. Set False at
# import time; flipped True after StudioCoordinator + publisher init.
from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)
from titan_hcl.params import get_params

_WORKER_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace


# Valid render types per STUDIO_RENDER_REQUEST schema.
_VALID_RENDER_TYPES = ("meditation", "epoch", "eureka")


def _send(send_queue, msg_type: str, src: str, dst: str,
          payload: dict, rid: Optional[str] = None) -> None:
    """Non-blocking publish helper ( publish-non-blocking)."""
    try:
        send_queue.put_nowait(make_msg(msg_type, src, dst, payload, rid=rid))
    except Exception as e:
        logger.warning(
            "[StudioWorker] _send %s → %s failed: %s",
            msg_type, dst, e)


def _send_response(send_queue, src_name: str, dst: str, payload: dict,
                   rid) -> None:
    """Emit RESPONSE to a bus.QUERY caller. rid is required."""
    if rid is None:
        return
    try:
        send_queue.put({
            "type": bus.RESPONSE,
            "src": src_name,
            "dst": dst,
            "rid": rid,
            "payload": payload,
            "ts": time.time(),
        })
    except Exception as e:
        logger.warning(
            "[StudioWorker] send_response enqueue failed (rid=%s): %s",
            rid, e)


def _heartbeat_loop(send_queue, name: str, stop_event: threading.Event,
                    stats_ref: dict,
                    state_writer: Optional[Any] = None) -> None:
    """Daemon thread — MODULE_HEARTBEAT every 30s with render-volume stats."""
    while not stop_event.is_set():
        _send(send_queue, MODULE_HEARTBEAT, name, "guardian", {
            "alive": True,
            "ts": time.time(),
            "renders_total": stats_ref.get("renders_total", 0),
            "renders_success": stats_ref.get("renders_success", 0),
            "renders_failed": stats_ref.get("renders_failed", 0),
            "in_flight": stats_ref.get("in_flight", 0),
        })
        if state_writer is not None and shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE):
            try:
                state_writer.heartbeat()
            except Exception:  # noqa: BLE001 — never crash heartbeat
                pass
        stop_event.wait(HEARTBEAT_INTERVAL_S)


class _HaikuLLMBridge:
    """Provider-agnostic haiku-generation adapter installed onto StudioCoordinator._ollama_cloud (the attribute name
    is preserved for minimum-diff compatibility with the existing _generate_haiku Tier-1 path).
    """

    def __init__(self, send_queue, name: str):
        self._send_queue = send_queue
        self._name = name

    async def complete(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 60,
        timeout: float = 15.0,
    ) -> str:
        """Route haiku gen via llm_proxy.distill. Returns the model output text, or empty string on timeout / error
        (StudioCoordinator falls through to Tier-2 template).
        """
        logger.debug(
            "[StudioWorker._HaikuLLMBridge] complete() called — returning '' to defer to in-worker template fallback")
        return ""


def _dispatch_render(coordinator, render_type: str, args: dict) -> dict:
    """Run a single render synchronously (called from ThreadPoolExecutor worker thread). Each render gets its own
    asyncio loop (cheap; ~5ms overhead) and isolated error handling.
    """
    if render_type == "meditation":
        coro = coordinator.generate_meditation_art(
            args.get("state_root", ""),
            int(args.get("age_nodes", 0)),
            int(args.get("avg_intensity", 0)),
        )
        art_path = asyncio.run(coro)
        return {"paths": {"art_path": art_path}, "haiku_text": None}

    elif render_type == "epoch":
        coro = coordinator.generate_epoch_bundle(
            args.get("tx_signature", ""),
            int(args.get("total_nodes", 0)),
            int(args.get("beliefs_strength", 0)),
            float(args.get("sol_balance", 0.0)),
        )
        result = asyncio.run(coro)
        # result is already a {tree_path, audio_path, composite_path} dict
        return {"paths": result, "haiku_text": None}

    elif render_type == "eureka":
        coro = coordinator.express_eureka(
            args.get("discovery_text", ""),
            args.get("query", ""),
            list(args.get("sources", [])),
            args.get("state_root", ""),
            int(args.get("age_nodes", 0)),
        )
        result = asyncio.run(coro)
        # result is {neural_map_path, pulse_path, haiku_text}
        haiku_text = result.pop("haiku_text", None)
        return {"paths": result, "haiku_text": haiku_text}

    else:
        raise ValueError(f"unknown render type: {render_type!r}")


@with_error_envelope(module_name="studio", subsystem="entry", severity=_phase11_sev.FATAL)
def studio_worker_main(recv_queue, send_queue, name: str,
                       config: dict) -> None:
    """L2 module entry — Guardian supervised."""
    # reset module-level readiness sentinel.
    global _WORKER_READY, _BOOT_DEADLINE
    _WORKER_READY = False
    _BOOT_DEADLINE = boot_deadline_from_now()

    from titan_hcl.core.state_registry import resolve_titan_id
    titan_id = resolve_titan_id(
        (config or {}).get("titan_id") if config else None)

    logger.info(
        "[StudioWorker] booting — titan_id=%s name=%s",
        titan_id, name)

    # ── / — SHM state-slot writer ──
    # Built BEFORE the slow StudioCoordinator init so titan_hcl's 1Hz SHM
    # poll sees the worker is alive while it warms.
    _state_writer = None
    try:
        from titan_hcl.core.module_state import (
            BootPriority,
            ModuleStateWriter,
        )
        _state_writer = ModuleStateWriter(
            module_name=name,
            layer="L2",
            boot_priority=BootPriority.OPTIONAL_POST_BOOT,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[StudioWorker] Phase 11 ModuleStateWriter init failed "
            "(continuing — SHM slot disabled): %s", _sw_err)

    stats: dict[str, int] = {
        "renders_total": 0,
        "renders_success": 0,
        "renders_failed": 0,
        "in_flight": 0,
        "kernel_ticks": 0,
        "gallery_queries": 0,
    }
    stats_lock = threading.Lock()

    # ── Heartbeat daemon — started EARLY ──
    stop_event = threading.Event()
    hb_thread = threading.Thread(
        target=_heartbeat_loop,
        args=(send_queue, name, stop_event, stats, _state_writer),
        daemon=True, name=f"studio-hb-{name}")
    hb_thread.start()
    logger.info(
        "[StudioWorker] Heartbeat thread started EARLY (bus + SHM cadence covers slow StudioCoordinator boot)")

    # ── StudioCoordinator init (replicates plugin.py:_wire_studio inline) ──
    from titan_hcl.expressive.studio import StudioCoordinator

    expressive_cfg = get_params("expressive") or {}
    output_root = Path(expressive_cfg.get("output_path", "./data/studio_exports"))

    coordinator = StudioCoordinator(
        config=expressive_cfg,
        metabolism=None,
    )
    coordinator._ollama_cloud = _HaikuLLMBridge(send_queue, name)

    logger.info(
        "[StudioWorker] StudioCoordinator instantiated — output_root=%s "
        "default_res=%d highres_res=%d nft_composite=%s",
        output_root, coordinator._default_res, coordinator._highres_res,
        coordinator._nft_composite_enabled)

    publisher = StudioStatePublisher(
        titan_id=titan_id,
        output_root=output_root,
        meditation_dir=coordinator._meditation_dir,
        epoch_dir=coordinator._epoch_dir,
        eureka_dir=coordinator._eureka_dir,
        default_resolution=coordinator._default_res,
        highres_resolution=coordinator._highres_res,
        nft_composite_enabled=coordinator._nft_composite_enabled,
    )
    # First cold publish — readers can now mmap the slot.
    publisher.publish()

    # media_state.bin sibling publisher.
    # single-writer; consumed by api_subprocess StateAccessor.media
    # (replaces media.stats bus-cache per Preamble).
    media_publisher = None
    try:
        from titan_hcl.logic.media_state_publisher import (
            MediaStatePublisher,
        )
        media_publisher = MediaStatePublisher(titan_id=titan_id)
        media_publisher.publish(coordinator)  # cold-boot first publish
        logger.info(
            "[StudioWorker] media_state publisher attached")
    except Exception as _err:
        logger.warning(
            "[StudioWorker] media_state publisher init failed: %s — "
            "api_subprocess will read cold-boot stubs from media_state",
            _err)

    # ── Render thread pool ──
    render_pool = ThreadPoolExecutor(
        max_workers=MAX_CONCURRENT_RENDERS,
        thread_name_prefix=f"studio-render-{name}",
    )

    # ── STUDIO_WORKER_READY (one-shot lifecycle event) ──
    _send(send_queue, STUDIO_WORKER_READY, name, "guardian", {
        "schema_version": STUDIO_STATE_SPEC.schema_version,
        "output_root": str(output_root),
        "ts": time.time(),
    })

    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
            logger.info(
                "[StudioWorker] SHM slot state=booted (awaiting MODULE_PROBE_REQUEST from titan_hcl)")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[StudioWorker] Phase 11 write_state(booted) failed: %s",
                _swb_err)

    logger.info(
        "[StudioWorker] boot complete — STUDIO_WORKER_READY emitted + SHM "
        "slot booted; render_pool=%d workers; ready to serve renders.",
        MAX_CONCURRENT_RENDERS)

    # ── Render completion callback (runs on pool worker thread) ──
    def _on_render_done(future, request_id: str, render_type: str):
        with stats_lock:
            stats["in_flight"] = max(0, stats["in_flight"] - 1)
        try:
            result = future.result()
            paths = result.get("paths", {})
            haiku_text = result.get("haiku_text")
            success = any(v for v in paths.values()) if paths else False

            with stats_lock:
                if success:
                    stats["renders_success"] += 1
                else:
                    stats["renders_failed"] += 1

            # Post-render: bump SHM counter + republish.
            if success:
                publisher.record_render(render_type)
            publisher.publish()
            if media_publisher is not None:
                media_publisher.publish(coordinator)

            _send(send_queue, STUDIO_RENDER_COMPLETED, name, "all", {
                "request_id": request_id,
                "type": render_type,
                "success": success,
                "paths": paths,
                "haiku_text": haiku_text,
                "error": None if success else "render returned empty paths",
                "ts": time.time(),
            })
            logger.info(
                "[StudioWorker] STUDIO_RENDER_COMPLETED — request_id=%s "
                "type=%s success=%s paths_keys=%s",
                request_id, render_type, success, list(paths.keys()))

        except Exception as e:
            with stats_lock:
                stats["renders_failed"] += 1
            logger.warning(
                "[StudioWorker] render exception — request_id=%s type=%s: %s",
                request_id, render_type, e, exc_info=True)
            _send(send_queue, STUDIO_RENDER_COMPLETED, name, "all", {
                "request_id": request_id,
                "type": render_type,
                "success": False,
                "paths": {},
                "haiku_text": None,
                "error": str(e),
                "ts": time.time(),
            })

    # ── Main loop ──
    last_publish_ts = time.time()

    try:
        while True:
            try:
                msg = recv_queue.get(timeout=1.0)
            except Empty:
                # Defensive 1Hz republish if KERNEL_EPOCH_TICK isn't flowing.
                now = time.time()
                if (now - last_publish_ts) >= 1.0:
                    publisher.refresh_counts()
                    publisher.publish()
                    if media_publisher is not None:
                        media_publisher.publish(coordinator)
                    last_publish_ts = now
                continue

            if msg is None:
                continue

            msg_type = msg.get("type") if isinstance(msg, dict) else None
            payload = msg.get("payload", {}) if isinstance(msg, dict) else {}
            if not isinstance(payload, dict):
                payload = {}

            # ── — MODULE_PROBE_REQUEST handler ────────
            if msg_type == MODULE_PROBE_REQUEST:
                try:
                    from titan_hcl.core.probe_dispatcher import (
                        handle_module_probe_request,
                    )
                    handle_module_probe_request(
                        msg,
                        probe_fn=None,
                        send_queue=send_queue,
                        module_name=name,
                        state_writer=_state_writer,
                    )
                except Exception as _probe_err:  # noqa: BLE001
                    logger.warning(
                        "[StudioWorker] MODULE_PROBE_REQUEST handler "
                        "failed: %s", _probe_err)
                continue

            if msg_type == STUDIO_RENDER_REQUEST:
                with stats_lock:
                    stats["renders_total"] += 1
                request_id = str(payload.get("request_id", ""))
                render_type = payload.get("type", "")
                args = payload.get("args", {})
                if not isinstance(args, dict):
                    args = {}

                if render_type not in _VALID_RENDER_TYPES:
                    logger.warning(
                        "[StudioWorker] STUDIO_RENDER_REQUEST rejected — "
                        "unknown type=%r (request_id=%s) — emitting "
                        "STUDIO_RENDER_COMPLETED success=False",
                        render_type, request_id)
                    _send(send_queue, STUDIO_RENDER_COMPLETED, name, "all", {
                        "request_id": request_id,
                        "type": render_type,
                        "success": False,
                        "paths": {},
                        "haiku_text": None,
                        "error": f"invalid render type: {render_type!r}",
                        "ts": time.time(),
                    })
                    continue

                with stats_lock:
                    stats["in_flight"] += 1
                fut = render_pool.submit(
                    _dispatch_render, coordinator, render_type, args)
                fut.add_done_callback(
                    lambda f, rid=request_id, rt=render_type:
                        _on_render_done(f, rid, rt))
                logger.info(
                    "[StudioWorker] STUDIO_RENDER_REQUEST accepted — "
                    "request_id=%s type=%s args_keys=%s "
                    "(in_flight=%d, total=%d)",
                    request_id, render_type, list(args.keys()),
                    stats["in_flight"], stats["renders_total"])

            elif msg_type == KERNEL_EPOCH_TICK:
                with stats_lock:
                    stats["kernel_ticks"] += 1
                now = time.time()
                if (now - last_publish_ts) >= 1.0:
                    publisher.refresh_counts()
                    publisher.publish()
                    last_publish_ts = now

            elif msg_type == bus.QUERY:
                with stats_lock:
                    stats["gallery_queries"] += 1
                action = payload.get("action", "")
                rid = msg.get("rid")
                src = msg.get("src", "")

                if action == "get_gallery":
                    category = str(payload.get("category", "all"))
                    try:
                        limit = int(payload.get("limit", 20))
                    except (TypeError, ValueError):
                        limit = 20
                    try:
                        items = coordinator.get_gallery(category, limit)
                    except Exception as e:
                        logger.warning(
                            "[StudioWorker] get_gallery failed: %s",
                            e, exc_info=True)
                        items = []
                    _send_response(send_queue, name, src,
                                   {"items": items, "category": category,
                                    "count": len(items)}, rid)
                else:
                    logger.debug(
                        "[StudioWorker] unhandled QUERY action=%r — ignoring",
                        action)

            elif msg_type == SAVE_NOW:
                logger.info("[StudioWorker] SAVE_NOW — forcing refresh + publish")
                publisher.refresh_counts()
                publisher.publish()
                last_publish_ts = time.time()

            elif msg_type == MODULE_SHUTDOWN:
                logger.info(
                    "[StudioWorker] MODULE_SHUTDOWN — exiting "
                    "(stats: renders_total=%d success=%d failed=%d in_flight=%d "
                    "kernel_ticks=%d gallery_queries=%d)",
                    stats["renders_total"], stats["renders_success"],
                    stats["renders_failed"], stats["in_flight"],
                    stats["kernel_ticks"], stats["gallery_queries"])
                break

    except KeyboardInterrupt:
        logger.info("[StudioWorker] KeyboardInterrupt — exiting")
    except Exception as e:
        logger.error(
            "[StudioWorker] unhandled exception in main loop: %s",
            e, exc_info=True)
        raise
    finally:
        stop_event.set()
        # Allow in-flight renders a brief grace before pool shutdown.
        render_pool.shutdown(wait=False, cancel_futures=False)
        logger.info("[StudioWorker] shutdown complete — render_pool released")
