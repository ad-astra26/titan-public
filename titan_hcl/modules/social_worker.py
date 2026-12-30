"""social_worker — Python L2 module hosting X-posting + social pressure."""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from queue import Empty

from titan_hcl import bus
from titan_hcl.core.state_registry import resolve_titan_id
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev

logger = logging.getLogger(__name__)

# Heartbeat cadence per PLAN — slower than cognitive_worker's 10s
# (social_worker is lower priority + lower update cadence).
_HEARTBEAT_INTERVAL_S = 30.0
_POLL_INTERVAL_S = 0.2
_STATE_CHECKPOINT_INTERVAL_S = 300.0   # periodic social-pressure disk checkpoint
_DEFAULT_POST_DISPATCH_TICK_INTERVAL_S = 30.0
# C3 — cadence for pulling language's verified
# HAOV concepts (cgn.get_cross_insights("social")) for the social engage-bias.
# Coarse: verified rules change slowly; the reply gate reads the cache.
_CROSS_INSIGHTS_QUERY_INTERVAL_S = 120.0

# Subscribe topics — chunk 9D adds the 'd subscriptions + 5 catalyst
# types. Polling-broadcast subscriptions (chunk 9O) join non-canonically.
_SOCIAL_WORKER_SUBSCRIBE_TOPICS = [
    # Lifecycle (chunk 9A)
    bus.MODULE_SHUTDOWN,
    bus.SAVE_NOW,
    bus.EXPRESSION_FIRED,
    bus.SOCIAL_RECEIVED,
    bus.KIN_SIGNAL,
    # ONE generic catalyst event — type in payload (replaces in-process
    # _x_catalysts.append flow at 8 producer sites in spirit_worker)
    bus.SOCIAL_CATALYST,
    bus.X_FORCE_POST,
    # Polling broadcasts — non-canonical Titans only (chunk 9O wires per-mode)
    bus.MENTION_RECEIVED,
    bus.FELT_EXPERIENCE_CAPTURED,
    bus.ENGAGEMENT_SNAPSHOT_TAKEN,
    bus.HEAL_REQUEST,
    bus.MODULE_PROBE_REQUEST,
    bus.QUERY_RESPONSE,
]


from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)
from titan_hcl.params import get_params
from titan_hcl.params import load_titan_params

_WORKER_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace


@with_error_envelope(module_name="social_worker", subsystem="entry", severity=_phase11_sev.FATAL)
def social_worker_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """Main loop for the social_worker subprocess."""
    # === BOILERPLATE: spawn-mode sys.path bootstrap ===
    project_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # === BOILERPLATE: socket-mode bus client setup ===
    from titan_hcl.core.worker_bus_bootstrap import setup_worker_bus
    try:
        recv_queue, send_queue, _bus_client = setup_worker_bus(
            name, recv_queue, send_queue,
            topics=_SOCIAL_WORKER_SUBSCRIBE_TOPICS,
        )
    except Exception as _err:
        logger.error(
            "[SocialWorker] setup_worker_bus failed: %s — exiting", _err,
            exc_info=True)
        return

    # === BOILERPLATE: pdeathsig installation ===
    try:
        from titan_hcl.core.worker_lifecycle import install_parent_death_signal
        install_parent_death_signal()
    except Exception as _err:
        logger.debug("[SocialWorker] pdeathsig install skipped: %s", _err)

    global _WORKER_READY, _BOOT_DEADLINE
    _WORKER_READY = False
    _BOOT_DEADLINE = boot_deadline_from_now()

    titan_id = resolve_titan_id()
    boot_ts = time.time()

    # ── — SHM state-slot writer ──
    # Constructed BEFORE flag-resolution + slow gateway init so the slot
    # publishes state="starting" immediately.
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
            "[SocialWorker] Phase 11 ModuleStateWriter init failed: %s",
            _sw_err)

    flag_on = bool(
        get_params("microkernel").get("social_worker_enabled", False))
    if not flag_on:
        logger.info(
            "[SocialWorker] microkernel.social_worker_enabled=false — "
            "legacy spirit_worker owns X-posting in this mode. "
            "Entering heartbeat-only no-op loop.")
        # slot=booted (legacy boot-signal emit deleted).
        _WORKER_READY = True
        if _state_writer is not None:
            try:
                _state_writer.write_state("booted")
            except Exception:  # noqa: BLE001
                pass
        _heartbeat_loop(recv_queue, send_queue, name, flag_off=True,
                        state_writer=_state_writer)
        return

    logger.info(
        "[SocialWorker] Booting (titan_id=%s, social_worker_enabled=true) — "
        "chunk 9A skeleton. Engine init / dispatcher / SHM / publishers / "
        "polling land in chunks 9B-9P.", titan_id)

    # === MODULE-IFIC: engine init (chunks 9B-9C land here) ===
    # state_refs dict shape per cognitive_worker template — one key per
    # engine instance or None on init failure.
    state_refs: dict = _init_social_x_gateway(config, name, send_queue)
    state_refs["social_pressure_meter"] = _init_pressure_meter(config)
    state_refs["titan_id"] = titan_id
    state_refs["boot_ts"] = boot_ts

    # === MODULE-IFIC: per-Titan polling-mode determination (chunk 9M) ===
    social_x_cfg = get_params("social_x") or {}
    canonical_poller = social_x_cfg.get("canonical_poller_titan_id", "T1")
    is_canonical_poller = (canonical_poller == "" or canonical_poller == titan_id)
    state_refs["is_canonical_poller"] = is_canonical_poller
    logger.info(
        "[SocialWorker] polling mode: %s (canonical_poller_titan_id=%r, "
        "this titan=%s)",
        "CANONICAL (this Titan polls X)" if is_canonical_poller
        else "FLEET-CONSUMER (subscribes to broadcasts from %s)" % canonical_poller,
        canonical_poller, titan_id,
    )
    if social_x_cfg.get("engagement_partition_enabled", True):
        _eng_fleet = social_x_cfg.get("engagement_fleet", ["T1", "T2", "T3"])
        if titan_id not in (_eng_fleet or []):
            logger.warning(
                "[SocialWorker] ⚠ engagement_partition: this titan_id=%r is NOT "
                "in engagement_fleet=%r → it will engage ZERO authors. Fix the "
                "[social_x].engagement_fleet roster (MUST be identical + include "
                "every posting Titan across all boxes).", titan_id, _eng_fleet)

    # ── — slot transition: starting → booted ──
    # (legacy boot-signal bus emit deleted per / no-shim policy)
    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[SocialWorker] Phase 11 write_state(booted) failed: %s",
                _swb_err)

    _start_state_publisher(state_refs, titan_id)

    state_refs["post_dispatch_orchestrator"] = _init_post_dispatch_orchestrator(
        state_refs, name, send_queue, titan_id,
        is_canonical_poller=is_canonical_poller)

    # Whatever ends this process, the common wrapper runs this (core/worker_shutdown.py); the shutdown message only leaves.
    from titan_hcl.core.worker_shutdown import register_shutdown_save
    if state_refs.get("social_pressure_meter") is not None:
        register_shutdown_save(name, state_refs["social_pressure_meter"].save_state)

    # === Main loop with bus dispatcher (chunks 9A skeleton + 9D dispatcher) ===
    _main_loop(recv_queue, send_queue, name, state_refs, config,
               state_writer=_state_writer)


def _init_post_dispatch_orchestrator(state_refs: dict, name: str,
                                       send_queue, titan_id: str,
                                       *,
                                       is_canonical_poller: bool = True):
    """Boot the PostDispatchOrchestrator. Returns the orchestrator or None on init failure (worker continues; tick
    path becomes a no-op).
    """
    gateway = state_refs.get("social_x_gateway")
    meter = state_refs.get("social_pressure_meter")
    if gateway is None or meter is None:
        logger.warning(
            "[SocialWorker] PostDispatchOrchestrator NOT started — "
            "gateway=%s meter=%s. Catalysts will accumulate but no posts "
            "will fire. Investigate engine init failure above.",
            gateway is not None, meter is not None)
        return None
    try:
        from titan_hcl.logic.social_worker_post_dispatch import (
            PostDispatchOrchestrator,
        )
        _api_port = 7777
        _internal_key = ""
        try:
            _cfg = load_titan_params() or {}
            _api_port = int(get_params("api").get("port", 7777))
            _internal_key = get_params("api").get("internal_key", "") or ""
        except Exception:
            pass
        orchestrator = PostDispatchOrchestrator(
            gateway=gateway, meter=meter, titan_id=titan_id,
            send_queue=send_queue, worker_name=name,
            is_canonical_poller=is_canonical_poller,
            api_base=f"http://127.0.0.1:{_api_port}",
            internal_key=_internal_key)
        logger.info(
            "[SocialWorker] PostDispatchOrchestrator started "
            "(canonical_poller=%s, api_base=:%d, internal_key=%s)",
            is_canonical_poller, _api_port,
            "set" if _internal_key else "MISSING")
        return orchestrator
    except Exception as _err:
        logger.warning(
            "[SocialWorker] PostDispatchOrchestrator init failed: %s — "
            "tick path will no-op until restart", _err, exc_info=True)
        return None


def _start_state_publisher(state_refs: dict, titan_id: str) -> None:
    """Start the social_x_state.bin SHM publisher daemon thread (chunk 9E)."""
    try:
        from titan_hcl.logic.social_x_state_publisher import (
            SocialXStatePublisher)
        publisher = SocialXStatePublisher(titan_id=titan_id)
    except Exception as _err:
        logger.warning(
            "[SocialWorker] SHM state publisher init failed: %s — "
            "social_x_state.bin will not be written. Observatory + dim-live "
            "consumers will see stale/empty data.", _err, exc_info=True)
        return

    import threading

    def _publisher_loop():
        # Writes at 1Hz per PLAN + SOCIAL_X_STATE_REFRESH_HZ default.
        while True:
            try:
                publisher.publish(state_refs)
            except Exception as _err:
                logger.debug(
                    "[SocialWorker] publisher tick failed (non-fatal): %s",
                    _err)
            time.sleep(1.0)

    threading.Thread(
        target=_publisher_loop,
        daemon=True, name="social-x-state-publisher",
    ).start()
    logger.info("[SocialWorker] SHM state publisher started "
                "(slot=social_x_state, 1Hz)")


def _heartbeat_loop(recv_queue, send_queue, name: str, *, flag_off: bool,
                    state_writer: object | None = None) -> None:
    """Heartbeat-only main loop — handles MODULE_SHUTDOWN cleanly. Used under flag-false (no-op mode). scope."""
    last_heartbeat = 0.0
    shutdown_requested = False

    while not shutdown_requested:
        now = time.time()
        if now - last_heartbeat >= _HEARTBEAT_INTERVAL_S:
            _send_heartbeat(send_queue, name, extra={
                "flag_off": flag_off, "chunk": "9A",
            }, state_writer=state_writer)
            last_heartbeat = now
        try:
            msg = recv_queue.get(timeout=_POLL_INTERVAL_S)
        except Empty:
            continue
        msg_type = msg.get("type") if isinstance(msg, dict) else None
        # probe handler (flag-off branch).
        if msg_type == bus.MODULE_PROBE_REQUEST and state_writer is not None:
            try:
                from titan_hcl.core.probe_dispatcher import (
                    handle_module_probe_request,
                )
                handle_module_probe_request(
                    msg,
                    probe_fn=None,
                    send_queue=send_queue,
                    module_name=name,
                    state_writer=state_writer,
                )
            except Exception as _probe_err:  # noqa: BLE001
                logger.warning(
                    "[SocialWorker] MODULE_PROBE_REQUEST handler failed: %s",
                    _probe_err)
            continue
        if msg_type == bus.MODULE_SHUTDOWN:
            logger.info("[SocialWorker] MODULE_SHUTDOWN received — exiting.")
            shutdown_requested = True


def _main_loop(recv_queue, send_queue, name: str, state_refs: dict,
               config: dict | None = None,
               state_writer: object | None = None) -> None:
    """Active main loop with bus dispatcher. adds catalyst event handling. Chunks 9F/9N/9O extend with publishers +
    polling subscribers. 9H consume archetype dispatch + Observatory state.
    """
    last_heartbeat = 0.0
    last_post_dispatch = 0.0
    last_emotion_check = 0.0
    last_cross_insights = 0.0
    last_state_checkpoint = time.time()  # first checkpoint ~5min after boot
    _ckpt_thread = [None]                 # single-slot non-blocking writer
    shutdown_requested = False
    meter = state_refs.get("social_pressure_meter")
    orchestrator = state_refs.get("post_dispatch_orchestrator")
    gateway = state_refs.get("social_x_gateway")

    _emotion_reader = None
    _emotion_check_interval_s = 5.0
    try:
        from titan_hcl.api.shm_reader_bank import ShmReaderBank
        _emotion_reader = ShmReaderBank(
            titan_id=state_refs.get("titan_id"))
        logger.info(
            "[SocialWorker] emotion-shift reader initialized — "
            "emotion check every %.1fs via ShmReaderBank.read_neuromod",
            _emotion_check_interval_s)
    except Exception as _emo_init_err:
        logger.warning(
            "[SocialWorker] emotion-shift reader init failed: %s — "
            "emotion_shift catalyst will not fire", _emo_init_err)
    state_refs.setdefault("_prev_emotion", "neutral")

    tick_interval = _DEFAULT_POST_DISPATCH_TICK_INTERVAL_S
    try:
        social_x_cfg = get_params("social_x") or {}
        tick_interval = float(social_x_cfg.get(
            "post_dispatch_tick_interval_seconds",
            _DEFAULT_POST_DISPATCH_TICK_INTERVAL_S))
    except Exception:
        pass

    while not shutdown_requested:
        now = time.time()
        if now - last_heartbeat >= _HEARTBEAT_INTERVAL_S:
            _send_heartbeat(send_queue, name, extra={
                "chunk": "9Q",
                "gateway_alive": state_refs.get("social_x_gateway") is not None,
                "meter_alive": meter is not None,
                "orchestrator_alive": orchestrator is not None,
            }, state_writer=state_writer)
            last_heartbeat = now

        if (meter is not None
                and now - last_state_checkpoint > _STATE_CHECKPOINT_INTERVAL_S
                and (_ckpt_thread[0] is None or not _ckpt_thread[0].is_alive())):
            last_state_checkpoint = now

            def _do_ckpt(_m=meter):
                try:
                    _m.save_state()
                except Exception as _ckpt_err:  # noqa: BLE001
                    logger.warning(
                        "[SocialWorker] periodic checkpoint failed: %s",
                        _ckpt_err)
            _ckpt_thread[0] = threading.Thread(
                target=_do_ckpt, daemon=True, name="social-checkpoint")
            _ckpt_thread[0].start()

        if (orchestrator is not None
                and now - last_post_dispatch >= tick_interval):
            last_post_dispatch = now
            try:
                orchestrator.run_tick()
            except Exception as _err:
                logger.warning(
                    "[SocialWorker] post-dispatch tick raised: %s",
                    _err, exc_info=True)

        if (meter is not None and _emotion_reader is not None
                and now - last_emotion_check >= _emotion_check_interval_s):
            last_emotion_check = now
            try:
                _nm_payload = _emotion_reader.read_neuromod()
                if _nm_payload is not None:
                    from titan_hcl.logic.neuromodulator import (
                        detect_emotion_from_levels)
                    _levels = {
                        name: float(meta.get("level", 0.5))
                        for name, meta in (
                            _nm_payload.get("modulators") or {}).items()
                    }
                    if _levels:
                        _cur_emo, _ = detect_emotion_from_levels(_levels)
                        _prev_emo = state_refs.get(
                            "_prev_emotion", "neutral")
                        if _cur_emo != _prev_emo:
                            _handle_catalyst_event(meter, {
                                "type": "emotion_shift",
                                "significance": 0.5,
                                "content":
                                    f"{_prev_emo} → {_cur_emo}",
                                "data": {"from": _prev_emo,
                                         "to": _cur_emo},
                            })
                            state_refs["_prev_emotion"] = _cur_emo
                            logger.info(
                                "[SocialWorker] emotion_shift catalyst "
                                "emitted: %s → %s",
                                _prev_emo, _cur_emo)
            except Exception as _emo_err:
                logger.warning(
                    "[SocialWorker] emotion-shift tick raised: %s",
                    _emo_err)

        if (gateway is not None
                and now - last_cross_insights >= _CROSS_INSIGHTS_QUERY_INTERVAL_S):
            last_cross_insights = now
            _send_msg(send_queue, bus.QUERY, name, "cgn",
                      {"action": "get_cross_insights", "consumer": "social"})

        try:
            msg = recv_queue.get(timeout=_POLL_INTERVAL_S)
        except Empty:
            continue

        msg_type = msg.get("type") if isinstance(msg, dict) else None
        # ── C3 — cross-insights reply → cache language's verified concepts ──
        if msg_type == bus.QUERY_RESPONSE:
            try:
                _qr_p = msg.get("payload") or {}
                if (_qr_p.get("action") == "get_cross_insights"
                        and gateway is not None):
                    _verified = [
                        i for i in (_qr_p.get("insights") or [])
                        if isinstance(i, dict)
                        and i.get("source") == "haov_verified"]
                    gateway.set_verified_haov_concepts(_verified)
                    if _verified:
                        logger.info(
                            "[SocialWorker] C3: %d verified HAOV concept(s) "
                            "cached for engage-bias", len(_verified))
            except Exception as _qr_err:
                logger.debug(
                    "[SocialWorker] QUERY_RESPONSE handler error: %s", _qr_err)
            continue
        # ── — MODULE_PROBE_REQUEST handler ──
        if msg_type == bus.MODULE_PROBE_REQUEST and state_writer is not None:
            try:
                from titan_hcl.core.probe_dispatcher import (
                    handle_module_probe_request,
                )
                handle_module_probe_request(
                    msg,
                    probe_fn=None,
                    send_queue=send_queue,
                    module_name=name,
                    state_writer=state_writer,
                )
            except Exception as _probe_err:  # noqa: BLE001
                logger.warning(
                    "[SocialWorker] MODULE_PROBE_REQUEST handler failed: %s",
                    _probe_err)
            continue
        if msg_type == bus.MODULE_SHUTDOWN:
            logger.info("[SocialWorker] MODULE_SHUTDOWN received — exiting.")
            shutdown_requested = True
            continue
        if msg_type == bus.SAVE_NOW:
            # Persist social-pressure meter state (urge accumulator, catalyst
            # queue, post counters, circuit breaker). Best-effort, synchronous
            # here since SAVE_NOW is a graceful checkpoint (orchestrator stop()).
            if meter is not None:
                try:
                    meter.save_state()
                except Exception as _saverr:  # noqa: BLE001
                    logger.warning(
                        "[SocialWorker] SAVE_NOW meter persist failed: %s",
                        _saverr)
            continue

        if msg_type == bus.SOCIAL_CATALYST and meter is not None:
            _handle_catalyst_event(meter, msg.get("payload") or {})
            continue

        if msg_type == bus.QUERY:
            _answer_query(meter, msg, send_queue, name)
            continue

        if msg_type == bus.X_FORCE_POST and meter is not None:
            _fp = msg.get("payload") or {}
            _fp_topic = str(_fp.get("topic", "")).strip()
            _fp_text = str(_fp.get("text_hint", "")).strip()
            _fp_type = str(_fp.get("catalyst_type", "maker_force")).strip() \
                       or "maker_force"
            if _fp_topic:
                _handle_catalyst_event(meter, {
                    "type": _fp_type,
                    "content": _fp_text or
                               f"Maker requested a post about: {_fp_topic}",
                    "significance": 1.0,
                    "force_ungrounded": True,
                    "data": {"topic": _fp_topic,
                             "text_hint": _fp_text},
                })
                logger.info("[SocialWorker] X_FORCE_POST queued maker "
                            "catalyst: topic=%r type=%s",
                            _fp_topic, _fp_type)
            continue

        if msg_type == bus.EXPRESSION_FIRED:
            if meter is not None:
                payload = msg.get("payload") or {}
                composite = payload.get("composite", "")
                if composite == "SOCIAL":
                    urge = float(payload.get("urge", 1.0))
                    meter.on_social_fire(urge)
            continue
        if msg_type in (bus.SOCIAL_RECEIVED, bus.KIN_SIGNAL):
            logger.debug("[SocialWorker] received %s (handler TBD)", msg_type)
            continue

        if msg_type == bus.HEAL_REQUEST:
            _handle_heal_request(
                msg.get("payload") or {}, state_refs,
                send_queue, name)
            continue

        if msg_type == bus.MENTION_RECEIVED:
            if not state_refs.get("is_canonical_poller", True):
                _ingest_mention_received(
                    state_refs.get("social_x_gateway"),
                    msg.get("payload") or {})
            continue
        if msg_type == bus.FELT_EXPERIENCE_CAPTURED:
            if not state_refs.get("is_canonical_poller", True):
                _ingest_felt_experience(msg.get("payload") or {})
            continue
        if msg_type == bus.ENGAGEMENT_SNAPSHOT_TAKEN:
            if not state_refs.get("is_canonical_poller", True):
                _ingest_engagement_snapshot(msg.get("payload") or {})
            continue


def _ingest_mention_received(gateway, payload: dict) -> None:
    """chunk 9O. Non-canonical Titan consumer for MENTION_RECEIVED bus event. INSERT OR IGNORE the broadcast row into
    the local mention_tracking table so per-Titan independence holds — each social_worker owns a complete copy of
    mention state.
    """
    if gateway is None:
        return
    try:
        db = gateway._db()
        db.execute(
            "INSERT OR IGNORE INTO mention_tracking "
            "(tweet_id, author, author_handle, text, our_post_id, "
            "titan_id, status, relevance_score, discovered_at) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (
                payload.get("tweet_id", ""),
                payload.get("author", ""),
                payload.get("author_handle", ""),
                payload.get("text", "")[:500],
                payload.get("our_post_id", ""),
                payload.get("titan_id", ""),
                payload.get("status", "pending"),
                float(payload.get("relevance_score", 0.0) or 0.0),
                float(payload.get("discovered_at", time.time()) or
                      time.time()),
            ))
        db.commit()
        db.close()
    except Exception as _err:
        logger.debug(
            "[SocialWorker] MENTION_RECEIVED ingest failed: %s", _err)


def _ingest_felt_experience(payload: dict) -> None:
    """chunk 9O. Non-canonical consumer for FELT_EXPERIENCE_CAPTURED. Writes the broadcast row into local
    ``data/events_teacher.db`` ``felt_experiences`` table with idempotent INSERT OR IGNORE. Schema mirrors
    events_teacher writer (events_teacher.py:374-386).
    """
    import sqlite3
    try:
        db = sqlite3.connect("data/events_teacher.db", timeout=5)
        db.execute(
            "INSERT OR IGNORE INTO felt_experiences "
            "(id, titan_id, source, author, topic, sentiment, arousal, "
            "relevance, concept_signals, semantic_concepts, "
            "felt_summary, contagion_type, mode, window_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                payload.get("id"),
                payload.get("titan_id", ""),
                payload.get("source", ""),
                payload.get("author", ""),
                payload.get("topic", ""),
                float(payload.get("sentiment", 0.0) or 0.0),
                float(payload.get("arousal", 0.0) or 0.0),
                float(payload.get("relevance", 0.0) or 0.0),
                payload.get("concept_signals", "[]"),
                payload.get("semantic_concepts", "[]"),
                payload.get("felt_summary", ""),
                payload.get("contagion_type", ""),
                payload.get("mode", ""),
                int(payload.get("window_id", 0) or 0),
                float(payload.get("created_at", time.time())
                      or time.time()),
            ))
        db.commit()
        db.close()
    except Exception as _err:
        logger.debug(
            "[SocialWorker] FELT_EXPERIENCE_CAPTURED ingest failed: %s",
            _err)


def _ingest_engagement_snapshot(payload: dict) -> None:
    """chunk 9O. Non-canonical consumer for ENGAGEMENT_SNAPSHOT_TAKEN. Writes the broadcast row into local
    ``data/events_teacher.db`` ``engagement_snapshots`` table. Schema mirrors events_teacher writer
    (events_teacher.py:432-440).
    """
    import sqlite3
    try:
        db = sqlite3.connect("data/events_teacher.db", timeout=5)
        db.execute(
            "INSERT OR IGNORE INTO engagement_snapshots "
            "(id, titan_id, tweet_id, likes, replies, quotes, "
            "delta_likes, delta_replies, delta_quotes, checked_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                payload.get("id"),
                payload.get("titan_id", ""),
                payload.get("tweet_id", ""),
                int(payload.get("likes", 0) or 0),
                int(payload.get("replies", 0) or 0),
                int(payload.get("quotes", 0) or 0),
                int(payload.get("delta_likes", 0) or 0),
                int(payload.get("delta_replies", 0) or 0),
                int(payload.get("delta_quotes", 0) or 0),
                float(payload.get("checked_at", time.time())
                      or time.time()),
            ))
        db.commit()
        db.close()
    except Exception as _err:
        logger.debug(
            "[SocialWorker] ENGAGEMENT_SNAPSHOT_TAKEN ingest failed: %s",
            _err)


def _handle_catalyst_event(meter, payload: dict) -> None:
    """Translate a SOCIAL_CATALYST bus event payload into a CatalystEvent instance and feed it to the meter. Payload
    shape mirrors the legacy spirit_worker _x_catalysts.append dict verbatim: {type: str, significance: float,
    content: str, data: dict, [force_ungrounded: bool]} Backward-compatible with all 8 producer sites in
    spirit_worker.
    """
    try:
        from titan_hcl.logic.social_pressure import CatalystEvent
        catalyst_type = str(payload.get("type", "unknown"))
        event = CatalystEvent(
            type=catalyst_type,
            significance=float(payload.get("significance", 0.5)),
            content=str(payload.get("content", "")),
            data=payload.get("data") or {},
        )
        meter.on_catalyst_event(event)
    except Exception as _err:
        logger.warning("[SocialWorker] catalyst dispatch failed: %s payload=%s",
                       _err, payload)


def _init_social_x_gateway(config: dict, name: str, send_queue) -> dict:
    """Boot the SocialXGateway + dependency injection chain."""
    state_refs: dict = {
        "social_x_gateway": None,
        "archetype_dispatcher": None,  # populated lazily by gateway on first probe
    }

    titan_id = resolve_titan_id()
    data_dir = (config.get("data_dir") or "./data")
    cfg_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "config.toml")

    try:
        from titan_hcl.logic.social_x_gateway import SocialXGateway
        gateway = SocialXGateway(
            db_path=os.path.join(data_dir, "social_x.db"),
            config_path=cfg_path,
            telemetry_path=os.path.join(data_dir, "social_x_telemetry.jsonl"),
        )
    except Exception as _gw_err:
        logger.warning("[SocialWorker] SocialXGateway boot failed: %s", _gw_err,
                       exc_info=True)
        return state_refs

    # Inject OutputVerifier for security gating of X posts/replies
    try:
        from titan_hcl.logic.output_verifier import OutputVerifier
        wallet_path = (get_params("network") or {}).get(
            "wallet_keypair_path", "data/titan_identity_keypair.json")
        gateway.set_output_verifier(OutputVerifier(
            titan_id=titan_id, data_dir="data/timechain",
            keypair_path=wallet_path))
        logger.info("[SocialWorker] OVG injected into SocialXGateway")
    except Exception as _ovg_err:
        logger.warning("[SocialWorker] OVG injection failed: %s", _ovg_err)

    # Inject VerifiedContextBuilder for memory-enriched replies
    try:
        from titan_hcl.logic.verified_context_builder import VerifiedContextBuilder
        known_users = []
        try:
            import sqlite3
            sg = sqlite3.connect(
                os.path.join(data_dir, "social_graph.db"), timeout=5)
            known_users = [r[0] for r in sg.execute(
                "SELECT user_id FROM users ORDER BY interaction_count DESC LIMIT 100"
            ).fetchall()]
            sg.close()
        except Exception:
            pass
        from titan_hcl.synthesis.memory_proof import MemoryProof
        gateway.set_context_builder(VerifiedContextBuilder(
            data_dir=data_dir, known_users=known_users), MemoryProof(data_dir))
        logger.info("[SocialWorker] VCB injected into SocialXGateway "
                    "(known_users=%d)", len(known_users))
    except Exception as _vcb_err:
        logger.warning("[SocialWorker] VCB injection failed: %s", _vcb_err)

    try:
        import httpx
        api_port = 7777
        try:
            api_port = int(get_params("api").get("port", 7777))
        except Exception:
            pass
        gate_url = f"http://127.0.0.1:{api_port}/v4/metabolism/evaluate-gate"

        def _metabolism_gate_call(feature: str, caller: str):
            try:
                r = httpx.get(gate_url,
                              params={"feature": feature, "caller": caller},
                              timeout=2.0)
                if r.status_code == 200:
                    d = r.json().get("data", {})
                    return (bool(d.get("should_proceed", True)),
                            float(d.get("rate_multiplier", 1.0)))
            except Exception:
                pass
            return (True, 1.0)  # fail-open

        gateway.set_metabolism_gate(_metabolism_gate_call)
        logger.info("[SocialWorker] Metabolism gate injected into SocialXGateway")
    except Exception as _mge_err:
        logger.warning("[SocialWorker] Metabolism gate injection failed: %s",
                       _mge_err)

    def _x_post_published_callback(*, tweet_id: str, titan_id: str,
                                     post_type: str, archetype: str,
                                     pool: str, source_id: str, status: str):
        try:
            send_queue.put({
                "type": bus.X_POST_PUBLISHED, "src": name, "dst": "all",
                "payload": {
                    "tweet_id": tweet_id, "titan_id": titan_id,
                    "post_type": post_type, "archetype": archetype,
                    "pool": pool, "source_id": source_id, "status": status,
                },
                "ts": time.time(),
            })
        except Exception as _err:
            logger.debug("[SocialWorker] X_POST_PUBLISHED publish failed: %s",
                         _err)

    gateway.set_post_success_callback(_x_post_published_callback)
    logger.info("[SocialWorker] X_POST_PUBLISHED bus publisher injected")

    # (C3) — when a verified HAOV rule
    # influences a social engage decision, tell cgn_worker to credit the rule's
    # source consumer (used_for_action). cgn owns the trackers; we signal.
    def _haov_rule_applied_emitter(source_consumer: str, rule: str) -> None:
        _send_msg(send_queue, bus.CGN_HAOV_RULE_APPLIED, name, "cgn",
                  {"source_consumer": source_consumer,
                   "applying_consumer": "social", "rule": rule, "count": 1})
    gateway.set_haov_apply_emitter(_haov_rule_applied_emitter)

    state_refs["social_x_gateway"] = gateway
    logger.info("[SocialWorker] SocialXGateway v3 booted: db=%s/social_x.db",
                data_dir)
    return state_refs


def _init_pressure_meter(config: dict):
    """Boot the SocialPressureMeter. Returns the meter or None on failure (boot is non-fatal — on_social_relief
    becomes unavailable but worker keeps running).
    """
    try:
        from titan_hcl.logic.social_pressure import SocialPressureMeter
        sp_cfg = get_params("social_presence") or {}
        meter = SocialPressureMeter(sp_cfg)
        logger.info("[SocialWorker] SocialPressureMeter booted "
                    "(threshold=%.1f, urge_restored=%.1f, catalysts_restored=%d)",
                    meter.post_threshold, meter.urge_accumulator,
                    len(meter.catalyst_events))
        return meter
    except Exception as _err:
        logger.warning("[SocialWorker] SocialPressureMeter boot failed: %s",
                       _err)
        return None


# === BOILERPLATE: helpers (extract to shared _worker_skeleton.py when 4th
# L2 worker lands per cognitive_worker note line 117) ===

def _answer_query(meter, msg: dict, send_queue, name: str) -> None:
    """Do what the API asks and answer. Without the answer the asker reports a loss."""
    payload = msg.get("payload") or {}
    action = payload.get("action")
    try:
        if action != "social_relief":
            logger.warning("[SocialWorker] QUERY from %s: unknown action %r", msg.get("src"), action)
            answer = {"error": f"unknown action {action!r}"}
        elif meter is None:
            answer = {"error": "social pressure meter not available"}
        else:
            relief = float(payload["payload"]["relief"])
            meter.on_social_relief(relief)
            answer = {"applied": True, "relief": relief, "urge_after": round(meter.urge_accumulator, 2)}
    except Exception as _q_err:  # noqa: BLE001 — one bad request must not end the worker's loop; the asker is told
        logger.warning("[SocialWorker] QUERY %s failed: %s", action, _q_err, exc_info=True)
        answer = {"error": f"{action} failed: {_q_err}"}
    if msg.get("rid") is not None:
        send_queue.put({"type": bus.RESPONSE, "src": name, "dst": msg.get("src", "api"), "rid": msg["rid"],
                        "payload": answer, "ts": time.time()})


def _send_msg(send_queue, msg_type: str, src: str, dst: str,
              payload: dict) -> None:
    """Send a typed message via the worker's send_queue. Best-effort — swallows queue errors so worker boot never
    crashes on bus hiccups.
    """
    try:
        send_queue.put({
            "type": msg_type, "src": src, "dst": dst,
            "payload": payload, "ts": time.time(),
        })
    except Exception as _err:
        logger.debug("[SocialWorker] _send_msg(%s) failed: %s", msg_type, _err)


def _send_heartbeat(send_queue, name: str, extra: dict | None = None,
                    state_writer: object | None = None) -> None:
    """Emit MODULE_HEARTBEAT for guardian liveness."""
    payload = {"ts": time.time()}
    if extra:
        payload.update(extra)
    _send_msg(send_queue, bus.MODULE_HEARTBEAT, name, "guardian", payload)
    if state_writer is not None and shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE):
        try:
            state_writer.heartbeat()
        except Exception:  # noqa: BLE001 — never crash the heartbeat
            pass


# ── health_monitor_worker — HEAL_REQUEST handler ──


def _handle_heal_request(payload: dict, state_refs: dict,
                          send_queue, name: str) -> None:
    """Dispatch HEAL_REQUEST(dst="social") against the live SocialXGateway."""
    correlation_id = str(payload.get("correlation_id", ""))
    action = str(payload.get("action", ""))
    plugin_name = str(payload.get("plugin", ""))

    def _reply(success: bool, reason: str) -> None:
        _send_msg(send_queue, bus.HEAL_RESULT, name, "health_monitor", {
            "plugin": plugin_name,
            "action": action,
            "success": success,
            "reason": reason,
            "correlation_id": correlation_id,
            "ts": time.time(),
        })

    gateway = state_refs.get("social_x_gateway")
    if gateway is None:
        logger.warning(
            "[SocialWorker] HEAL_REQUEST plugin=%s action=%s — "
            "gateway not initialized; replying failure.",
            plugin_name, action)
        _reply(False, "gateway_not_initialized")
        return

    if action == "refresh_session":
        try:
            api_key = ""
            proxy = ""
            try:
                gw_cfg = gateway._load_config()
                api_key = gw_cfg.get("api_key", "") or ""
                proxy = gw_cfg.get("proxy", "") or ""
            except Exception as _cfg_err:
                logger.debug(
                    "[SocialWorker] HEAL refresh_session: "
                    "gateway._load_config() failed (%s) — "
                    "falling back to load_titan_config",
                    _cfg_err)
                # Defense-in-depth fallback: direct config loader
                # mirroring the gateway's resolution chain by hand.
                try:
                    full_cfg = load_titan_params(force_reload=True)
                    sx_cfg = get_params("social_x") or {}
                    sage_cfg = get_params("stealth_sage") or {}
                    tw_cfg = get_params("twitter_social") or {}
                    api_key = (sx_cfg.get("api_key", "")
                                or sage_cfg.get("twitterapi_io_key", "")
                                or "")
                    proxy = (sx_cfg.get("proxy", "")
                              or tw_cfg.get("webshare_static_url", "")
                              or "")
                except Exception:
                    pass
            # Final test-fixture fallback: gateway with config dict attr
            # (mocks).
            _gw_cfg = getattr(gateway, "config", {}) or {}
            if not api_key:
                api_key = _gw_cfg.get("api_key", "")
            if not proxy:
                proxy = _gw_cfg.get("proxy", "")
            if not api_key:
                _reply(False, "api_key_missing")
                return
            new_session = gateway._refresh_session(api_key, proxy)
            if new_session:
                logger.info(
                    "[SocialWorker] HEAL_REQUEST refresh_session SUCCEEDED "
                    "(plugin=%s) — new session installed",
                    plugin_name)
                _reply(True, "session_refreshed")
            else:
                logger.warning(
                    "[SocialWorker] HEAL_REQUEST refresh_session returned "
                    "empty (plugin=%s) — credentials missing or "
                    "twitterapi.io login failed",
                    plugin_name)
                _reply(False, "refresh_returned_empty")
        except Exception as e:
            logger.warning(
                "[SocialWorker] HEAL_REQUEST refresh_session raised: %s "
                "(plugin=%s)", e, plugin_name, exc_info=True)
            _reply(False, f"refresh_exception:{type(e).__name__}")
        return

    logger.warning(
        "[SocialWorker] HEAL_REQUEST unknown action=%r plugin=%s — "
        "replying failure.", action, plugin_name)
    _reply(False, f"unknown_action:{action}")


__all__ = ("social_worker_main",)
