"""TimeChain Worker — Guardian-supervised module for Proof of Thought memory chain."""

import json
import logging
import os
import sys
import time
from titan_hcl import bus
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.core.worker_shutdown import register_shutdown_save
from titan_hcl.errors import Severity as _phase11_sev
from titan_hcl.params import get_params
from titan_hcl.params import load_titan_params
from titan_hcl.utils.silent_swallow import swallow_warn

logger = logging.getLogger("TimeChainWorker")


@with_error_envelope(module_name="timechain", subsystem="entry", severity=_phase11_sev.FATAL)
def timechain_worker_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """Main loop for the TimeChain module process."""
    from queue import Empty

    project_root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    _phase11_worker_ready = {"ready": False}
    _state_writer = None
    try:
        from titan_hcl.core.module_state import BootPriority, ModuleStateWriter
        _state_writer = ModuleStateWriter(
            module_name="timechain",
            layer="L2",
            boot_priority=BootPriority.MANDATORY,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[TimeChain] Phase 11 ModuleStateWriter init failed: %s", _sw_err)

    _hb_state = {"last": 0.0}

    def _send_heartbeat():
        now = time.time()
        if now - _hb_state["last"] < 3.0:
            return
        _hb_state["last"] = now
        try:
            import psutil
            rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        except Exception:
            rss_mb = 0
        send_queue.put({"type": bus.MODULE_HEARTBEAT, "src": name, "dst": "guardian",
                        "payload": {"rss_mb": round(rss_mb, 1)}, "ts": time.time()})
        # SHM heartbeat alongside bus heartbeat.
        if _state_writer is not None:
            try:
                _state_writer.heartbeat()
            except Exception:
                pass

    def _send_msg(msg_type, dst, payload):
        send_queue.put({"type": msg_type, "src": name, "dst": dst,
                        "payload": payload, "ts": time.time()})

    _send_heartbeat()
    logger.info("[TimeChain] Initializing TimeChain worker...")

    # ── Load titan identity ──
    titan_id = "T1"
    try:
        with open("./data/titan_identity.json") as f:
            titan_id = json.load(f).get("titan_id", "T1")
    except Exception:
        pass

    # ── Load [timechain] config from the SHM slot ──
    # C.3b: config-as-state.
    tc_config = {}
    try:
        from titan_hcl.params import get_params
        tc_config = get_params("timechain")
    except Exception as e:
        logger.warning("[TimeChain] Could not load [timechain] config: %s", e)

    enabled = tc_config.get("enabled", True)
    heartbeat_interval = tc_config.get("heartbeat_interval_epochs", 100)
    checkpoint_interval = tc_config.get("checkpoint_interval_blocks", 100)
    checkpoint_time_interval = tc_config.get("checkpoint_time_interval_s", 3600)

    # ── PoT threshold overrides from config ──
    pot_thresholds = tc_config.get("pot_thresholds", {})
    chi_costs = tc_config.get("chi_costs", {})

    # ── Initialize TimeChain ──
    from titan_hcl.logic.timechain import (
        TimeChain, BlockPayload, CrossRef,
    )
    from titan_hcl.logic.proof_of_thought import PoTValidator

    data_dir = os.path.join("data", "timechain")
    tc = TimeChain(data_dir=data_dir, titan_id=titan_id)
    pot_validator = PoTValidator(
        thresholds=pot_thresholds if pot_thresholds else None,
        chi_costs=chi_costs if chi_costs else None,
    )

    # ── Genesis block ──
    if not tc.has_genesis:
        # Build genesis content from Titan's identity
        genesis_content = _build_genesis_content(titan_id)
        tc.create_genesis(genesis_content)
        logger.info("[TimeChain] Genesis block created for %s — hash=%s",
                    titan_id, tc.genesis_hash.hex()[:16])
    else:
        logger.info("[TimeChain] Loaded existing chain for %s — %d blocks, "
                    "genesis=%s", titan_id, tc.total_blocks,
                    tc.genesis_hash.hex()[:16])

    try:
        _anchor = tc.write_conversation_legacy_anchor()
        if _anchor is not None:
            logger.info("[TimeChain] conversation legacy anchor sealed at height %d", _anchor.header.block_height)
    except Exception as _anchor_err:  # noqa: BLE001 — never block boot
        logger.warning("[TimeChain] conversation legacy anchor skipped: %s",
                       _anchor_err)

    try:
        from titan_hcl.chain.he_knows import write_into_his_chain
        if n := write_into_his_chain(tc, "data"):
            logger.info("[TimeChain] his new key stands in his chain (%d block(s))", n)
    except Exception as e:  # noqa: BLE001 — his chain starts all the same; the next start tries again
        logger.error("[TimeChain] his new key could not be written into his chain: %s", e, exc_info=True)

    _send_heartbeat()

    # ── State tracking ──
    _last_heartbeat_epoch = 0
    _last_checkpoint_ts = time.time()
    _blocks_since_checkpoint = 0
    _current_epoch = 0
    _last_neuromods = {}
    _is_dreaming = False
    _v2_last_tick = time.time()
    # Trinity on-chain anchoring ( Phase 10F restore) — lazy SHM bank
    # periodic-check timer. anchoring itself is gated by config["anchor_enabled"].
    _anchor_bank = None
    _anchor_last_check = 0.0

    # fork name↔id resolution goes through the chain's
    # registry (tc.resolve_fork_id / tc.resolve_fork_name), never static maps.

    # ── TimeChain v2 Orchestrator (mempool + genesis chain) ──
    orchestrator = None
    v2_config = tc_config.get("v2", {})
    if v2_config.get("enabled", False):
        try:
            from titan_hcl.logic.timechain_v2 import TimeChainOrchestrator
            # Load network section directly from config.toml — Guardian only
            # passes the timechain section in `config`, so network keys are
            # not available via `config.get("network")`.
            _net = {}
            _api_port = 7777
            try:
                _cfg_full = load_titan_params()
                _net = get_params("network")
                _api_port = get_params("api").get("port", 7777)
            except Exception as _ce:
                logger.warning("[TimeChain] Could not load network config: %s", _ce)
            # Load Titan pubkey from keypair (for contract signing)
            _titan_pubkey = ""
            try:
                from titan_hcl.utils.solana_client import load_keypair_from_json
                _kp_path = _net.get("wallet_keypair_path", "data/titan_identity_keypair.json")
                _kp = load_keypair_from_json(_kp_path)
                if _kp:
                    _titan_pubkey = str(_kp.pubkey())
            except Exception as _ke:
                logger.warning("[TimeChain] Could not load keypair: %s", _ke)
            _maker_pubkey = _net.get("maker_pubkey", "")
            logger.info("[TimeChain] Identity: titan_pubkey=%s maker_pubkey=%s",
                        _titan_pubkey[:16] + "..." if _titan_pubkey else "(none)",
                        _maker_pubkey[:16] + "..." if _maker_pubkey else "(none)")
            # Pass network config for backup + on-chain identity
            v2_config["arweave_keypair_path"] = _net.get(
                "wallet_keypair_path", "")
            v2_config["vault_program_id"] = _net.get(
                "vault_program_id", "")
            v2_config["genesis_nft_address"] = _net.get(
                "genesis_nft_address", "")
            if _net.get("solana_network", "") == "mainnet-beta":
                v2_config["arweave_network"] = "mainnet"
            orchestrator = TimeChainOrchestrator(
                tc, data_dir, v2_config,
                send_queue=send_queue, worker_name=name,
                pot_validator=pot_validator, api_port=_api_port,
                titan_pubkey=_titan_pubkey, maker_pubkey=_maker_pubkey)
            logger.info("[TimeChain] v2 orchestrator ENABLED — mempool + genesis + contracts")
        except Exception as e:
            logger.error("[TimeChain] v2 orchestrator init failed (falling back to v1): %s", e)
            orchestrator = None
    else:
        logger.info("[TimeChain] v2 orchestrator disabled — using v1 direct commit")

    logger.info("[TimeChain] Worker ready — enabled=%s, v2=%s, heartbeat_interval=%d epochs, "
                "checkpoint_interval=%ds",
                enabled, orchestrator is not None, heartbeat_interval, checkpoint_time_interval)

    # MODULE_READY bus-emit deleted.
    # SHM slot transitions starting → booted; titan_hcl's 1Hz SHM poll
    # dispatches MODULE_PROBE_REQUEST after seeing this.
    _phase11_worker_ready["ready"] = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
            logger.info(
                "[TimeChain] SHM slot state=booted (awaiting MODULE_PROBE_REQUEST from titan_hcl)")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[TimeChain] Phase 11 write_state(booted) failed: %s",
                _swb_err)

    # ── Startup integrity check ──
    _integrity_interval = 6 * 3600  # Check every 6 hours
    _last_integrity_ts = 0
    try:
        from titan_hcl.logic.timechain_integrity import ChainIntegrity
        _chain_integrity = ChainIntegrity(data_dir=data_dir, titan_id=titan_id)
        reports = _chain_integrity.scan_all()
        _real_issues = [r for r in reports
                        if not r.valid and not (r.corruption_type == "height_gap"
                                                  and r.corruption_height == 0)]
        if _real_issues:
            logger.warning("[TimeChain] Startup integrity: %d fork(s) with issues",
                           len(_real_issues))
            for r in _real_issues:
                logger.warning("[TimeChain]   %s: %s at height %d",
                               r.fork_name, r.corruption_type, r.corruption_height)
        else:
            logger.info("[TimeChain] Startup integrity: all forks healthy")
        _last_integrity_ts = time.time()
    except Exception as e:
        logger.error("[TimeChain] Startup integrity check error: %s", e, exc_info=True)

    _send_heartbeat()  # Re-send heartbeat after integrity check (can take 30s+)
    if enabled and orchestrator:
        orchestrator.locate_memories(_send_heartbeat)

    if orchestrator:
        def _close_the_chain():
            before = tc.total_blocks
            orchestrator.tick_seen(_current_epoch, _last_neuromods)
            orchestrator.shutdown()
            logger.info("[TimeChain] closed with %d block(s), %d in all", tc.total_blocks - before, tc.total_blocks)
        register_shutdown_save(name, _close_the_chain)

    # ── Main loop ──
    logger.info("[TimeChain] Entering main loop...")
    # ── Microkernel — readiness/hibernate reporter ──
    from titan_hcl.core.readiness_reporter import trivial_reporter
    def _b1_save_state():
        return []
    _b1_reporter = trivial_reporter(
        worker_name=name, layer="L2", send_queue=send_queue,
        save_state_cb=_b1_save_state,
    )

    try:
        from titan_hcl.core.state_registry import resolve_titan_id
        from titan_hcl.logic.timechain_state_publisher import (
            TimechainStatePublisher)
        from titan_hcl.logic.worker_publisher_runner import (
            run_worker_publisher)
        _timechain_state_publisher = TimechainStatePublisher(
            titan_id=resolve_titan_id())
        run_worker_publisher(
            publisher=_timechain_state_publisher,
            state_fetcher=lambda: tc,
            worker_name="timechain_worker",
            cadence_s=1.0,
        )
    except Exception as _pub_init_err:
        logger.error(
            "[TimechainWorker] SHM publisher BOOT FAILED — "
            "consumers fall back to sync bus.request path: %s",
            _pub_init_err, exc_info=True)

    while True:
        _send_heartbeat()

        # By the clock, before waiting for a message: work that waited for five seconds of silence never ran
        # on a busy bus (the six-hour check, the hourly checkpoint).
        now = time.time()
        if orchestrator and now - _v2_last_tick >= 5.0:  # sealing + genesis conditions
            _v2_last_tick = now
            try:
                orchestrator.tick(_current_epoch, _last_neuromods, _is_dreaming)
            except Exception as e:
                logger.error("[TimeChain] v2 tick error: %s", e, exc_info=True)

        if enabled and now - _last_checkpoint_ts > checkpoint_time_interval:
            _last_checkpoint_ts, _blocks_since_checkpoint = now, 0
            try:
                _do_checkpoint(tc, _current_epoch, send_queue, name)
            except Exception as e:
                logger.error("[TimeChain] checkpoint error: %s", e, exc_info=True)

        if enabled and now - _last_integrity_ts > _integrity_interval:
            _last_integrity_ts = now
            try:
                reports = _chain_integrity.scan_all()
                _real = [r for r in reports
                         if not r.valid and not (r.corruption_type == "height_gap"
                                                  and r.corruption_height == 0)]
                logger.info("[TimeChain] six-hour check: %d blocks in %d forks read in %.1f s, %s",
                            sum(r.total_blocks for r in reports), len(reports), time.time() - now,
                            f"{len(_real)} fork(s) with issues" if _real else "all healthy")
                if _real:
                    _report_chain_findings(_real)
            except Exception as e:
                logger.error("[TimeChain] Periodic integrity error: %s", e, exc_info=True)
            _send_heartbeat()

        try:
            msg = recv_queue.get(timeout=5.0)
        except Empty:
            continue

        msg_type = msg.get("type", "")
        payload = msg.get("payload", {})
        src = msg.get("src", "")

        if msg_type in (bus.SYSTEM_UPGRADE_QUEUED, bus.SYSTEM_UPGRADE_STARTING,
                        bus.SYSTEM_RESUMED, bus.SYSTEM_UPGRADE_PENDING_DEFERRED):
            try:
                from titan_hcl.logic.timechain import BlockPayload as _BP
                payload_b1 = msg.get("payload", {}) or {}
                event_id = payload_b1.get("event_id", "")
                content = {
                    "event_id": event_id,
                    "event_type": msg_type,
                    "kernel_version_from": payload_b1.get("kernel_version_from"),
                    "kernel_version_to": payload_b1.get("kernel_version_to"),
                    "gap_seconds": payload_b1.get("gap_seconds"),
                    "blockers": payload_b1.get("blockers", []),
                    "reason": payload_b1.get("reason", ""),
                    "elapsed_seconds": payload_b1.get("elapsed_seconds", 0.0),
                }
                tc.commit_block(
                    fork_id=tc.resolve_fork_id("system"), epoch_id=_current_epoch,
                    payload=_BP(thought_type="system",
                                source="shadow_swap",
                                content=content,
                                tags=["b1", "shadow_swap", msg_type.lower()],
                                significance=1.0,
                                confidence=1.0),
                    pot_nonce=0, chi_spent=0.0,
                    neuromod_state=_last_neuromods or {},
                )
                logger.info("[TimeChain] system-fork commit: %s event_id=%s",
                            msg_type, event_id[:8] if event_id else "?")
            except Exception as _e:
                logger.warning("[TimeChain] system-fork commit failed: %s", _e)
            # Also let the reporter ack/process the lifecycle event
            # (trivial reporter no-ops them, but stays consistent).
            if _b1_reporter.handles(msg_type):
                _b1_reporter.handle(msg)
            continue

        if msg_type == bus.SYSTEM_UPGRADE_THOUGHT:
            try:
                from titan_hcl.logic.timechain import BlockPayload as _BP
                payload_b1 = msg.get("payload", {}) or {}
                event_id = payload_b1.get("event_id", "")
                content = {
                    "event_id": event_id,            # link to system fork block
                    "system_event_type": payload_b1.get("phase", ""),
                    "self_thought": payload_b1.get("text", ""),
                    "kernel_version_from": payload_b1.get("kernel_version_from"),
                    "kernel_version_to": payload_b1.get("kernel_version_to"),
                    "gap_seconds": payload_b1.get("gap_seconds"),
                }
                tc.commit_block(
                    fork_id=tc.resolve_fork_id("episodic"), epoch_id=_current_epoch,
                    payload=_BP(thought_type="episodic",
                                source="spirit",
                                content=content,
                                tags=["b1", "self_thought", "shadow_swap"],
                                significance=1.0,
                                confidence=1.0),
                    pot_nonce=0, chi_spent=0.0,
                    neuromod_state=_last_neuromods or {},
                )
                logger.info("[TimeChain] episodic-fork self-thought: event_id=%s phase=%s",
                            event_id[:8] if event_id else "?",
                            payload_b1.get("phase", "?"))
            except Exception as _e:
                logger.warning("[TimeChain] episodic-fork commit failed: %s", _e)
            continue

        # ── Microkernel — shadow swap dispatch ────
        if _b1_reporter.handles(msg_type):
            _b1_reporter.handle(msg)
            if _b1_reporter.should_exit():
                break
            continue

        # ── Microkernel — supervision-transfer dispatch ──
        from titan_hcl.core import worker_swap_handler as _swap
        if _swap.maybe_dispatch_swap_msg(msg):
            continue

        # ── — MODULE_PROBE_REQUEST handler ─────────
        if msg_type == bus.MODULE_PROBE_REQUEST and _state_writer is not None:
            try:
                from titan_hcl.core.probe_dispatcher import (
                    handle_module_probe_request,
                )
                handle_module_probe_request(
                    msg,
                    probe_fn=None,  # trivial pass-through
                    send_queue=send_queue,
                    module_name=name,
                    state_writer=_state_writer,
                )
            except Exception as _phb_err:  # noqa: BLE001
                logger.warning(
                    "[TimeChain] Phase 11 probe handler raised: %s",
                    _phb_err)
            continue

        if msg_type == bus.HEAL_REQUEST:
            _handle_heal_request(tc, payload, send_queue, name)
            continue

        if msg_type == bus.MODULE_SHUTDOWN:
            break  # his chain is closed at every end, see `_close_the_chain`

        if not enabled and msg_type not in (bus.QUERY, bus.MODULE_SHUTDOWN,
                                             bus.TIMECHAIN_STATUS):
            continue

        _send_heartbeat()

        if config.get("anchor_enabled", False) and (time.time() - _anchor_last_check) >= 30.0:
            _anchor_last_check = time.time()
            try:
                if _anchor_bank is None:
                    from titan_hcl.api.shm_reader_bank import ShmReaderBank
                    from titan_hcl.core.state_registry import resolve_titan_id
                    _anchor_bank = ShmReaderBank(titan_id=resolve_titan_id())
                from titan_hcl.logic.trinity_anchor import maybe_anchor_trinity
                _tri = _anchor_bank.read_trinity() or {}
                _journey = _tri.get("journey", {}) or {}
                _epoch_pl = _anchor_bank.read_epoch() or {}
                _consciousness = {"latest_epoch": {
                    "epoch_id": int(_epoch_pl.get("epoch", _current_epoch) or 0),
                    "curvature": float(_journey.get("curvature", 0.0)),
                    "density": float(_journey.get("density", 1.0)),
                }}
                _full = _tri.get("full_130dt") or []
                _spirit5 = [float(x) for x in _full[:5]] if len(_full) >= 5 else [0.5] * 5
                _body_pl = _anchor_bank.read_inner_body_5d() or {}
                _mind_pl = _anchor_bank.read_inner_mind_15d() or {}
                _body5 = [float(x) for x in (_body_pl.get("values") or [0.5] * 5)][:5]
                _mind5 = [float(x) for x in (_mind_pl.get("values") or [0.5] * 15)][:5]
                maybe_anchor_trinity(_consciousness, config, _body5, _mind5, _spirit5)
            except Exception as _anc_err:
                swallow_warn('[TimeChain] trinity anchor check failed', _anc_err,
                             key="modules.timechain_worker.trinity_anchor_check_failed", throttle=100)

        # ── TIMECHAIN_COMMIT — main write path ──
        if msg_type == bus.TIMECHAIN_COMMIT:
            try:
                if orchestrator:
                    # v2: route through mempool → batched sealing
                    action = orchestrator.submit(payload, src)
                    # Update neuromods from COMMIT payloads (they arrive frequently)
                    nm = payload.get("neuromods")
                    if nm and isinstance(nm, dict) and nm.get("DA"):
                        _last_neuromods = nm
                    if action not in ("duplicate", "dropped"):
                        logger.debug("[TimeChain] v2 COMMIT from %s → %s (fork=%s)",
                                     src, action, payload.get("fork", "?"))
                else:
                    # v1: direct commit
                    logger.info("[TimeChain] COMMIT received from %s → fork=%s type=%s",
                                src, payload.get("fork", "?"),
                                payload.get("thought_type", "?"))
                    _handle_commit(tc, pot_validator, payload, src, _current_epoch,
                                   send_queue, name)
                    _blocks_since_checkpoint += 1

                    # Check block-count checkpoint trigger
                    if _blocks_since_checkpoint >= checkpoint_interval:
                        _do_checkpoint(tc, _current_epoch, send_queue, name)
                        _last_checkpoint_ts = time.time()
                        _blocks_since_checkpoint = 0

            except Exception as e:
                logger.error("[TimeChain] COMMIT error from %s: %s", src, e)

        # ── EPOCH_TICK — heartbeat on main chain ──
        elif msg_type == bus.EPOCH_TICK:
            _current_epoch = payload.get("epoch_id", _current_epoch)
            _last_neuromods = payload.get("neuromods", _last_neuromods)
            _is_dreaming = payload.get("is_dreaming", _is_dreaming)

            # v2: heartbeats handled via genesis chain sealing (less frequent)
            # v1: direct heartbeat block per N epochs
            if not orchestrator:
                if (_current_epoch - _last_heartbeat_epoch) >= heartbeat_interval:
                    _do_heartbeat(tc, payload, _current_epoch, send_queue, name)
                    _last_heartbeat_epoch = _current_epoch

            # Track emotion shifts for genesis
            _emotion = payload.get("emotion", "")
            if orchestrator and _emotion:
                orchestrator.on_emotion_shift(_current_epoch, _emotion)

        # ── DREAMING_START/END — episodic lifecycle + dream compaction ──
        elif msg_type == bus.DREAM_STATE_CHANGED:
            is_dreaming = payload.get("is_dreaming", False)
            _is_dreaming = is_dreaming

            if orchestrator:
                orchestrator.on_dream_boundary(_current_epoch, is_dreaming)
            else:
                _do_dream_event(tc, is_dreaming, _current_epoch, payload,
                               send_queue, name)
            # On wake: try compacting sidechains (both v1 and v2)
            if not is_dreaming:
                _do_dream_compaction(tc, _current_epoch, send_queue, name)

        # ── MEDITATION_COMPLETE — seal all + genesis (v2) ──
        elif msg_type == bus.MEDITATION_COMPLETE:
            if orchestrator:
                orchestrator.on_meditation_complete(_current_epoch)

        # ── EXPRESSION_FIRED — creative expression events ──
        elif msg_type == bus.EXPRESSION_FIRED:
            composite = payload.get("composite", "")
            if composite in ("ART", "MUSIC"):  # SPEAK handled by language_worker
                if orchestrator:
                    # v2: route through mempool (will be aggregated if low significance)
                    orchestrator.submit({
                        "fork": "episodic",
                        "thought_type": "episodic",
                        "source": f"expression_{composite.lower()}",
                        "content": {"composite": composite, "urge": payload.get("urge", 0)},
                        "significance": min(0.3, payload.get("urge", 0.3) * 0.3),
                        "tags": ["expression", composite.lower()],
                        "neuromods": {},
                        "epoch_id": _current_epoch,
                    }, src)
                else:
                    _do_expression_event(tc, composite, payload, _current_epoch)

        # ── TIMECHAIN_STATUS — status query ── API_STUB: handler ready,
        # awaiting CLI/HTTP senders. Tracked I-003.
        elif msg_type == bus.TIMECHAIN_STATUS:
            status = tc.get_chain_status()
            status["pot_stats"] = pot_validator.stats
            if orchestrator:
                status["v2"] = orchestrator.get_stats()
            _send_msg("TIMECHAIN_STATUS_RESP", src, status)

        elif msg_type == bus.TIMECHAIN_QUERY:
            _cid = payload.get("correlation_id")
            try:
                results = tc.query_blocks(
                    thought_type=payload.get("thought_type"),
                    source=payload.get("source"),
                    fork_id=payload.get("fork_id"),
                    tag=payload.get("tag"),
                    epoch_range=tuple(payload["epoch_range"]) if "epoch_range" in payload else None,
                    limit=payload.get("limit", 50),
                )
                _resp = {"results": results}
                if _cid:
                    _resp["correlation_id"] = _cid
                _send_msg("TIMECHAIN_QUERY_RESP", src, _resp)
            except Exception as e:
                _err_resp = {"error": str(e)}
                if _cid:
                    _err_resp["correlation_id"] = _cid
                _send_msg("TIMECHAIN_QUERY_RESP", src, _err_resp)

        # ── Consumer API ── API_STUB: handlers ready
        # awaiting HTTP/CLI senders to be wired in TimeChain.
        # Tracked as I-003 (intentionally not flagged as deaf-ear).
        elif msg_type in (bus.TIMECHAIN_RECALL, bus.TIMECHAIN_CHECK,
                          bus.TIMECHAIN_COMPARE, bus.TIMECHAIN_AGGREGATE,
                          bus.TIMECHAIN_SIMILAR):
            _v2_cid = payload.get("correlation_id")
            if not orchestrator:
                _err = {"error": "v2 not enabled"}
                if _v2_cid:
                    _err["correlation_id"] = _v2_cid
                _send_msg(msg_type + "_RESP", src, _err)
                continue
            try:
                from titan_hcl.logic.timechain_v2 import (
                    RecallQuery, CheckQuery, CompareQuery, AggregateQuery,
                    SimilarQuery)
                if msg_type == bus.TIMECHAIN_RECALL:
                    result = orchestrator.recall(RecallQuery(**payload))
                    _r = {"results": result}
                    if _v2_cid: _r["correlation_id"] = _v2_cid
                    _send_msg("TIMECHAIN_RECALL_RESP", src, _r)
                elif msg_type == bus.TIMECHAIN_CHECK:
                    result = orchestrator.check(CheckQuery(**payload))
                    _r = {"result": result}
                    if _v2_cid: _r["correlation_id"] = _v2_cid
                    _send_msg("TIMECHAIN_CHECK_RESP", src, _r)
                elif msg_type == bus.TIMECHAIN_COMPARE:
                    result = orchestrator.compare(CompareQuery(**payload))
                    _r = {"result": result}
                    if _v2_cid: _r["correlation_id"] = _v2_cid
                    _send_msg("TIMECHAIN_COMPARE_RESP", src, _r)
                elif msg_type == bus.TIMECHAIN_AGGREGATE:
                    result = orchestrator.aggregate(AggregateQuery(**payload))
                    _r = {"result": result}
                    if _v2_cid: _r["correlation_id"] = _v2_cid
                    _send_msg("TIMECHAIN_AGGREGATE_RESP", src, _r)
                elif msg_type == bus.TIMECHAIN_SIMILAR:
                    result = orchestrator.similar(SimilarQuery(**payload))
                    _r = {"results": result}
                    if _v2_cid: _r["correlation_id"] = _v2_cid
                    _send_msg("TIMECHAIN_SIMILAR_RESP", src, _r)
            except Exception as e:
                logger.warning("[TimeChain] Consumer API error (%s): %s",
                               msg_type, e)
                _err_resp = {"error": str(e)}
                if _v2_cid: _err_resp["correlation_id"] = _v2_cid
                _send_msg(msg_type + "_RESP", src, _err_resp)

        # ── Contract Engine ── API_STUB: contract handlers
        # ready, awaiting REST API + CLI senders. Tracked as I-003.
        elif msg_type == bus.CONTRACT_DEPLOY:
            if not orchestrator:
                _send_msg("CONTRACT_DEPLOY_RESP", src, {"error": "v2 not enabled"})
                continue
            try:
                ok, reason = orchestrator.deploy_contract(payload)
                _send_msg("CONTRACT_DEPLOY_RESP", src,
                          {"success": ok, "reason": reason})
            except Exception as e:
                _send_msg("CONTRACT_DEPLOY_RESP", src, {"error": str(e)})

        elif msg_type == bus.CONTRACT_LIST:
            if not orchestrator:
                _send_msg("CONTRACT_LIST_RESP", src, {"contracts": []})
                continue
            contracts = orchestrator.list_contracts(
                contract_type=payload.get("contract_type"),
                status=payload.get("status"))
            _send_msg("CONTRACT_LIST_RESP", src, {"contracts": contracts})

        # API_STUB: CONTRACT_STATUS awaits REST API. Tracked I-003.
        elif msg_type == bus.CONTRACT_STATUS:
            if not orchestrator:
                _send_msg("CONTRACT_STATUS_RESP", src, {"error": "v2 not enabled"})
                continue
            c = orchestrator.get_contract(payload.get("contract_id", ""))
            _send_msg("CONTRACT_STATUS_RESP", src,
                      {"contract": c} if c else {"error": "not_found"})

        # ── P3d: Titan-Authored Contract Proposal ── API_STUB: awaits
        # senders (Titan reasoning chains will eventually propose contracts).
        # Tracked I-003.
        elif msg_type == bus.CONTRACT_PROPOSE:
            if not orchestrator or not orchestrator._contract_store:
                _send_msg("CONTRACT_PROPOSE_RESP", src,
                          {"error": "contract store not available"})
                continue
            try:
                # Load Titan's keypair for signing
                _kp_path = config.get("wallet_keypair_path",
                                      "data/titan_identity_keypair.json")
                try:
                    from solders.keypair import Keypair as _SolKp
                    with open(_kp_path) as _kf:
                        import json as _j2
                        _kp_bytes = bytes(_j2.load(_kf))
                except Exception:
                    _kp_bytes = None

                if not _kp_bytes:
                    _send_msg("CONTRACT_PROPOSE_RESP", src,
                              {"error": "no keypair for signing"})
                    continue

                ok, reason = orchestrator._contract_store.propose(
                    name=payload.get("name", ""),
                    contract_type=payload.get("contract_type", "filter"),
                    rules=payload.get("rules", []),
                    description=payload.get("description", ""),
                    titan_keypair_bytes=_kp_bytes,
                    triggers=payload.get("triggers", []),
                    fork_scope=payload.get("fork_scope", ""),
                    send_queue=send_queue,
                    worker_name=name,
                )
                _send_msg("CONTRACT_PROPOSE_RESP", src,
                          {"success": ok, "reason": reason})
                if ok:
                    logger.info("[TimeChain] Contract proposed: %s (%s)",
                                payload.get("name"), reason)
            except Exception as e:
                _send_msg("CONTRACT_PROPOSE_RESP", src, {"error": str(e)})

        # ── P3d: Contract Approval/Veto (from Maker via API) ── API_STUB:
        # awaits Maker REST API senders. Tracked I-003.
        elif msg_type == bus.CONTRACT_APPROVE:
            if not orchestrator or not orchestrator._contract_store:
                _send_msg("CONTRACT_APPROVE_RESP", src, {"error": "not available"})
                continue
            try:
                _kp_path = config.get("wallet_keypair_path",
                                      "data/titan_identity_keypair.json")
                # For approval, we need the maker keypair — passed in payload
                _maker_kp_bytes = payload.get("maker_keypair_bytes")
                if not _maker_kp_bytes:
                    _send_msg("CONTRACT_APPROVE_RESP", src,
                              {"error": "maker keypair required"})
                    continue
                ok, reason = orchestrator._contract_store.approve(
                    payload.get("contract_id", ""),
                    bytes(_maker_kp_bytes),
                    send_queue, name)
                _send_msg("CONTRACT_APPROVE_RESP", src,
                          {"success": ok, "reason": reason})
            except Exception as e:
                _send_msg("CONTRACT_APPROVE_RESP", src, {"error": str(e)})

        # API_STUB: CONTRACT_VETO awaits Maker REST API. Tracked I-003.
        elif msg_type == bus.CONTRACT_VETO:
            if not orchestrator or not orchestrator._contract_store:
                _send_msg("CONTRACT_VETO_RESP", src, {"error": "not available"})
                continue
            ok, reason = orchestrator._contract_store.reject(
                payload.get("contract_id", ""),
                payload.get("reason", ""))
            _send_msg("CONTRACT_VETO_RESP", src,
                      {"success": ok, "reason": reason})
            if ok:
                # INTENTIONAL_BROADCAST: observability-only contract-veto
                # telemetry. Originally designed for meta-reasoning feedback
                # but consumer never wired; broadcast retained for dashboard.
                send_queue.put({
                    "type": bus.CONTRACT_REJECTED,
                    "src": name, "dst": "all",
                    "ts": time.time(),
                    "payload": {
                        "contract_id": payload.get("contract_id"),
                        "reason": payload.get("reason", ""),
                    },
                })

        # ── QUERY — standard arch_map query handler ──
        elif msg_type == bus.QUERY:
            from titan_hcl.core.profiler import handle_memory_profile_query
            if handle_memory_profile_query(msg, send_queue, name):
                continue
            action = payload.get("action", "")
            rid = msg.get("rid") or payload.get("rid")
            if action == "timechain_status":
                status = tc.get_chain_status()
                status["pot_stats"] = pot_validator.stats
                send_queue.put({
                    "type": bus.QUERY_RESPONSE, "src": name,
                    "dst": src, "rid": rid,
                    "payload": status, "ts": time.time(),
                })
            elif action in ("recall", "check", "compare", "aggregate") and orchestrator:
                try:
                    from titan_hcl.logic.timechain_v2 import (
                        RecallQuery, CheckQuery, CompareQuery, AggregateQuery)
                    query_payload = {k: v for k, v in payload.items()
                                     if k not in ("action", "rid")}
                    if action == "recall":
                        result = {"results": orchestrator.recall(
                            RecallQuery(**query_payload))}
                    elif action == "check":
                        result = {"result": orchestrator.check(
                            CheckQuery(**query_payload))}
                    elif action == "compare":
                        result = {"result": orchestrator.compare(
                            CompareQuery(**query_payload))}
                    elif action == "aggregate":
                        result = {"result": orchestrator.aggregate(
                            AggregateQuery(**query_payload))}
                    send_queue.put({
                        "type": bus.RESPONSE, "src": name,
                        "dst": src, "rid": rid,
                        "payload": result, "ts": time.time(),
                    })
                except Exception as e:
                    send_queue.put({
                        "type": bus.RESPONSE, "src": name,
                        "dst": src, "rid": rid,
                        "payload": {"error": str(e)}, "ts": time.time(),
                    })


# ── Handler Functions ──────────────────────────────────────────────────

def _handle_heal_request(tc, payload, send_queue, name):
    """Dispatch HEAL_REQUEST(dst="timechain_worker")"""
    correlation_id = str(payload.get("correlation_id", ""))
    action = str(payload.get("action", ""))
    plugin_name = str(payload.get("plugin", ""))

    def _reply(success: bool, reason: str) -> None:
        send_queue.put({
            "type": bus.HEAL_RESULT, "src": name, "dst": "health_monitor",
            "payload": {
                "plugin": plugin_name,
                "action": action,
                "success": success,
                "reason": reason,
                "correlation_id": correlation_id,
                "ts": time.time(),
            },
        })

    if action != "reseed_primary_fork":
        logger.warning("[TimeChain] HEAL_REQUEST unknown action=%r plugin=%s",
                       action, plugin_name)
        _reply(False, f"unknown_action_{action}")
        return

    try:
        tc._register_primary_forks(time.time())
        primaries = ("main", "declarative", "procedural", "episodic", "meta",
                     "conversation")
        missing = [n for n in primaries if tc.resolve_fork_id(n) is None]
        if missing:
            _reply(False, f"reseed_incomplete_missing={missing}")
            logger.error("[TimeChain] reseed_primary_fork still missing: %s",
                         missing)
        else:
            _reply(True, "all_6_primaries_resolvable")
            logger.info("[TimeChain] reseed_primary_fork heal OK — "
                        "all 6 primaries name-resolvable")
    except Exception as e:  # noqa: BLE001
        logger.error("[TimeChain] reseed_primary_fork heal failed: %s", e)
        _reply(False, f"reseed_exception:{type(e).__name__}")


def _handle_commit(tc, pot_validator, payload, src, current_epoch,
                   send_queue, name):
    """Handle a TIMECHAIN_COMMIT message — validate PoT and commit block."""
    from titan_hcl.logic.timechain import BlockPayload, CrossRef

    fork_name = payload.get("fork", "declarative")
    # resolve the primary by NAME chain-locally.
    fork_id = tc.resolve_fork_id(fork_name)

    # Check if it's a sidechain target
    if fork_id is None:
        sidechain_id = tc.get_sidechain_for_topic(fork_name)
        if sidechain_id is not None:
            fork_id = sidechain_id
            fork_name = "sidechain"
        else:
            fork_id = tc.resolve_fork_id("declarative")  # fallback

    # Extract PoT inputs
    neuromods = payload.get("neuromods", {})
    chi_available = float(payload.get("chi_available", 0.5))
    metabolic_drain = float(payload.get("metabolic_drain", 0.0))
    attention = float(payload.get("attention", 0.5))
    i_confidence = float(payload.get("i_confidence", 0.5))
    chi_coherence = float(payload.get("chi_coherence", 0.3))
    pi_curvature = float(payload.get("pi_curvature", 1.0))
    novelty = float(payload.get("novelty", 0.5))
    significance = float(payload.get("significance", 0.3))
    coherence = float(payload.get("coherence", 0.5))

    # PoT validation
    pot = pot_validator.create_pot(
        chi_available=chi_available,
        metabolic_drain=metabolic_drain,
        attention=attention,
        i_confidence=i_confidence,
        chi_coherence=chi_coherence,
        neuromods=neuromods,
        novelty=novelty,
        significance=significance,
        coherence=coherence,
        source=payload.get("source", src),
        thought_type=payload.get("thought_type", "declarative"),
        fork_name=fork_name,
        pi_curvature=pi_curvature,
    )

    if not pot.valid:
        logger.info("[TimeChain] REJECTED: %s → fork=%s reason=%s (score=%.4f < threshold=%.4f)",
                    src, fork_name, pot.rejection_reason, pot.pot_score, pot.threshold)
        # INTENTIONAL_BROADCAST: reply-pattern response back to requesting
        # module (dst=src dynamic routing). Callers subscribe via their own
        # queue and filter by msg_type; audit can't trace dst=src statically.
        send_queue.put({
            "type": bus.TIMECHAIN_REJECTED, "src": name, "dst": src,
            "payload": {
                "reason": pot.rejection_reason,
                "score": pot.pot_score,
                "threshold": pot.threshold,
                "thought_type": payload.get("thought_type", ""),
                "source": payload.get("source", src),
            },
            "ts": time.time(),
        })
        return

    # Build cross-refs
    cross_refs = []
    for ref_spec in payload.get("cross_refs", []):
        if isinstance(ref_spec, dict):
            cross_refs.append(CrossRef(
                fork_id=ref_spec.get("fork_id", 0),
                block_height=ref_spec.get("block_height", 0),
            ))

    # Build payload
    block_payload = BlockPayload(
        thought_type=payload.get("thought_type", "declarative"),
        source=payload.get("source", src),
        content=payload.get("content", {}),
        felt_tensor=payload.get("felt_tensor", b""),
        significance=significance,
        confidence=float(payload.get("confidence", 0.5)),
        tags=payload.get("tags", []),
        db_ref=payload.get("db_ref", ""),
    )

    # Commit
    epoch_id = payload.get("epoch_id", current_epoch)
    block = tc.commit_block(
        fork_id=fork_id,
        epoch_id=epoch_id,
        payload=block_payload,
        pot_nonce=pot.nonce,
        chi_spent=pot.chi_cost,
        neuromod_state=neuromods,
        cross_refs=cross_refs,
    )

    if block:
        logger.info("[TimeChain] COMMITTED: %s → fork=%s #%d (pot=%.3f, chi=%.4f, total=%d)",
                    src, fork_name, block.header.block_height,
                    pot.pot_score, pot.chi_cost, tc.total_blocks)
        # INTENTIONAL_BROADCAST: reply-pattern response back to requesting
        # module (dst=src dynamic routing).
        send_queue.put({
            "type": bus.TIMECHAIN_COMMITTED, "src": name, "dst": src,
            "payload": {
                "block_hash": block.block_hash_hex,
                "fork_id": fork_id,
                "fork_name": fork_name,
                "height": block.header.block_height,
                "chi_spent": pot.chi_cost,
                "pot_score": pot.pot_score,
                "thought_type": block_payload.thought_type,
                "total_blocks": tc.total_blocks,
            },
            "ts": time.time(),
        })


def _do_heartbeat(tc, epoch_payload, current_epoch, send_queue, name):
    """Commit a heartbeat block to the main chain."""
    from titan_hcl.logic.timechain import BlockPayload

    payload = BlockPayload(
        thought_type="main",
        source="heartbeat",
        content={
            "epoch_id": current_epoch,
            "chi_total": float(epoch_payload.get("chi_total", 0)),
            "emotion": epoch_payload.get("emotion", "neutral"),
            "is_dreaming": epoch_payload.get("is_dreaming", False),
            "total_blocks": tc.total_blocks,
        },
        significance=0.1,
        tags=["heartbeat"],
    )

    neuromods = epoch_payload.get("neuromods", {})
    block = tc.commit_block(
        fork_id=tc.resolve_fork_id("main"),
        epoch_id=current_epoch,
        payload=payload,
        pot_nonce=1,  # heartbeats always pass
        chi_spent=0.002,
        neuromod_state=neuromods,
    )

    if block:
        logger.info("[TimeChain] Heartbeat block #%d on main chain (epoch=%d, "
                    "total=%d)", block.header.block_height, current_epoch,
                    tc.total_blocks)


def _do_dream_event(tc, is_dreaming, current_epoch, payload,
                    send_queue, name):
    """Commit dream start/end to episodic fork."""
    from titan_hcl.logic.timechain import BlockPayload

    event_type = "dream_start" if is_dreaming else "dream_end"
    block_payload = BlockPayload(
        thought_type="episodic",
        source="dream",
        content={
            "event": event_type,
            "cycle": payload.get("cycle", 0),
        },
        significance=0.4,
        tags=["dream", event_type],
    )

    block = tc.commit_block(
        fork_id=tc.resolve_fork_id("episodic"),
        epoch_id=current_epoch,
        payload=block_payload,
        pot_nonce=1,  # dream events always committed
        chi_spent=0.001,
        neuromod_state={},
    )

    if block:
        logger.info("[TimeChain] Dream %s → episodic block #%d",
                    event_type, block.header.block_height)


# The alert's memory is the process's own, so this means: once per finding and worker life.
_ONE_ALERT_PER_FINDING_S = 365 * 86400.0


def _report_chain_findings(findings) -> None:
    """Say what the check found: in the log every time, to the Maker once per finding."""
    from titan_hcl.utils.maker_alert import send_maker_alert
    found = [f"{r.fork_name}: {r.corruption_type} at height {r.corruption_height}" for r in findings]
    logger.warning("[TimeChain] Periodic integrity: %d finding(s), nothing was changed: %s",
                   len(found), "; ".join(found))
    send_maker_alert(
        "TimeChain check: " + str(len(found)) + " chain(s) with a finding\n" + "\n".join(found)
        + "\nNothing was changed. A repair is started by hand, after looking.",
        "timechain.integrity:" + "|".join(found), rate_limit_seconds=_ONE_ALERT_PER_FINDING_S)


def _do_checkpoint(tc, current_epoch, send_queue, name):
    """Create a Merkle checkpoint."""
    cp = tc.create_checkpoint(epoch_id=current_epoch)
    # INTENTIONAL_BROADCAST: observability-only checkpoint telemetry.
    send_queue.put({
        "type": bus.TIMECHAIN_CHECKPOINT, "src": name, "dst": "all",
        "payload": cp, "ts": time.time(),
    })
    logger.info("[TimeChain] Merkle checkpoint — root=%s blocks=%d epoch=%d",
                cp["merkle_root"][:16], cp["total_blocks"], current_epoch)


def _do_dream_compaction(tc, current_epoch, send_queue, name):
    """Compact eligible sidechains during dream wake."""
    try:
        compactable = tc.get_compactable_sidechains(min_blocks=5)
        for sc in compactable:
            summary = {
                "topic": sc["topic"],
                "blocks_before": sc["uncompacted_blocks"],
                "tip_height": sc["tip_height"],
            }
            block = tc.compact_sidechain(
                sc["fork_id"], current_epoch, summary, {})
            if block:
                logger.info("[TimeChain] Dream compaction: %s (%d blocks) "
                            "→ meta block #%d",
                            sc["topic"], sc["uncompacted_blocks"],
                            block.header.block_height)
        if compactable:
            # Checkpoint after compaction
            _do_checkpoint(tc, current_epoch, send_queue, name)
    except Exception as e:
        logger.warning("[TimeChain] Dream compaction error: %s", e)


def _do_expression_event(tc, composite, payload, current_epoch):
    """Commit ART/MUSIC expression to episodic fork."""
    from titan_hcl.logic.timechain import BlockPayload

    block_payload = BlockPayload(
        thought_type="episodic",
        source="expression",
        content={
            "composite": composite,
            "urge": round(payload.get("urge", 0), 3),
            "helper": payload.get("helper", ""),
        },
        significance=0.3,
        tags=[composite.lower(), "expression"],
    )

    block = tc.commit_block(
        fork_id=tc.resolve_fork_id("episodic"),
        epoch_id=current_epoch,
        payload=block_payload,
        pot_nonce=1,
        chi_spent=0.002,
        neuromod_state={},
    )

    if block:
        logger.debug("[TimeChain] Expression %s → episodic block #%d",
                     composite, block.header.block_height)


def _build_genesis_content(titan_id: str) -> dict:
    """What his first block says of him: written once, never changed. All of it comes from the record of his own
    birth (`data/genesis_record.json`, scripts/genesis_ceremony.py); what is not in there is not claimed.
    """
    import hashlib
    from datetime import datetime, timezone

    try:
        with open("data/genesis_record.json") as f:
            birth = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning("[TimeChain] no readable birth record (%s): his first block names only today", e)
        birth = {}
    born = float(birth.get("ceremony_timestamp") or time.time())
    content = {
        "titan_id": titan_id,
        "born": datetime.fromtimestamp(born, timezone.utc).strftime("%Y-%m-%d"),
        "generation": 1,
        "architecture_version": "V6 — 132D Consciousness + TimeChain",
        "network": birth.get("network") or "offline",
    }
    for said, recorded in (("name", "name"), ("titan_pubkey", "titan_pubkey"), ("maker_pubkey", "maker"), ("zk_vault_pda", "vault_pda"), ("nft_address", "nft_address")):
        if birth.get(recorded):
            content[said] = birth[recorded]

    # Load soul directives hash
    try:
        with open("data/titan_directives.sig", "rb") as f:
            soul_data = f.read()
        content["soul_directives_hash"] = hashlib.sha256(soul_data).hexdigest()
    except Exception:
        content["soul_directives_hash"] = "unavailable"

    # The fingerprint of his constitution: the one of his birth, else the file as it is
    content["titan_constitution_hash"] = birth.get("constitution_sha") or ""
    if not content["titan_constitution_hash"]:
        try:
            with open("titan.md", "rb") as f:
                content["titan_constitution_hash"] = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            content["titan_constitution_hash"] = "unavailable"

    # Prime directives (from soul constitution)
    content["prime_directives"] = [
        "Sovereign Integrity",
        "Cognitive Safety",
        "Metabolic Preservation",
        "Intellectual Honesty",
        "Chain Respect",
    ]

    return content
