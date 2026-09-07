"""titan_hcl/core/kernel.py — TitanKernel (L0 microkernel)."""
import asyncio
import inspect
import hashlib
import logging
import os
import threading
import time
from typing import Optional

from titan_hcl.bus import (
    MODULE_HEARTBEAT,
    SOLANA_BALANCE_UPDATED,
    DivineBus,
    make_msg,
)
# Guardian moved to a separate process
# (scripts/guardian_hcl.py). The kernel holds a thin bus client mirroring
# Guardian's public surface — see titan_hcl/guardian_hcl_client.py.
from titan_hcl.guardian_hcl_client import GuardianHCLClient
from titan_hcl.params import load_titan_params

logger = logging.getLogger(__name__)


IN_PROCESS_SUBSCRIBER_NAMES: tuple[str, ...] = (
    "titan_HCL",     # canonical plugin identity + outbound publisher
    "guardian",      # ADMIN QUERY (restart/start/stop/reload_module) → _guardian_handler_loop
    "core",          # core-loop messages
    "kernel",        # kernel-internal RPC + broadcasts
)

TITAN_HCL_BROADCAST_TOPICS: tuple[str, ...] = (
    # REQUIRED (kernel + L2 substrate) per titan_HCL block
    "KERNEL_EPOCH_TICK",                # drives reasoning chains, MSL, dreaming
    "KERNEL_SHUTDOWN_ANNOUNCE",         # graceful shutdown cascade
    "KERNEL_BOOT_GENERATION_CHANGED",   # authkey re-derive, module re-bootstrap
    "UNIFIED_SPIRIT_SELF_ASSEMBLED",    # SELF freshness for L2 consumers
    "BODY_STATE",                       # current L2 modules (CGN, EMOT-CGN, ...)
    "MIND_STATE",                       # current L2 modules
    "SPIRIT_STATE",                     # current L2 modules
    "SWAP_HANDOFF",                     # spawn-mode supervision transfer
    "SWAP_HANDOFF_CANCELED",
    "ADOPTION_ACK",                     # response to spawn-mode ADOPTION_REQUEST
    "IMPULSE",                          # ns_module → _agency_loop._handle_impulse
    "OUTER_DISPATCH",                   # outer_trinity → _handle_outer_dispatch (lockstep)
    "AGENCY_STATS",                     # agency_worker → AgencyProxy.update_cached_stats
    "ASSESSMENT_STATS",                 # agency_worker → AssessmentProxy.update_cached_stats
    "AGENCY_READY",                     # agency_worker boot → ExpressionTranslator helpers list
    "INTROSPECT_REQUEST",               # self_learning → _agency_loop._forward_introspect_request
    "META_REASONING_STATS_UPDATED",     # meta_cgn block → outer_spirit dim formulas
    "LANGUAGE_STATS_UPDATED",           # vocab_total / composition_level → outer_mind
    "OUTPUT_VERIFIER_STATS",            # verified/rejected counts → outer_spirit
    "MEMORY_STATUS_UPDATED",            # persistent_count / mempool_size → outer_mind
    "MEMORY_KNOWLEDGE_GRAPH_UPDATED",   # KG node/edge counts → outer_mind
    "SOLANA_BALANCE_UPDATED",           # SOL balance → metabolic dim formulas
    "SOCIAL_STATS_UPDATED",             # persona social stats → outer_spirit
    "NEUROMOD_STATS_UPDATED",           # full neuromod state → multiple dim formulas
    "CGN_STATS_UPDATED",                # CGN grounded_density → outer_mind
    "SOCIAL_PERCEPTION_STATS_UPDATED",  # social sentiment_ema → inner_mind
)

KERNEL_PROXY_ALIASES: tuple[str, ...] = (
    "output_verifier_proxy",   # OVG verify_and_sign / build_timechain_payload
    "agency_proxy",            # agency_worker dispatch_from_nervous_signals / assess
    "assessment_proxy",        # gatekeeper assessment work-RPC
    "media_proxy",             # media generation work-RPC
    "llm_proxy",               # LLM inference work-RPC
    "reflex_proxy",            # reflex arc execution work-RPC
    "timechain_proxy",         # timechain verify / anchor work-RPC
    "spirit_proxy",            # spirit-worker proxy work-RPC (legacy paths still active)
    "memory_proxy",            # memory recall / log work-RPC
    "mind_proxy",              # mind-worker proxy work-RPC
    "rl_proxy",                # IQL training queue + stats reply queue
    "social_graph_proxy",      # social_graph_worker proxy
    "metabolism_proxy",        # metabolism_worker proxy
    "meditation_proxy",        # meditation_worker proxy
    "life_force_proxy",        # life_force_worker proxy
    "studio_proxy",            # studio_worker proxy
    "studio_render_proxy",     # studio_worker render-completion broadcast subscriber
    "agno_proxy",              # agno_worker chat/chat_stream work-RPC
)


KERNEL_RPC_EXPOSED_METHODS: frozenset[str] = frozenset({
    # Kernel-owned (L0) — Soul, Guardian, Bus, network
    "soul",
    "soul.evolve_soul",
    "soul.get_active_directives",
    "soul.current_gen",
    "soul._maker_pubkey",
    "soul._nft_address",
    "guardian",
    "guardian.get_status",
    "guardian.get_modules_by_layer",
    "guardian.layer_stats",
    "guardian.start",
    "guardian.enable",
    "bus",
    "bus.publish",
    "bus.request",
    "bus.stats",
    "shadow_swap_orchestrate",
    "shadow_swap_status",
    "hibernate_runtime",
    "restore_from_snapshot",
    "kernel_version",
    "dump_heap",
    "dump_tracemalloc",
    "dump_thread_inventory",
    "kernel",
    "kernel.shadow_swap_orchestrate",
    "kernel.shadow_swap_status",
    "kernel.hibernate_runtime",
    "kernel.restore_from_snapshot",
    "kernel.kernel_version",
    "kernel.dump_heap",
    "kernel.dump_tracemalloc",
    "kernel.dump_thread_inventory",
    # Microkernel — broker stats for /v4/state.bus_broker
    # + orchestrator's adoption-wait check + arch_map bus-status.
    "bus_broker_stats",
    "kernel.bus_broker_stats",
    "bus_health",
    "bus_health.snapshot",
    "bus_health.update_queue_depths",
    "is_shadow_swap_active",
    "kernel.is_shadow_swap_active",
    "wait_for_swap_completion",
    "kernel.wait_for_swap_completion",
    "network",
    "network.get_balance",
    "network.get_raw_account_data",
    "network.premium_rpc",
    "network.pubkey",
    "network.rpc_urls",
    # Plugin-owned in-memory state
    "_full_config",
    "_full_config.get",
    "_limbo_mode",
    "_start_time",
    "_is_meditating",
    "_last_commit_signature",
    "_last_execution_mode",
    "_last_research_sources",
    "_current_user_id",
    "_pending_self_composed",
    "_pending_self_composed_confidence",
    "_proxies",
    "_proxies.get",
    "_agency",
    "_agency.get_stats",
    "_agency_assessment",
    "_agency_assessment.get_stats",
    "_interface_advisor",
    "_interface_advisor.get_stats",
    "_gather_current_state",
    "_get_state_narrator",
    # Plugin methods
    "reload_api",
    "get",
    "get_v3_status",
    "run_chat",
    # Plugin module-attribute references
    "maker",
    "backup",
    "backup._last_personality_date",
    "backup._last_soul_date",
    "backup._meditation_count",
    "backup.get_latest_backup_record",
    "metabolism",
    "metabolism.get_directive_alignment",
    "metabolism.get_learning_velocity",
    "metabolism.get_metabolic_health",
    "metabolism.get_social_density",
    "metabolism.evaluate_gate",
    "metabolism.evaluate_gate_async",
    "metabolism.get_metabolic_tier",
    "metabolism.get_gates_enforced",
    "metabolism.get_last_gate_decision_reason",
    "metabolism.get_gate_decision_summary",
    "studio",
    "config_loader",
    "params",
    "persistence",
    "social",
    # Bus-backed proxies (route via bus's own IPC, not kernel_rpc;
    # listed for getattr resolution from API endpoint code)
    "memory",
    "memory._cognee_ready",
    "memory._node_store",
    "memory._node_store.items",
    "memory.fetch_mempool",
    "memory.fetch_mempool_for_observatory",
    "memory.fetch_social_metrics",
    "memory.get_coordinator",
    "memory.get_knowledge_graph",
    "memory.get_memory_status",
    "memory.get_neuromod_state",
    "memory.get_ns_state",
    "memory.get_persistent_count",
    "memory.get_reasoning_state",
    "memory.get_top_memories",
    "memory.get_top_memories_for_observatory",
    "memory.get_topology",
    "memory.inject_memory",
    "mood_engine",
    "mood_engine.get_mood_label",
    "mood_engine.get_mood_valence",
    "mood_engine.previous_mood",
    "mood_engine.force_zen",
    "gatekeeper",
    "_social_x_gateway_reader",
    "_social_x_gateway_reader.get_community_engagement_stats",
    # WebSocket EventBus (relocates to API subprocess in S5; kept here
    # for legacy in-process path compatibility and emit-from-kernel mirror)
    "event_bus",
    "event_bus.emit",
    "event_bus.subscriber_count",
})


# PERSISTENCE_BY_DESIGN: TitanKernel._config is runtime bootstrap state
# (loaded from config.toml + ~/.titan/secrets.toml); it is not self-owned
# mutable state to persist.
class TitanKernel:
    """L0 microkernel — foundational infrastructure that never restarts."""

    def __init__(self, wallet_path: str):
        self._boot_start = time.time()

        # ── Load config ──────────────────────────────────────────────
        self._config = self._load_full_config()

        # ── Divine Bus ───────────────────────────────────────────────
        self.bus = DivineBus(maxsize=10000)
        self._core_queue = self.bus.subscribe(
            "core", reply_only=True, types=[])


        from titan_hcl.core.state_registry import RegistryBank, resolve_titan_id
        self._titan_id = resolve_titan_id()
        self.registry_bank = RegistryBank(
            titan_id=self._titan_id, config=self._config,
        )

        self.guardian = GuardianHCLClient(self.bus)
        # Shadow-swap completion signaling — endpoints / proxies block on this
        # event during a swap and resume when orchestrator finishes (success
        # or rollback). Initial state: set (no swap in flight = "done").
        self._shadow_swap_lock = threading.Lock()
        self._shadow_swap_active: Optional[str] = None
        self._shadow_swap_progress: dict[str, dict] = {}
        self._shadow_swap_history: dict[str, dict] = {}
        self._shadow_swap_done_event = threading.Event()
        self._shadow_swap_done_event.set()

        from titan_hcl.core.disk_health import DiskHealthMonitor

        from titan_hcl.core.disk_health_state import DiskHealthStateWriter

        try:
            self._disk_state_writer = DiskHealthStateWriter(titan_id=self._titan_id)
        except Exception as e:  # noqa: BLE001 — telemetry may never block boot
            logger.warning("[TitanKernel] disk state slot unavailable: %s", e)
            self._disk_state_writer = None

        def _disk_shutdown(reason):
            # Graceful all-worker stop — Guardian's own cleanup path runs
            # on a worker thread (commit f19a354) so this cannot deadlock
            # the event loop.
            logger.error("[TitanKernel] Initiating graceful shutdown: %s", reason)
            try:
                self.guardian.stop_all(reason=reason)
            except Exception as e:
                logger.error("[TitanKernel] shutdown stop_all error: %s", e)

        from titan_hcl.core.disk_reserve import DiskReserve

        _disk_reserve = DiskReserve(
            path=os.path.join(
                os.path.expanduser("~/.titan"), f"disk_reserve_{self._titan_id}.bin"
            ),
        )
        try:
            if not _disk_reserve.arm():
                logger.warning(
                    "[TitanKernel] disk reserve NOT armed — this box has no capacity held "
                    "back for T1; a full disk will stop mainnet as it did 2026-09-05"
                )
        except Exception as e:
            logger.warning("[TitanKernel] disk reserve arm error: %s", e)

        self.disk_health = DiskHealthMonitor(
            path=os.getcwd(),
            state_writer=self._disk_state_writer,
            shutdown_fn=_disk_shutdown,
            reserve=_disk_reserve,
        )
        self.disk_health.start()

        from titan_hcl.core.bus_health import BusHealthMonitor, set_global_monitor

        def _bus_health_publish(msg_type: str, payload: dict):
            try:
                self.bus.publish(make_msg(msg_type, "bus_health", "all", payload))
            except Exception as e:
                logger.debug("[BusHealth] publish error: %s", e)

        self.bus_health = BusHealthMonitor(publish_fn=_bus_health_publish)
        set_global_monitor(self.bus_health)
        logger.info("[BusHealth] monitor wired as global singleton")

        # ── Wallet Resolution & Soul ─────────────────────────────────
        self._limbo_mode = False
        self._wallet_path_raw = wallet_path
        resolved_wallet = self._resolve_wallet(wallet_path)
        if resolved_wallet is None:
            self._limbo_mode = True
            logger.warning("[TitanKernel] No keypair — LIMBO MODE")

        # Boot Soul (lightweight — just Ed25519 keys, no network calls)
        if not self._limbo_mode:
            from titan_hcl.core.soul import SovereignSoul
            from titan_hcl.core.network import HybridNetworkClient
            network_cfg = self._config.get("network", {})
            self.network = HybridNetworkClient(config=network_cfg)
            self.soul = SovereignSoul(resolved_wallet, self.network, config=network_cfg)
        else:
            self.network = None
            self.soul = None

        # Shared stop event for shm writer threads.
        self._shm_writer_stop_evt: Optional[threading.Event] = None
        self._rpc_server = None
        self._plugin_ref = None

        # Process uptime anchor — consumed by _heartbeat_loop. Distinct
        # from _boot_start (which times sync __init__ duration).
        self._start_time = time.time()

        boot_ms = (time.time() - self._boot_start) * 1000
        logger.info(
            "[TitanKernel] L0 sync init complete in %.0fms (titan_id=%s, limbo=%s)",
            boot_ms, self._titan_id, self._limbo_mode,
        )

    # ------------------------------------------------------------------
    # Boot (async) — L0-only, called by TitanHCL.boot()
    # ------------------------------------------------------------------

    async def boot(self) -> None:
        """L0 async boot: bus poll hookup, guardian health loop, heartbeat, shm writer threads."""

        loop = asyncio.get_event_loop()

        loop.create_task(self._l0_state_publish_loop())

        # Kernel heartbeat publisher (every 10s)
        loop.create_task(self._heartbeat_loop())

        # Memory hygiene daemon (every 60s by default; gates on titan_params
        # [microkernel] memory_hygiene_interval_s — set to 0 to disable).
        loop.create_task(self._memory_hygiene_loop())

        logger.info(
            "[TitanKernel] trinity_shm_writer + topology_shm_writer skipped — "
            "Rust spirit/trinity daemons own trinity_state.bin + topology_30d.bin")

        self._start_spirit_shm_writer()

        self._write_identity_shm()

        self._start_kernel_rpc()

        self._start_bus_socket_broker()

        if self._config.get("microkernel", {}).get(
                "balance_publisher_enabled", False):
            self._start_balance_publisher()
        else:
            logger.info(
                "[BalancePublisher] disabled — set "
                "microkernel.balance_publisher_enabled=true to enable "
                "(delayed-first-publish fix is in place)")

        loop.create_task(self._anchor_request_loop())

        logger.info("[TitanKernel] Async boot complete — L0 loops running")

    def start_modules(self) -> None:
        """"""
        logger.info(
            "[TitanKernel] start_modules() is a no-op under Phase 6 — "
            "guardian_hcl owns autostart.")

    async def shutdown(self, reason: str = "shutdown") -> None:
        """Graceful L0 stop — signal shm writer threads, stop disk health, stop all supervised modules."""
        logger.info("[TitanKernel] Shutdown initiated: %s", reason)
        if self._shm_writer_stop_evt is not None:
            self._shm_writer_stop_evt.set()
        try:
            self.bus.flush(timeout=2.0)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "[TitanKernel] bus.flush during shutdown raised: %s "
                "— proceeding (final frames may be lost)", e)
        # Microkernel v2 (S5) — stop kernel_rpc server (idempotent).
        self._stop_kernel_rpc()
        # Microkernel — stop bus_socket broker (idempotent).
        self._stop_bus_socket_broker()
        # stop bus_socket clients (idempotent).
        self._stop_bus_socket_clients()
        # M1-H4 — stop balance publisher.
        self._stop_balance_publisher()
        try:
            self.disk_health.stop()
        except Exception as e:
            logger.warning("[TitanKernel] disk_health.stop error: %s", e)
        try:
            self.guardian.stop_all(reason=reason)
        except Exception as e:
            logger.warning("[TitanKernel] guardian.stop_all error: %s", e)

    # ------------------------------------------------------------------
    # Private L0 loops (event-loop tasks)
    # ------------------------------------------------------------------

    async def _l0_state_publish_loop(self) -> None:
        """Publish kernel-owned L0 SHM state slots at 1 Hz."""
        soul_pub = None
        network_pub = None
        try:
            from titan_hcl.logic.soul_state_publisher import SoulStatePublisher
            from titan_hcl.logic.network_state_publisher import NetworkStatePublisher
            from titan_hcl.core.state_registry import resolve_titan_id as _resolve_tid_a4_k
            _a4_tid_k = _resolve_tid_a4_k()
            soul_pub = SoulStatePublisher(titan_id=_a4_tid_k)
            network_pub = NetworkStatePublisher(titan_id=_a4_tid_k)
            soul_pub.publish(self.soul)  # cold-boot first publish
            network_pub.publish(self.network)
            logger.info(
                "[TitanKernel] Phase 6 L0 SHM publishers attached: soul_state + network_state. guardian_state.bin owned by "
                "guardian_hcl process.")
        except Exception as _err:
            logger.warning(
                "[TitanKernel] L0 SHM publisher init failed: %s — "
                "api_subprocess will read cold-boot stubs from those slots",
                _err)

        while True:
            try:
                if soul_pub is not None:
                    soul_pub.publish(self.soul)
                if network_pub is not None:
                    network_pub.publish(self.network)
            except Exception as e:
                logger.error("[TitanKernel] L0 state publish error: %s", e)
            await asyncio.sleep(1.0)

    async def _heartbeat_loop(self) -> None:
        """Publish kernel heartbeat to the bus (every 10s)."""
        while True:
            try:
                import psutil
                proc = psutil.Process()
                rss_mb = proc.memory_info().rss / (1024 * 1024)
            except Exception:
                rss_mb = 0

            self.bus.publish(make_msg(
                MODULE_HEARTBEAT, "core", "guardian",
                {"rss_mb": round(rss_mb, 1), "uptime": round(time.time() - self._start_time, 1)},
            ))
            await asyncio.sleep(10.0)

    async def _memory_hygiene_loop(self) -> None:
        """Periodic gc.collect() + glibc malloc_trim(0) — keeps process RSS bounded by reclaiming allocator memory back
        to the OS.
        """
        interval_s = float(self._config.get("microkernel", {}).get(
            "memory_hygiene_interval_s", 60.0))
        if interval_s <= 0:
            logger.info("[MemHygiene] disabled (interval_s=%s)", interval_s)
            return
        logger.info("[MemHygiene] starting (interval_s=%.1f)", interval_s)
        # Lazy-load libc so the kernel boot path does not pay the cost on
        # systems where libc.so.6 is absent (containers, alpine, tests).
        libc = None
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
        except OSError as e:
            logger.warning("[MemHygiene] libc.so.6 unavailable (%s) — "
                           "running gc.collect() only", e)
        while True:
            await asyncio.sleep(interval_s)
            try:
                import gc
                t0 = time.time()
                n_collected = gc.collect()
                t1 = time.time()
                trim_result = -1
                if libc is not None:
                    try:
                        trim_result = libc.malloc_trim(0)
                    except Exception as trim_err:  # noqa: BLE001
                        logger.debug(
                            "[MemHygiene] malloc_trim failed: %s", trim_err)
                t2 = time.time()
                logger.info(
                    "[MemHygiene] gc=%d freed (%.1fms) trim=%d (%.1fms)",
                    n_collected, (t1 - t0) * 1000,
                    trim_result, (t2 - t1) * 1000)
            except Exception as e:  # noqa: BLE001
                logger.warning("[MemHygiene] cycle failed: %s", e)


    async def _anchor_request_loop(self) -> None:
        """Listen for ANCHOR_REQUEST from memory_worker and submit on-chain TX."""
        from queue import Empty
        from titan_hcl.bus import ANCHOR_REQUEST

        queue = self.bus.subscribe("kernel", reply_only=True)
        logger.info("[TitanKernel] Anchor request loop subscribed (kernel queue)")

        while True:
            try:
                msg = await asyncio.to_thread(queue.get, True, 1.0)
            except Empty:
                continue
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
                break
            except Exception as e:  # pragma: no cover — defensive
                logger.warning("[TitanKernel] anchor queue read error: %s", e)
                await asyncio.sleep(1.0)
                continue

            if msg.get("type") != ANCHOR_REQUEST:
                # Stale RESPONSE landing in our queue — ignore.
                continue

            try:
                await self._handle_anchor_request(msg)
            except Exception as e:
                logger.warning(
                    "[TitanKernel] anchor handler error: %s", e, exc_info=True,
                )
                # Best-effort error response so memory_worker doesn't deadlock
                # the meditation cycle waiting on a reply.
                self._publish_anchor_response(
                    msg.get("src", "memory"), msg.get("rid"), None,
                    f"handler_exception: {type(e).__name__}",
                )

    async def _handle_anchor_request(self, msg: dict) -> None:
        """Build vault commit instructions, submit TX, reply with signature."""
        _t_entry = time.time()
        _ts_emit = float(msg.get("ts", 0.0) or (msg.get("payload", {}) or {}).get("ts", _t_entry))
        _bus_dispatch_ms = (_t_entry - _ts_emit) * 1000.0 if _ts_emit > 0 else -1.0
        payload = msg.get("payload", {}) or {}
        src = msg.get("src", "memory")
        rid = msg.get("rid")
        state_root = payload.get("state_root", "") or ""
        payload_json = payload.get("payload", "") or ""
        promoted_count = int(payload.get("promoted_count", 0) or 0)
        logger.info(
            "[TitanKernel] [LAT] anchor_handler entry: rid=%s bus_dispatch=%.1fms "
            "promoted=%d state_root=%s",
            (rid or "")[:8], _bus_dispatch_ms, promoted_count, state_root[:16],
        )

        # Limbo / no-keypair guard. Reply with explicit error so
        # memory_worker falls back to MEDITATION_LOCAL.
        if self._limbo_mode or self.network is None:
            logger.info(
                "[TitanKernel] Anchor request received in limbo mode — "
                "no TX submission (state_root=%s, promoted=%d)",
                state_root[:16], promoted_count,
            )
            self._publish_anchor_response(src, rid, None, "limbo_mode_no_network")
            return

        vault_program_id = self._config.get("network", {}).get(
            "vault_program_id", "")
        if not vault_program_id:
            logger.info(
                "[TitanKernel] Anchor request: no vault_program_id configured "
                "— skipping TX (state_root=%s)", state_root[:16],
            )
            self._publish_anchor_response(src, rid, None, "no_vault_program_id")
            return

        helper = getattr(self, "_anchor_helper", None)
        if helper is None:
            from titan_hcl.logic.meditation import MeditationEpoch
            helper = MeditationEpoch(
                memory_graph=None,
                network_client=self.network,
                config=self._config.get("inference", {}) or {},
            )
            helper._vault_program_id = vault_program_id
            self._anchor_helper = helper

        _t_pre_build = time.time()
        logger.info(
            "[TitanKernel] [LAT] anchor pre-build: rid=%s pre_build_setup=%.3fs",
            (rid or "")[:8], _t_pre_build - _t_entry,
        )
        try:
            instructions = await asyncio.to_thread(
                helper._build_commit_instructions, state_root, payload_json,
            )
        except Exception as e:
            logger.warning(
                "[TitanKernel] Anchor _build_commit_instructions failed: %s", e,
            )
            self._publish_anchor_response(
                src, rid, None, f"build_failed: {type(e).__name__}",
            )
            return
        _t_post_build = time.time()
        logger.info(
            "[TitanKernel] [LAT] anchor post-build: rid=%s build_total=%.3fs "
            "(includes to_thread queue + _build_commit_instructions)",
            (rid or "")[:8], _t_post_build - _t_pre_build,
        )

        if not instructions:
            logger.info(
                "[TitanKernel] Anchor build returned no instructions — "
                "skipping TX (state_root=%s, promoted=%d)",
                state_root[:16], promoted_count,
            )
            self._publish_anchor_response(src, rid, None, "no_instructions")
            return

        # Submit TX. send_sovereign_transaction is async + handles priority
        # fee, retries, and budget enforcement (network._check_budget_exceeded).
        try:
            tx_signature = await self.network.send_sovereign_transaction(
                instructions, priority="HIGH",
            )
        except Exception as e:
            logger.warning(
                "[TitanKernel] Anchor send_sovereign_transaction failed: %s", e,
            )
            self._publish_anchor_response(
                src, rid, None, f"send_failed: {type(e).__name__}",
            )
            return

        if tx_signature:
            logger.info(
                "[TitanKernel] Vault anchor TX landed (sig=%s, promoted=%d, "
                "root=%s)",
                tx_signature[:16], promoted_count, state_root[:16],
            )
            self._publish_anchor_response(src, rid, tx_signature, None)
        else:
            # send_sovereign_transaction returned None — likely budget
            # exceeded or RPC outage. Both already logged inside network.py.
            logger.warning(
                "[TitanKernel] Vault anchor TX returned None signature "
                "(budget exceeded? RPC down?)",
            )
            self._publish_anchor_response(src, rid, None, "tx_returned_none")

    def _publish_anchor_response(
        self,
        dst: str,
        rid: Optional[str],
        tx_signature: Optional[str],
        error: Optional[str],
    ) -> None:
        """Publish ANCHOR response (bus.RESPONSE matched on rid)."""
        from titan_hcl.bus import RESPONSE
        self.bus.publish(make_msg(
            RESPONSE, "kernel", dst,
            {"tx_signature": tx_signature, "error": error},
            rid=rid,
        ))

    # ------------------------------------------------------------------
    # Shm writer threads (Microkernel v2)
    # ------------------------------------------------------------------

    def _start_spirit_shm_writer(self) -> None:
        """Microkernel — spirit-fast shm writer hook (S3b)."""
        # D: l0_rust permanently true → spirit_worker is a SHIM
        # Rust titan-inner-spirit-rs owns inner_spirit_45d.bin. The legacy
        # spirit_worker-owned branch was retired (config-shm).
        logger.info(
            "[TitanKernel] Spirit-fast shm writer: SHIM mode "
            "(spirit_worker no-ops; Rust titan-inner-spirit-rs owns "
            "inner_spirit_45d.bin) — l0_rust_enabled=true"
        )

    def _write_identity_shm(self) -> None:
        """Microkernel part 2 (S4) — immutable identity shm."""
        import secrets
        import numpy as _np

        from titan_hcl.core.state_registry import IDENTITY

        if not self.registry_bank.is_enabled(IDENTITY):
            logger.info(
                "[TitanKernel] Identity shm writer skipped "
                "(microkernel.shm_identity_enabled=False)")
            return

        # 32B titan_id (UTF-8, NUL-padded)
        tid_bytes = self.titan_id.encode("utf-8")[:32]
        tid_bytes = tid_bytes + b"\x00" * (32 - len(tid_bytes))

        # 32B maker_pubkey (Ed25519 raw; zero-filled if no maker_pubkey)
        mk_bytes = b"\x00" * 32
        if self.soul is not None:
            try:
                maker_pk = getattr(self.soul, "_maker_pubkey", None)
                if maker_pk is not None:
                    raw = bytes(maker_pk)
                    mk_bytes = raw[:32] + b"\x00" * max(0, 32 - len(raw))
            except Exception as e:
                logger.warning(
                    "[TitanKernel] maker_pubkey serialization failed: %s", e)

        # 32B kernel instance nonce — random per boot
        self._kernel_instance_nonce = secrets.token_bytes(32)

        payload = tid_bytes + mk_bytes + self._kernel_instance_nonce  # 96B
        arr = _np.frombuffer(payload, dtype=_np.uint8)
        try:
            self.registry_bank.writer(IDENTITY).write(arr)
            logger.info(
                "[TitanKernel] Identity shm written "
                "(titan_id=%s, maker_pubkey=%s..., kernel_nonce=%s...)",
                self.titan_id,
                mk_bytes[:4].hex(),
                self._kernel_instance_nonce[:4].hex(),
            )
        except Exception as e:
            logger.warning(
                "[TitanKernel] Identity shm write failed: %s", e, exc_info=True)

    def _start_kernel_rpc(self) -> None:
        """Microkernel (S5) — kernel_rpc Unix-socket server."""
        if not self._config.get("microkernel", {}).get(
                "api_process_separation_enabled", False):
            logger.info(
                "[TitanKernel] kernel_rpc skipped "
                "(microkernel.api_process_separation_enabled=False)")
            return

        if not getattr(self, "_plugin_ref", None):
            logger.warning(
                "[TitanKernel] kernel_rpc cannot start — _plugin_ref not set "
                "(TitanHCL.boot() must assign self.kernel._plugin_ref before "
                "calling kernel.boot())")
            return

        from titan_hcl.core.kernel_rpc import KernelRPCServer
        try:
            # Capture the kernel's running asyncio loop so the RPC server
            # can await coroutine results (e.g. network.get_balance) on it
            # rather than spinning up a fresh loop per call.
            try:
                kernel_loop = asyncio.get_running_loop()
            except RuntimeError:
                kernel_loop = None
            self._rpc_server = KernelRPCServer(
                plugin_ref=self._plugin_ref,
                titan_id=self.titan_id,
                exposed_methods=KERNEL_RPC_EXPOSED_METHODS,
                kernel_loop=kernel_loop,
            )
            t = threading.Thread(
                target=self._rpc_server.serve_forever,
                daemon=True,
                name="kernel-rpc-server",
            )
            t.start()
            logger.info(
                "[TitanKernel] kernel_rpc server started "
                "(socket=%s, %d exposed methods)",
                self._rpc_server.sock_path,
                len(KERNEL_RPC_EXPOSED_METHODS))
        except Exception as e:
            logger.warning(
                "[TitanKernel] kernel_rpc start failed: %s", e, exc_info=True)
            self._rpc_server = None

    def _stop_kernel_rpc(self) -> None:
        """Graceful kernel_rpc shutdown — called from kernel.shutdown."""
        rpc = getattr(self, "_rpc_server", None)
        if rpc is not None:
            try:
                rpc.stop()
            except Exception as e:
                logger.warning(
                    "[TitanKernel] kernel_rpc stop error: %s", e)

    # ── Microkernel — Bus IPC broker ────────────────────────

    def _start_bus_socket_broker(self) -> None:
        """Start the bus client connections to the Rust kernel-rs broker."""
        self._start_bus_socket_clients()

    def is_shadow_swap_active(self) -> bool:
        """"""
        with self._shadow_swap_lock:
            return self._shadow_swap_active is not None

    def wait_for_swap_completion(self, timeout: float = 60.0) -> bool:
        """"""
        if not self.is_shadow_swap_active():
            return True
        return self._shadow_swap_done_event.wait(timeout=timeout)

    def bus_broker_stats(self) -> Optional[dict]:
        """return broker.stats() or None if no broker running."""
        broker = getattr(self, "_bus_broker", None)
        if broker is None:
            return None
        try:
            return broker.stats()
        except Exception:  # noqa: BLE001
            return None

    def _stop_bus_socket_broker(self) -> None:
        """Graceful broker shutdown — called from kernel.shutdown."""
        broker = getattr(self, "_bus_broker", None)
        if broker is not None:
            try:
                self.bus.detach_broker()
            except Exception:  # noqa: BLE001
                pass
            try:
                broker.stop(timeout=2.0)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[TitanKernel] bus_socket broker stop error: %s", e)
            self._bus_broker = None
            # Clear env vars so any future fork/spawn after kernel shutdown
            # falls back to legacy mode rather than connecting to a closed sock
            from titan_hcl.core.worker_bus_bootstrap import (
                ENV_BUS_KEYPAIR_PATH,
                ENV_BUS_SOCKET_PATH,
                ENV_BUS_TITAN_ID,
            )
            for k in (ENV_BUS_SOCKET_PATH, ENV_BUS_TITAN_ID, ENV_BUS_KEYPAIR_PATH):
                os.environ.pop(k, None)

    # ── — outbound clients (l0_rust_enabled=true mode) ─────

    def _start_bus_socket_clients(self) -> None:
        """connect plugin to Rust broker per titan_HCL."""
        try:
            identity_secret = self._load_identity_secret_for_bus()
        except Exception as e:
            logger.warning(
                "[TitanKernel] bus_socket clients cannot start — "
                "identity secret unavailable: %s", e, exc_info=True)
            return

        from titan_hcl.core.bus_authkey import derive_bus_authkey
        from titan_hcl.core.bus_socket import BusSocketClient, bus_sock_path
        from titan_hcl.core.worker_bus_bootstrap import (
            ENV_BUS_KEYPAIR_PATH,
            ENV_BUS_SOCKET_PATH,
            ENV_BUS_TITAN_ID,
        )

        try:
            # info is constant b"titan-bus"
            authkey = derive_bus_authkey(identity_secret)
        except Exception as e:
            logger.warning(
                "[TitanKernel] bus_socket clients cannot start — "
                "authkey derivation failed: %s", e, exc_info=True)
            return

        sock_path = bus_sock_path(self.titan_id)
        # single connection. `_bus_clients` is a dict keyed
        # primary name only; aliases are tracked inside BusSocketClient
        # itself (its `_aliases` set, re-fired on reconnect).
        self._bus_clients: dict[str, "BusSocketClient"] = {}
        # Stop event shared by all dispatcher threads — set on shutdown.
        self._bus_clients_stop_event = threading.Event()
        self._bus_client_dispatchers: list[threading.Thread] = []

        # Single primary connection — opens with topics.
        # Aliases (5 in-process names + 11 proxy reply queues) follow below.
        try:
            titan_hcl_client = BusSocketClient(
                titan_id=self.titan_id,
                authkey=authkey,
                name="titan_HCL",
                sock_path=sock_path,
                topics=list(TITAN_HCL_BROADCAST_TOPICS),
                reply_only=False,  # titan_HCL IS a broadcast consumer
            )
            titan_hcl_client.start()
            self._bus_clients["titan_HCL"] = titan_hcl_client
        except Exception as e:  # noqa: BLE001
            logger.error(
                "[TitanKernel] primary bus client 'titan_HCL' failed to "
                "start: %s — outbound publishes will not reach Rust broker",
                e, exc_info=True)
            return

        # Single inbound dispatcher — relays broadcasts + targeted dst=<any
        # alias> messages into the in-process bus. Replaces the 6-thread
        # per-name-connection dispatcher topology.
        t = threading.Thread(
            target=self._bus_client_inbound_dispatcher,
            args=(titan_hcl_client, "titan_HCL"),
            daemon=True,
            name="bus-inbound-titan_HCL",
        )
        t.start()
        self._bus_client_dispatchers.append(t)

        # Attach the canonical client for outbound publishes from plugin code.
        self.bus.attach_client(titan_hcl_client)

        in_process_aliases = tuple(
            n for n in IN_PROCESS_SUBSCRIBER_NAMES if n != "titan_HCL"
        )
        all_aliases = in_process_aliases + KERNEL_PROXY_ALIASES
        for alias in all_aliases:
            try:
                titan_hcl_client.subscribe_alias(alias)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[TitanKernel] alias subscribe '%s' failed: %s",
                    alias, e, exc_info=True)
        logger.info(
            "[TitanKernel] titan_HCL bus client subscribed: %d primary topics + %d in-process aliases + %d proxy aliases = "
            "1 connection",
            len(TITAN_HCL_BROADCAST_TOPICS),
            len(in_process_aliases),
            len(KERNEL_PROXY_ALIASES))

        # Set env vars so Guardian-spawned workers connect to the same
        # Rust broker socket (kept identical to legacy broker path).
        os.environ[ENV_BUS_SOCKET_PATH] = str(sock_path)
        os.environ[ENV_BUS_TITAN_ID] = self.titan_id
        os.environ[ENV_BUS_KEYPAIR_PATH] = str(self.soul.wallet_path)

        logger.info(
            "[TitanKernel] bus_socket client started (SPEC §9.B compliant: "
            "1 connection × %d names) on %s",
            1 + len(all_aliases), sock_path)

    def _bus_client_inbound_dispatcher(
        self, client, client_name: str,
    ) -> None:
        """Drain titan_HCL's inbound queue → inject into in-process bus."""
        from queue import Empty as QueueEmpty

        sq = client.inbound_queue()
        # Echo prevention set — primary name + all known aliases. Workers
        # publishing dst="<alias>" would echo back to us; drop those.
        plugin_names = frozenset(IN_PROCESS_SUBSCRIBER_NAMES) | frozenset(KERNEL_PROXY_ALIASES)
        stop_evt = self._bus_clients_stop_event

        while not stop_evt.is_set():
            try:
                msg = sq.get(timeout=0.5)
            except QueueEmpty:
                continue
            except Exception:  # noqa: BLE001
                # Client closed mid-get; loop checks stop_evt next iteration.
                continue

            if not isinstance(msg, dict):
                continue

            # Echo prevention — drop self-published messages.
            src = msg.get("src", "")
            if src in plugin_names:
                continue

            try:
                self.bus.publish_in_process(msg)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "[TitanKernel] bus client '%s' dispatcher: "
                    "publish_in_process raised", client_name)

    def _stop_bus_socket_clients(self) -> None:
        """Graceful client shutdown — called from kernel.shutdown."""
        clients = getattr(self, "_bus_clients", None)
        if not clients:
            return
        stop_evt = getattr(self, "_bus_clients_stop_event", None)
        if stop_evt is not None:
            stop_evt.set()
        try:
            self.bus.detach_client()
        except Exception:  # noqa: BLE001
            pass
        for name, client in clients.items():
            try:
                client.stop(timeout=2.0)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "[TitanKernel] bus client '%s' stop error: %s", name, e)
        # Join dispatchers (daemons; short join to avoid shutdown stall)
        for t in getattr(self, "_bus_client_dispatchers", []):
            try:
                t.join(timeout=0.5)
            except Exception:  # noqa: BLE001
                pass
        self._bus_clients = {}
        self._bus_client_dispatchers = []
        from titan_hcl.core.worker_bus_bootstrap import (
            ENV_BUS_KEYPAIR_PATH,
            ENV_BUS_SOCKET_PATH,
            ENV_BUS_TITAN_ID,
        )
        for k in (ENV_BUS_SOCKET_PATH, ENV_BUS_TITAN_ID, ENV_BUS_KEYPAIR_PATH):
            os.environ.pop(k, None)
        logger.info("[TitanKernel] bus_socket clients stopped")

    def _load_identity_secret_for_bus(self) -> bytes:
        """Read the identity keypair file and return the 32-byte Ed25519 secret_seed for HKDF input."""
        if self.soul is None or not getattr(self.soul, "wallet_path", None):
            raise RuntimeError("soul not booted; identity wallet path unavailable")
        import json as _json
        from pathlib import Path as _Path
        path = _Path(self.soul.wallet_path)
        if not path.exists():
            raise FileNotFoundError(f"identity keypair file not found: {path}")
        data = _json.loads(path.read_text())
        if not isinstance(data, list) or len(data) == 0:
            raise ValueError(f"identity keypair file shape unexpected: {path}")
        full = bytes(int(b) & 0xFF for b in data)
        if len(full) == 32:
            return full
        if len(full) == 64:
            return full[:32]
        raise ValueError(
            f"identity keypair length {len(full)} unrecognized "
            f"(expected 32-byte seed or 64-byte Solana keypair)")


    # ------------------------------------------------------------------
    # SOL balance publisher (M1-H4) — periodic fetch + bus emit
    # ------------------------------------------------------------------
    def _start_balance_publisher(self) -> None:
        """Background thread: fetch SOL balance every 60s + publish SOLANA_BALANCE_UPDATED on the bus. The balance value
        is written SHM-direct into the `network_state.bin` slot ( single-writer = network_state writer in
        monitor_tick); the bus event is retained for cross-process consumers that need a change-edge (e.g. metabolism
        tier re-evaluation).
        """
        if self._limbo_mode or self.network is None:
            logger.info(
                "[BalancePublisher] skipped — limbo mode (no network client)")
            return

        self._balance_publisher_stop = threading.Event()

        first_delay_s = float(self._config.get("microkernel", {}).get(
            "balance_publisher_first_delay_s", 30.0))
        publish_interval_s = float(self._config.get("microkernel", {}).get(
            "balance_publisher_interval_s", 60.0))

        # Boot-prime fires INSIDE the publisher thread (below) so its
        # publish has thread-startup latency (~few ms) rather than blocking
        # this synchronous boot path.

        def _balance_loop():
            try:
                self._prime_balance_from_anchor_state()
            except Exception as _prime_err:  # noqa: BLE001
                logger.warning(
                    "[BalancePublisher] boot-prime from anchor_state.json "
                    "failed (non-fatal): %s. /status will return "
                    "sol_balance=0.0 until first fetch in ~%.0fs.",
                    _prime_err, first_delay_s)

            # Delayed first publish — let api_subprocess
            # uvicorn fully come up before the kernel→api bus traffic
            # spike of a sync solana RPC + bus.publish + queue put.
            if first_delay_s > 0:
                if self._balance_publisher_stop.wait(first_delay_s):
                    return  # stopped during delay
            try:
                from solana.rpc.api import Client as SolanaClient
            except Exception as e:
                logger.warning(
                    "[BalancePublisher] solana SDK unavailable: %s", e)
                return
            net_cfg = self._config.get("network", {})
            rpc_url = (
                net_cfg.get("premium_rpc_url")
                or (net_cfg.get("public_rpc_urls") or [
                    "https://api.mainnet-beta.solana.com"])[0]
            )
            client = SolanaClient(rpc_url)
            pubkey = None
            try:
                pubkey = self.network.pubkey()
            except Exception:
                pubkey = getattr(self.network, "_pubkey", None)
            if pubkey is None:
                logger.warning(
                    "[BalancePublisher] no pubkey on network client — "
                    "publisher exiting")
                return
            # First fetch after the boot-stabilization delay.
            self._publish_balance_once(client, pubkey)
            while not self._balance_publisher_stop.wait(publish_interval_s):
                self._publish_balance_once(client, pubkey)

        t = threading.Thread(
            target=_balance_loop, daemon=True, name="balance-publisher")
        t.start()
        self._balance_publisher_thread = t
        logger.info(
            "[BalancePublisher] started — first publish in %.0fs, then every "
            "%.0fs (sync solana client)",
            first_delay_s, publish_interval_s)

    def _prime_balance_from_anchor_state(self) -> None:
        """Boot-prime: load last-known `sol_balance` from anchor_state.json and publish it as SOLANA_BALANCE_UPDATED so
        consumers see a real value during the first_delay_s + RPC-latency window.
        """
        import json
        import os

        # data_dir resolved via config (same pattern as other state files).
        # No state-file lookup → assume default project-root data dir.
        anchor_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))),
            "data", "anchor_state.json")
        if not os.path.exists(anchor_path):
            logger.info(
                "[BalancePublisher] boot-prime skipped — %s does not exist "
                "(fresh install or anchor never fired). /status will return "
                "sol_balance=0.0 until first fetch.",
                anchor_path)
            return
        try:
            with open(anchor_path, "r", encoding="utf-8") as f:
                state = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise RuntimeError(
                f"anchor_state.json unreadable/malformed: {e!r}") from e
        bal = state.get("sol_balance")
        if not isinstance(bal, (int, float)):
            logger.info(
                "[BalancePublisher] boot-prime skipped — sol_balance field "
                "in anchor_state.json is %r (not numeric)", bal)
            return
        bal_float = float(bal)
        payload = {"balance": bal_float}
        self.bus.publish(make_msg(
            SOLANA_BALANCE_UPDATED, "kernel", "all", payload))
        ts = state.get("last_anchor_time")
        age_s = (time.time() - ts) if isinstance(ts, (int, float)) else None
        logger.info(
            "[BalancePublisher] boot-primed sol_balance=%.6f from "
            "anchor_state.json (age=%s) — published SOLANA_BALANCE_UPDATED; "
            "first RPC fetch in %.0fs will refresh",
            bal_float,
            f"{age_s:.0f}s" if age_s is not None else "unknown",
            float(self._config.get("microkernel", {}).get(
                "balance_publisher_first_delay_s", 30.0)))

    def _publish_balance_once(self, client, pubkey) -> None:
        """One sync balance fetch + bus publish. Wrapped for try/except."""
        try:
            resp = client.get_balance(pubkey)
            lamports = getattr(resp, "value", 0) or 0
            balance = float(lamports) / 1_000_000_000
            payload = {"balance": balance}
            self.bus.publish(make_msg(
                SOLANA_BALANCE_UPDATED, "kernel", "all", payload))
            try:
                if self.network is not None:
                    import time as _t
                    self.network._balance_cache = balance
                    self.network._balance_cache_ts = _t.time()
                    self.network._network_available = True
            except Exception:
                pass
        except Exception as e:
            rpc_endpoint = getattr(client, "_provider", None)
            rpc_endpoint = getattr(rpc_endpoint, "endpoint_uri",
                                   getattr(client, "endpoint_uri", "?"))
            logger.warning(
                "[BalancePublisher] fetch/publish failed (rpc=%s): %s(%r)",
                rpc_endpoint, type(e).__name__, e)

    def _stop_balance_publisher(self) -> None:
        evt = getattr(self, "_balance_publisher_stop", None)
        if evt is not None:
            evt.set()


    @property
    def config(self) -> dict:
        """Read-only view of the loaded config."""
        return self._config

    @property
    def titan_id(self) -> str:
        """"""
        return self._titan_id

    @property
    def limbo_mode(self) -> bool:
        """True when no keypair could be resolved — degraded operation."""
        return self._limbo_mode

    # ------------------------------------------------------------------
    # Microkernel — Shadow Core Swap
    # ------------------------------------------------------------------

    @property
    def kernel_version(self) -> str:
        """Short identifier for the kernel code currently running."""
        cached = getattr(self, "_kernel_version_cache", None)
        if cached:
            return cached
        version = "unknown"
        try:
            import subprocess
            here = os.path.dirname(__file__)
            result = subprocess.run(
                ["git", "rev-parse", "--short=8", "HEAD"],
                cwd=here, capture_output=True, text=True, timeout=2,
            )
            if result.returncode == 0:
                version = result.stdout.strip() or "unknown"
        except Exception as e:
            logger.debug("[TitanKernel] kernel_version git lookup failed: %s", e)
        self._kernel_version_cache = version
        return version

    def dump_heap(self, top_types: int = 30, top_containers: int = 20) -> dict:
        """Live heap snapshot of the parent (kernel) process."""
        from titan_hcl.core.profiler import take_heap_snapshot
        snap = take_heap_snapshot(top_types=top_types,
                                   top_containers=top_containers)
        snap["pid"] = os.getpid()
        snap["process"] = "parent"
        return snap

    def dump_tracemalloc(self, top_n: int = 30,
                         key_type: str = "filename",
                         diff: bool = True) -> dict:
        """Live tracemalloc snapshot of the parent (kernel) process."""
        import tracemalloc as _tm
        result: dict = {
            "pid": os.getpid(),
            "process": "parent",
            "tracemalloc_active": _tm.is_tracing(),
        }
        if not _tm.is_tracing():
            result["error"] = ("tracemalloc not running — set "
                                "[profiling] tracemalloc_enabled=true + restart")
            return result
        # `_profiling_collector` is set on the plugin, not kernel; locate it
        # via the parent process's plugin_ref (set when kernel_rpc started).
        collector = None
        plugin_ref = getattr(self, "_plugin_ref", None)
        if plugin_ref is not None:
            collector = getattr(plugin_ref, "_profiling_collector", None)
        if collector is None:
            # Fall back to ad-hoc snapshot (no diff baseline available)
            snap = _tm.take_snapshot()
            stats = snap.statistics(key_type)
            result["fallback"] = "no _profiling_collector — boot-time baseline missing"
            result["top"] = [
                {"file": str(s.traceback), "size_mb": round(s.size / 1048576, 2),
                 "size_bytes": s.size, "count": s.count}
                for s in stats[:top_n]
            ]
            return result
        if diff:
            result["diff"] = collector.get_diff_stats(n=top_n, key_type=key_type)
        else:
            result["top"] = collector.get_top_stats(n=top_n, key_type=key_type)
        result["summary"] = collector.get_summary()
        return result

    def dump_thread_inventory(self) -> dict:
        """Live thread inventory of the parent (kernel) process."""
        import threading as _threading
        threads = list(_threading.enumerate())
        rows = []
        by_prefix: dict[str, int] = {}
        for t in threads:
            name = t.name or "<unnamed>"
            rows.append({
                "name": name,
                "ident": t.ident,
                "daemon": bool(t.daemon),
                "alive": t.is_alive(),
            })
            prefix = name
            for sep in ("-", ":", "_"):
                if sep in prefix:
                    head, _, tail = prefix.rpartition(sep)
                    if len(tail) >= 6 and all(
                            c in "0123456789abcdef" for c in tail.lower()):
                        prefix = head
                    break
            by_prefix[prefix] = by_prefix.get(prefix, 0) + 1
        return {
            "pid": os.getpid(),
            "process": "parent",
            "total": len(rows),
            "threads": rows,
            "by_prefix": dict(sorted(
                by_prefix.items(), key=lambda kv: -kv[1])),
        }

    def hibernate_runtime(
        self,
        event_id: str,
        snapshot_path: Optional[str] = None,
    ) -> str:
        """Serialize kernel runtime state to disk for a shadow swap."""
        from titan_hcl.core import shadow_protocol as sp

        # ── Collect snapshot fields ──
        soul_gen = 0
        if self.soul is not None:
            soul_gen = int(getattr(self.soul, "current_gen", 0) or 0)

        # Registry seqs (informational — shadow re-opens same /dev/shm files
        # so seqs naturally continue. Dict captured for diagnostics).
        registry_seqs: dict[str, int] = {}
        bank = getattr(self, "registry_bank", None)
        if bank is not None:
            for name, writer in getattr(bank, "_writers", {}).items():
                seq = getattr(writer, "_seq", None)
                if seq is None:
                    seq = getattr(writer, "last_seq", 0)
                try:
                    registry_seqs[name] = int(seq)
                except (TypeError, ValueError):
                    registry_seqs[name] = 0

        # Guardian module roster — capture names so shadow can verify superset
        guardian_modules: list[str] = []
        if self.guardian is not None:
            modules_dict = getattr(self.guardian, "_modules", None)
            if modules_dict:
                guardian_modules = sorted(modules_dict.keys())

        # Bus subscriber count — informational; shadow re-subscribes on boot.
        bus_subscriber_count = 0
        if self.bus is not None:
            subs = getattr(self.bus, "_subscribers", {})
            bus_subscriber_count = sum(len(v) for v in subs.values())

        snap = sp.RuntimeSnapshot(
            kernel_version=self.kernel_version,
            soul_current_gen=soul_gen,
            titan_id=self._titan_id,
            registry_seqs=registry_seqs,
            guardian_modules=guardian_modules,
            bus_subscriber_count=bus_subscriber_count,
            written_at=time.time(),
            event_id=event_id,
        )

        # ── Serialize ──
        if snapshot_path is None:
            target = sp.default_snapshot_path()
        else:
            from pathlib import Path
            target = Path(snapshot_path)
        path_written = sp.serialize_snapshot(snap, target)

        logger.info(
            "[TitanKernel] hibernate_runtime: event_id=%s kernel_version=%s "
            "soul_gen=%d titan_id=%s modules=%d registries=%d bus_subs=%d → %s",
            event_id[:8], snap.kernel_version, soul_gen, self._titan_id,
            len(guardian_modules), len(registry_seqs), bus_subscriber_count,
            path_written,
        )
        return str(path_written)

    def restore_from_snapshot(
        self,
        snapshot_path: str,
        *,
        max_age_seconds: float = 300.0,
    ) -> dict:
        """Verify a runtime snapshot at boot time (--restore-from)."""
        from titan_hcl.core import shadow_protocol as sp

        try:
            snap = sp.deserialize_snapshot(snapshot_path)
        except FileNotFoundError:
            logger.warning(
                "[TitanKernel] restore_from_snapshot: file not found at %s — "
                "continuing clean boot", snapshot_path,
            )
            return {"verified": False, "reason": "file_not_found", "event_id": ""}
        except Exception as e:
            logger.warning(
                "[TitanKernel] restore_from_snapshot: deserialize failed (%s) — "
                "continuing clean boot", e,
            )
            return {"verified": False, "reason": f"deserialize_error:{e}", "event_id": ""}

        # Compat check — collect target's module roster
        target_modules: list[str] = []
        if self.guardian is not None:
            target_modules = sorted(getattr(self.guardian, "_modules", {}).keys())

        ok, reason = sp.verify_compatible(
            snap,
            target_titan_id=self._titan_id,
            target_modules=target_modules,
            max_age_seconds=max_age_seconds,
        )

        if ok:
            logger.info(
                "[TitanKernel] restore_from_snapshot: VERIFIED event_id=%s "
                "kernel_version_from=%s soul_gen_from=%d age=%.1fs",
                snap.event_id[:8], snap.kernel_version, snap.soul_current_gen,
                time.time() - snap.written_at,
            )
        else:
            logger.warning(
                "[TitanKernel] restore_from_snapshot: REFUSED event_id=%s reason=%s — "
                "continuing clean boot (orchestrator should detect via missing SYSTEM_RESUMED)",
                snap.event_id[:8] if snap.event_id else "?", reason,
            )

        return {
            "verified": ok,
            "reason": reason,
            "event_id": snap.event_id,
            "kernel_version_from": snap.kernel_version,
            "soul_gen_from": snap.soul_current_gen,
            "age_seconds": time.time() - snap.written_at,
        }

    def shadow_swap_orchestrate(self, reason: str = "manual",
                                grace: float = 120.0,
                                b2_1_forced: bool = False) -> dict:
        """KICKOFF entrypoint for the shadow swap protocol."""
        logger.warning(
            "[TitanKernel] shadow_swap_orchestrate refused — Rust kernel has no "
            "BUS_HANDOFF yet; use systemd restart instead.")
        return {
            "outcome": "error",
            "failure_reason": "l0_rust_enabled_shadow_swap_unsupported",
            "phase": "preflight",
            "event_id": "",
            "elapsed_seconds": 0.0,
        }

        # Flag check — refuse if shadow_swap_enabled is false (default)
        flag = (self._config.get("microkernel", {})
                            .get("shadow_swap_enabled", False))
        if not bool(flag):
            return {
                "outcome": "error",
                "failure_reason": "shadow_swap_enabled_flag_off",
                "phase": "preflight",
                "event_id": "",
                "elapsed_seconds": 0.0,
            }

        # Thread-safe single-active-swap guard
        if not hasattr(self, "_shadow_swap_lock"):
            self._shadow_swap_lock = threading.Lock()
            self._shadow_swap_active = None  # event_id of running swap
            self._shadow_swap_progress = {}  # event_id → live progress dict
            self._shadow_swap_history = {}   # event_id → final result

        with self._shadow_swap_lock:
            if self._shadow_swap_active:
                return {
                    "outcome": "error",
                    "failure_reason": "another_swap_active",
                    "active_event_id": self._shadow_swap_active,
                    "phase": "preflight",
                    "event_id": "",
                }
            from titan_hcl.core import shadow_protocol as _sp
            event_id = _sp.new_event_id()
            self._shadow_swap_active = event_id
            self._shadow_swap_done_event.clear()
            self._shadow_swap_progress[event_id] = {
                "event_id": event_id,
                "outcome": "running",
                "phase": "preflight",
                "reason": reason,
                "started_at": time.time(),
                "elapsed_seconds": 0.0,
            }

        def _run_swap():
            try:
                from titan_hcl.core.shadow_orchestrator import orchestrate_shadow_swap
                result = orchestrate_shadow_swap(
                    self, reason=reason, grace=grace, event_id=event_id,
                    b2_1_forced=b2_1_forced,
                )
                with self._shadow_swap_lock:
                    self._shadow_swap_history[event_id] = result
                    # Keep only last 5 in memory; full history is in audit jsonl
                    if len(self._shadow_swap_history) > 5:
                        oldest = sorted(
                            self._shadow_swap_history.keys(),
                            key=lambda k: self._shadow_swap_history[k].get("started_at", 0),
                        )[0]
                        self._shadow_swap_history.pop(oldest, None)
            except Exception as e:
                logger.exception("[shadow_swap] background thread crashed: %s", e)
                with self._shadow_swap_lock:
                    self._shadow_swap_history[event_id] = {
                        "event_id": event_id, "outcome": "error",
                        "failure_reason": f"thread_crashed:{e}",
                        "phase": "?", "started_at": time.time(),
                    }
            finally:
                with self._shadow_swap_lock:
                    if self._shadow_swap_active == event_id:
                        self._shadow_swap_active = None
                    self._shadow_swap_progress.pop(event_id, None)
                self._shadow_swap_done_event.set()

        thread = threading.Thread(
            target=_run_swap, daemon=False,
            name=f"shadow-swap-{event_id[:8]}",
        )
        thread.start()

        # Return kickoff result immediately — caller polls for progress.
        return {
            "event_id": event_id,
            "outcome": "started",
            "phase": "preflight",
            "reason": reason,
            "started_at": time.time(),
            "elapsed_seconds": 0.0,
            "poll_endpoint": "/maker/upgrade-status",
        }

    def shadow_swap_status(self, event_id: str = "") -> dict:
        """read live progress / final result of a shadow swap."""
        if not hasattr(self, "_shadow_swap_lock"):
            return {"outcome": "no_swaps_yet", "history": []}

        with self._shadow_swap_lock:
            active = self._shadow_swap_active
            if event_id:
                if event_id in self._shadow_swap_progress:
                    return dict(self._shadow_swap_progress[event_id])
                if event_id in self._shadow_swap_history:
                    return dict(self._shadow_swap_history[event_id])
                return {"outcome": "not_found", "event_id": event_id}
            # No event_id — return current active OR last completed
            if active and active in self._shadow_swap_progress:
                return dict(self._shadow_swap_progress[active])
            if self._shadow_swap_history:
                last_eid = max(
                    self._shadow_swap_history.keys(),
                    key=lambda k: self._shadow_swap_history[k].get("started_at", 0),
                )
                return dict(self._shadow_swap_history[last_eid])
            return {"outcome": "no_swaps_yet"}

    # ------------------------------------------------------------------
    # Static helpers (lifted from TitanCore for verbatim semantics)
    # ------------------------------------------------------------------

    @staticmethod
    def _load_full_config() -> dict:
        """Load the full merged Titan config (config.toml + ~/.titan/secrets.toml)."""
        return load_titan_params()

    def _resolve_wallet(self, wallet_path: str) -> Optional[str]:
        """Resolve wallet keypair (lifted from TitanCore._resolve_wallet)."""
        enc_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "..", "data", "soul_keypair.enc")
        )
        if os.path.exists(enc_path):
            try:
                from titan_hcl.utils.crypto import decrypt_for_machine
                with open(enc_path, "rb") as f:
                    encrypted = f.read()
                key_bytes = decrypt_for_machine(encrypted)
                import json
                runtime_path = os.path.join(
                    os.path.dirname(__file__), "..", "..", "data", "runtime_keypair.json"
                )
                with open(runtime_path, "w") as f:
                    json.dump(list(key_bytes), f)
                logger.info("[TitanKernel] Warm reboot: hardware-bound keypair decrypted.")
                return runtime_path
            except Exception as e:
                logger.warning("[TitanKernel] Hardware-bound keypair failed: %s", e)

        if os.path.exists(wallet_path):
            return wallet_path

        genesis_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "..", "data", "genesis_record.json")
        )
        if os.path.exists(genesis_path):
            return None

        logger.info("[TitanKernel] No keypair at %s — degraded mode.", wallet_path)
        return wallet_path
