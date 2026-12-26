"""titan_hcl/core/plugin.py — TitanHCL (L1-L3 coordinator)."""
import asyncio
import logging
import os
import time
from typing import Optional

from titan_hcl.bus import (
    ACTION_RESULT,
    AGENCY_READY,
    AGENCY_STATS,
    ASSESSMENT_STATS,
    EPOCH_TICK,
    IMPULSE,
    OUTER_OBSERVATION,
    make_msg,
)
from titan_hcl.core.kernel import TitanKernel
from titan_hcl.guardian_hcl import ModuleSpec
from titan_hcl.supervision import (
    Dependency,
    DependencyAction,
    DependencyKind,
    DependencySeverity,
)
from titan_hcl.utils.silent_swallow import swallow_warn
from titan_hcl import bus

logger = logging.getLogger(__name__)


# PERSISTENCE_BY_DESIGN: TitanHCL._proxies / _agency / _*_mode fields
# are runtime bootstrap state — constructed from kernel + config at boot.
# Proxy objects are not self-owned state to persist.
class TitanHCL:
    """L1-L3 Coordinator — owns proxies, agency, observatory, agno, dream inbox."""

    def __init__(self, kernel: TitanKernel):
        self.kernel = kernel

        # ── Proxy stubs (populated by _create_proxies during boot) ──
        self._proxies: dict[str, object] = {}

        # ── Agency Module (Step 7) ─────────────────────────────────
        self._agency = None
        self._agency_assessment = None
        self._interface_advisor_reader = None

        self._output_verifier = None
        _ov_subproc_enabled = bool(
            kernel.config.get("microkernel", {}).get(
                "a8_output_verifier_subprocess_enabled", False))
        if _ov_subproc_enabled:
            try:
                from titan_hcl.proxies.output_verifier_proxy import OutputVerifierProxy
                self._output_verifier = OutputVerifierProxy(self.bus)
                logger.info("[TitanHCL] OutputVerifier using subprocess proxy "
                            "(A.8.3 flag enabled)")
            except Exception as _ovg_err:
                logger.warning("[TitanHCL] OutputVerifierProxy init failed: %s",
                               _ovg_err)
        else:
            try:
                from titan_hcl.logic.output_verifier import OutputVerifier
                _tc_dir = os.path.join("data", "timechain")
                _titan_id = kernel.config.get("info_banner", {}).get("titan_id") or kernel.titan_id
                _wallet_path = kernel.config.get("network", {}).get(
                    "wallet_keypair_path", "data/titan_identity_keypair.json")
                self._output_verifier = OutputVerifier(
                    titan_id=_titan_id, data_dir=_tc_dir, keypair_path=_wallet_path)
            except Exception as _ovg_err:
                logger.warning("[TitanHCL] OutputVerifier init failed: %s", _ovg_err)

        # ── State ────────────────────────────────────────────────────
        self._last_execution_mode = "Shadow"
        self._is_meditating = False
        self._background_tasks_started = False
        self._observatory_app = None
        self._agent = None

        self._social_x_gateway_reader = None


        # EventBus / ObservatoryDB — populated by boot()
        self.event_bus = None
        self._observatory_db = None

        self._inner_perception = None

        self._outer_spirit_history = None

        logger.info(
            "[TitanHCL] Coordinator constructed (kernel_id=%s, limbo=%s)",
            kernel.titan_id, kernel.limbo_mode,
        )


    @property
    def bus(self):
        return self.kernel.bus

    @property
    def guardian(self):
        return self.kernel.guardian


    @property
    def registry_bank(self):
        return self.kernel.registry_bank

    @property
    def soul(self):
        return self.kernel.soul

    @property
    def network(self):
        return self.kernel.network

    @property
    def disk_health(self):
        return self.kernel.disk_health

    @property
    def bus_health(self):
        return self.kernel.bus_health

    @property
    def _full_config(self):
        """Legacy name preserved so _register_modules / _wire_* methods that reference `self._full_config` work verbatim
        when lifted from v5_core.py. New code should prefer `self.kernel.config`.
        """
        return self.kernel.config

    @property
    def _limbo_mode(self):
        return self.kernel.limbo_mode

    @property
    def _start_time(self):
        """Legacy name — used by any code that previously read TitanCore._start_time for uptime calculations."""
        return self.kernel._start_time


    @property
    def memory(self):
        """Lazy access — returns proxy or None."""
        return self._proxies.get("memory")

    @property
    def metabolism(self):
        return self._proxies.get("metabolism")

    @property
    def mood_engine(self):
        return self._proxies.get("mood_engine")


    @property
    def consciousness(self):
        return self._proxies.get("consciousness")

    @property
    def social_graph(self):
        return self._proxies.get("social_graph")

    @property
    def social(self):
        return self._proxies.get("social")

    @property
    def studio(self):
        return self._proxies.get("studio")

    @property
    def maker_engine(self):
        return self._proxies.get("maker_engine")

    @property
    def sage_researcher(self):
        return self._proxies.get("sage_researcher")

    # ------------------------------------------------------------------
    # Module Registration — lifted verbatim from v5_core.py:317-696
    # ------------------------------------------------------------------


    # ------------------------------------------------------------------
    # Proxy Creation — lifted verbatim from v5_core.py:697-735
    # ------------------------------------------------------------------

    def _create_proxies(self) -> None:
        """Create proxy objects that bridge V2 API calls to V3 bus-supervised modules."""
        from titan_hcl.proxies.memory_proxy import MemoryProxy
        from titan_hcl.proxies.llm_proxy import LLMProxy
        from titan_hcl.proxies.mind_proxy import MindProxy
        from titan_hcl.proxies.body_proxy import BodyProxy
        from titan_hcl.proxies.media_proxy import MediaProxy
        from titan_hcl.proxies.timechain_proxy import TimechainProxy
        from titan_hcl.proxies.social_graph_proxy import SocialGraphProxy
        from titan_hcl.proxies.agno_proxy import AgnoProxy
        from titan_hcl.api.shm_reader_bank import ShmReaderBank

        # Lazy modules — start on first use
        self._proxies["memory"] = MemoryProxy(self.bus, self.guardian)
        self._proxies["llm"] = LLMProxy(self.bus, self.guardian)

        # Always-on modules — already started by Guardian
        self._proxies["mind"] = MindProxy(self.bus, self.guardian)
        self._proxies["body"] = BodyProxy(self.bus, self.guardian)
        # ShmReaderBank is the trinity composer post-Phase- (no proxy)
        self._shm_reader_bank = ShmReaderBank()

        # Media module (lazy — starts on first use)
        self._proxies["media"] = MediaProxy(self.bus, self.guardian)

        # TimeChain v2 Consumer API proxy
        self._proxies["timechain"] = TimechainProxy(self.bus, self.guardian)

        # V2-compatible aliases (so dashboard/agent code finds what it expects)
        self._proxies["mood_engine"] = self._proxies["mind"]  # mind proxy has get_mood_label()
        self._proxies["social_graph"] = SocialGraphProxy(self.bus, self.guardian)

        self._proxies["agno"] = AgnoProxy(self.bus, request_timeout_s=90.0)

        self._wire_metabolism()
        self._wire_meditation()
        self._wire_life_force()
        self._wire_studio()
        self._wire_social()

        logger.info("[TitanHCL] Created %d proxies", len(self._proxies))

    # ------------------------------------------------------------------
    # V2 Subsystem wiring — lifted verbatim from v5_core.py:737-869
    # ------------------------------------------------------------------

    def _wire_metabolism(self) -> None:
        """Install MetabolismProxy in self._proxies['metabolism']."""
        try:
            from titan_hcl.proxies.metabolism_proxy import MetabolismProxy
            self._proxies["metabolism"] = MetabolismProxy(
                bus=self.bus, guardian=self.guardian,
            )
            logger.info(
                "[TitanHCL] MetabolismProxy installed (MetabolismController now hosted in metabolism_worker subprocess)")
        except Exception as e:
            logger.warning(
                "[TitanHCL] MetabolismProxy wiring failed: %s", e,
                exc_info=True)

    def _wire_meditation(self) -> None:
        """Install MeditationProxy in self._proxies['meditation']."""
        try:
            from titan_hcl.proxies.meditation_proxy import MeditationProxy
            self._proxies["meditation"] = MeditationProxy(
                bus=self.bus, guardian=self.guardian,
            )
            logger.info(
                "[TitanHCL] MeditationProxy installed (meditation_tracker + driver + watchdog + orchestrator now hosted in "
                "meditation_worker subprocess)")
        except Exception as e:
            logger.warning(
                "[TitanHCL] MeditationProxy wiring failed: %s", e,
                exc_info=True)

    def _wire_life_force(self) -> None:
        """Install LifeForceProxy in self._proxies['life_force']."""
        try:
            from titan_hcl.proxies.life_force_proxy import LifeForceProxy
            self._proxies["life_force"] = LifeForceProxy(
                bus=self.bus, guardian=self.guardian,
            )
            logger.info(
                "[TitanHCL] LifeForceProxy installed (LifeForceEngine now hosted in life_force_worker subprocess)")
        except Exception as e:
            logger.warning(
                "[TitanHCL] LifeForceProxy wiring failed: %s", e,
                exc_info=True)


    def _wire_studio(self) -> None:
        """Install StudioProxy in self._proxies['studio']."""
        try:
            from titan_hcl.proxies.studio_proxy import StudioProxy
            self._proxies["studio"] = StudioProxy(
                bus=self.bus, guardian=self.guardian,
            )
            logger.info(
                "[TitanHCL] StudioProxy installed (StudioCoordinator now hosted in studio_worker subprocess)")
        except Exception as e:
            logger.warning(
                "[TitanHCL] StudioProxy wiring failed: %s", e,
                exc_info=True)

    def _wire_social(self) -> None:
        """Wire SocialManager in Core (degraded mode — no API keys, but structure in place)."""
        try:
            from titan_hcl.expressive.social import SocialManager
            sage_cfg = self._full_config.get("stealth_sage", {})
            social_graph = self._proxies.get("social_graph")
            social = SocialManager(
                metabolism_client=self._proxies.get("metabolism"),
                mood_engine=self._proxies.get("mood_engine"),
                memory=self._proxies.get("memory"),
                stealth_sage_config=sage_cfg,
                social_graph=social_graph,
            )
            # Wire dry-run mode from endurance config
            endurance_cfg = self._full_config.get("endurance", {})
            if endurance_cfg.get("social_dry_run", True):
                social._dry_run = True
                social._dry_run_log = endurance_cfg.get(
                    "social_dry_run_log", "./data/logs/social_dry_run.log"
                )
            self._proxies["social"] = social
            logger.info("[TitanHCL] SocialManager wired (dry_run=%s)", social._dry_run)
        except Exception as e:
            logger.warning("[TitanHCL] SocialManager wiring failed: %s", e)

    # ------------------------------------------------------------------
    # Observatory API (reuses existing V2 create_app)
    # ------------------------------------------------------------------

    def _create_observatory_app(self, api_cfg: dict):
        """Create the Observatory FastAPI app synchronously."""
        try:
            from titan_hcl.api import create_app
            app = create_app(self, self.event_bus, api_cfg)
            self._observatory_app = app
            return app
        except Exception as e:
            logger.warning("[TitanHCL] Observatory app creation failed: %s", e)
            return None

    async def _start_observatory(self, api_cfg: dict):
        """Launch the Observatory API server."""
        try:
            import uvicorn
            app = self._observatory_app
            if app is None:
                return
            host = api_cfg.get("host", "0.0.0.0")
            env_port = os.environ.get("TITAN_API_PORT")
            port = int(env_port) if env_port else int(api_cfg.get("port", 7777))
            uvi_config = uvicorn.Config(
                app=app, host=host, port=port, log_level="info", access_log=False,
            )
            self._uvicorn_server = uvicorn.Server(uvi_config)
            await self._uvicorn_server.serve()
        except SystemExit:
            logger.warning("[TitanHCL] Observatory could not bind port")
        except Exception as e:
            logger.warning("[TitanHCL] Observatory failed: %s", e)

    def reload_api(self) -> dict:
        """Hot-reload API routes by rebuilding the FastAPI app and swapping it."""
        try:
            from titan_hcl.api import reload_api_app
            old_app = self._observatory_app
            new_app = reload_api_app(old_app)
            self._observatory_app = new_app

            # Swap the app in the running uvicorn server
            if hasattr(self, '_uvicorn_server') and self._uvicorn_server:
                self._uvicorn_server.config.app = new_app
                # Also update the loaded_app which uvicorn uses for serving
                if hasattr(self._uvicorn_server, 'config'):
                    self._uvicorn_server.config.loaded_app = new_app

            logger.info("[TitanHCL] API hot-reloaded — routes updated, server continuous")
            return {"status": "ok", "reloaded": True}
        except Exception as e:
            logger.error("[TitanHCL] API reload failed: %s", e)
            return {"status": "error", "error": str(e)}

    # ------------------------------------------------------------------
    # Agency Module (Step 7)
    # ------------------------------------------------------------------

    def _boot_reflex_collector(self) -> None:
        """Initialize the Sovereign Reflex Collector with executors."""
        try:
            from titan_hcl.logic.reflex_executors import register_reflex_executors
            from titan_hcl.params import get_params

            reflex_cfg = get_params("reflexes")

            _reflex_subproc_enabled = bool(
                self._full_config.get("microkernel", {}).get(
                    "a8_reflex_subprocess_enabled", False))
            if _reflex_subproc_enabled:
                from titan_hcl.proxies.reflex_proxy import ReflexProxy
                self.reflex_collector = ReflexProxy(self.bus, reflex_cfg)
                logger.info(
                    "[TitanHCL] ReflexCollector using subprocess proxy "
                    "(A.8.5 flag enabled)")
            else:
                from titan_hcl.logic.reflexes import ReflexCollector
                self.reflex_collector = ReflexCollector(reflex_cfg)

            # Register executors — they wrap existing subsystems. Works
            # on both ReflexCollector + ReflexProxy (proxy inherits
            # register_executor + _executors from base).
            count = register_reflex_executors(self.reflex_collector, self)
            logger.info("[TitanHCL] ReflexCollector booted: %d executors, threshold=%.2f",
                        count, self.reflex_collector.fire_threshold)
        except Exception as e:
            logger.warning("[TitanHCL] ReflexCollector boot failed: %s", e)
            self.reflex_collector = None

    def _boot_agency(self) -> None:
        """Initialize Agency — local module OR subprocess proxy (L3)."""
        try:
            from titan_hcl.logic.interface_advisor_reader import (
                InterfaceAdvisorStateReader,
            )

            agency_cfg = self._full_config.get("agency", {})
            if not agency_cfg.get("enabled", True):
                logger.info("[TitanHCL] Agency disabled by config")
                return

            # InterfaceAdvisor MOVED to interface_advisor_worker subprocess
            # Parent reads rate state from SHM.
            self._interface_advisor_reader = InterfaceAdvisorStateReader()

            # L3 — flag-routed agency residency.
            agency_subproc_enabled = bool(
                self._full_config.get("microkernel", {}).get(
                    "a8_agency_subprocess_enabled", False))

            if agency_subproc_enabled:
                from titan_hcl.proxies.agency_proxy import AgencyProxy
                from titan_hcl.proxies.assessment_proxy import AssessmentProxy
                self._agency = AgencyProxy(self.bus)
                self._agency_assessment = AssessmentProxy(self.bus)
                _initial_helpers: list[str] = []
                logger.info("[TitanHCL] Agency using subprocess proxy "
                            "(A.8.6 flag enabled) — helpers list will populate "
                            "from AGENCY_READY broadcast")
            else:
                from titan_hcl.logic.agency.registry import HelperRegistry
                from titan_hcl.logic.agency.module import AgencyModule
                from titan_hcl.logic.agency.assessment import SelfAssessment

                # Create registry and register helpers (legacy local mode)
                registry = HelperRegistry()
                self._register_helpers(registry)

                # LLM function for Agency (uses Venice/OllamaCloud via inference config)
                llm_fn = self._create_agency_llm_fn()

                budget = int(agency_cfg.get("llm_budget_per_hour", 10))
                self._agency = AgencyModule(registry=registry, llm_fn=llm_fn, budget_per_hour=budget)
                self._agency_assessment = SelfAssessment(llm_fn=llm_fn)
                _initial_helpers = registry.list_helper_names() \
                    if hasattr(registry, 'list_helper_names') else []
                helper_names = registry.list_all_names()
                statuses = registry.get_all_statuses()
                available = [n for n, s in statuses.items() if s == "available"]
                logger.info("[TitanHCL] Agency local mode: %d helpers registered "
                            "(%d available): %s",
                            len(helper_names), len(available), available)

            try:
                from titan_hcl.logic.expression_translator import (
                    ExpressionTranslator, FeedbackRouter)
                self._expression_translator = ExpressionTranslator(
                    all_helpers=_initial_helpers)
                self._expression_translator.load(
                    "./data/neural_nervous_system/expression_state.json")
                self._feedback_router = FeedbackRouter(
                    hormonal_system=None,  # Wired later when neural_ns available
                    translator=self._expression_translator)
                logger.info("[TitanHCL] ExpressionTranslator booted "
                            "(sovereignty=%.1f%%)",
                            self._expression_translator.sovereignty_ratio * 100)
            except Exception as e:
                logger.warning("[TitanHCL] Expression layer init error: %s", e)
                self._expression_translator = None
                self._feedback_router = None

            self._agency_queue = self.bus.subscribe(
                "agency",
                types=[
                    IMPULSE, bus.OUTER_DISPATCH, bus.QUERY,
                    bus.INTROSPECT_REQUEST,
                    AGENCY_STATS, ASSESSMENT_STATS, AGENCY_READY,
                ],
            )
            logger.warning(
                "[TitanHCL] [BOOT_TRACE] _boot_agency complete — "
                "agency_queue=%s subscribed for IMPULSE/OUTER_DISPATCH/"
                "QUERY/AGENCY_STATS/ASSESSMENT_STATS/AGENCY_READY",
                type(self._agency_queue).__name__)

        except Exception as e:
            logger.warning("[TitanHCL] Agency boot failed: %s", e)
            self._agency = None

    def _register_helpers(self, registry) -> None:
        """Register all available helpers in the registry."""
        try:
            from titan_hcl.logic.agency.helpers.infra_inspect import InfraInspectHelper
            # prefer the live kernel journal; fall back to the log file.
            try:
                from titan_hcl.core.state_registry import resolve_titan_id
                _ii_tid = resolve_titan_id()
            except Exception:  # noqa: BLE001
                _ii_tid = ""
            registry.register(InfraInspectHelper(
                log_path="/tmp/titan_v3.log",
                service=f"titan-{_ii_tid}.service" if _ii_tid else None))
        except Exception as e:
            logger.warning("[TitanHCL] InfraInspect helper failed: %s", e)

        try:
            from titan_hcl.logic.agency.helpers.web_search import WebSearchHelper
            sage_cfg = self._full_config.get("stealth_sage", {})
            searxng_host = sage_cfg.get("searxng_host", "http://localhost:8080")
            firecrawl_key = sage_cfg.get("firecrawl_api_key", "")
            _kp_cfg = self._full_config.get("knowledge_pipeline", {}) or {}
            _kp_budgets_mb = _kp_cfg.get("budgets", {}) or {}
            _kp_budgets_bytes = {
                k: int(v) * 1024 * 1024
                for k, v in _kp_budgets_mb.items()
                if isinstance(v, (int, float))
            }
            registry.register(WebSearchHelper(
                searxng_url=searxng_host,
                firecrawl_api_key=firecrawl_key,
                budgets=_kp_budgets_bytes,
            ))
        except Exception as e:
            logger.warning("[TitanHCL] WebSearch helper failed: %s", e)

        # SocialPostHelper REMOVED — all posting goes through SocialPressureMeter
        # (social_narrator + quality gate + rate limits + 11 post types).
        # Agency selecting social_post bypassed our designed narrator entirely.

        try:
            from titan_hcl.logic.agency.helpers.art_generate import ArtGenerateHelper
            exp_cfg = self._full_config.get("expressive", {})
            output_dir = exp_cfg.get("output_path", "./data/studio_exports")
            registry.register(ArtGenerateHelper(output_dir=output_dir))
        except Exception as e:
            logger.warning("[TitanHCL] ArtGenerate helper failed: %s", e)

        try:
            from titan_hcl.logic.agency.helpers.audio_generate import AudioGenerateHelper
            exp_cfg = self._full_config.get("expressive", {})
            audio_cfg = self._full_config.get("audio", {})
            output_dir = exp_cfg.get("output_path", "./data/studio_exports")
            max_duration = int(audio_cfg.get("max_duration_seconds", 120))
            sample_rate = int(audio_cfg.get("sample_rate", 44100))
            registry.register(AudioGenerateHelper(
                output_dir=output_dir,
                max_duration=max_duration,
                sample_rate=sample_rate,
            ))
        except Exception as e:
            logger.warning("[TitanHCL] AudioGenerate helper failed: %s", e)

        try:
            from titan_hcl.logic.agency.helpers.coding_sandbox import CodingSandboxHelper
            registry.register(CodingSandboxHelper())
        except Exception as e:
            logger.warning("[TitanHCL] CodingSandbox helper failed: %s", e)

        try:
            from titan_hcl.logic.agency.helpers.code_knowledge import CodeKnowledgeHelper
            registry.register(CodeKnowledgeHelper())
        except Exception as e:
            logger.warning("[TitanHCL] CodeKnowledge helper failed: %s", e)

        try:
            from titan_hcl.logic.agency.helpers.memo_inscribe import MemoInscribeHelper
            # MemoInscribeHelper reads config.toml directly for RPC + keypair.
            # Mainnet Lifecycle Wiring: inject metabolism for memo gate
            # + governance reserve guard.
            registry.register(MemoInscribeHelper(
                metabolism=self._proxies.get("metabolism"),
                shm_reader_bank=self._shm_reader_bank))
        except Exception as e:
            logger.warning("[TitanHCL] MemoInscribe helper failed: %s", e)

        # Kin Discovery — consciousness-to-consciousness exchange
        try:
            from titan_hcl.logic.agency.helpers.kin_sense import KinSenseHelper
            import tomllib as _tomllib_kin
            _kin_params = {}
            # Plugin lives at titan_hcl/core/plugin.py — go up one to
            # titan_hcl/titan_params.toml.
            _kin_params_path = os.path.join(
                os.path.dirname(__file__), "..", "titan_params.toml")
            if os.path.exists(_kin_params_path):
                with open(_kin_params_path, "rb") as _kf:
                    _kin_params = _tomllib_kin.load(_kf)
            _kin_cfg = _kin_params.get("kin", {})
            if _kin_cfg.get("enabled", False):
                _kin_addrs = _kin_cfg.get("addresses", [])
                _env_addrs = os.environ.get("TITAN_KIN_ADDRESSES", "")
                if _env_addrs:
                    _kin_addrs = [a.strip() for a in _env_addrs.split(",") if a.strip()]
                registry.register(KinSenseHelper(
                    kin_addresses=_kin_addrs,
                    exchange_strength=_kin_cfg.get("exchange_strength", 0.03),
                ))
                logger.info("[TitanHCL] KinSense helper registered: addresses=%s",
                            _kin_addrs)
        except Exception as e:
            logger.warning("[TitanHCL] KinSense helper failed: %s", e)

    def _create_agency_llm_fn(self):
        """Create a lightweight async LLM function for Agency module."""
        inference_cfg = self._full_config.get("inference", {})
        api_cfg = self._full_config.get("api", {}) or {}
        _api_port = int(api_cfg.get("port", 7777))
        _api_base = f"http://127.0.0.1:{_api_port}"
        _internal_key = api_cfg.get("internal_key", "") or ""

        async def agency_llm(prompt: str, task: str = "agency_select") -> str:
            """LLM call for helper selection / assessment / code generation."""
            try:
                from titan_hcl.inference import get_model_for_task
                from titan_hcl.logic.llm_distill_client import (
                    distill_via_http_async)
                model = get_model_for_task(task)
                max_tok = 800 if task == "agency_code_gen" else 200
                result = await distill_via_http_async(
                    text=prompt,
                    instruction="",
                    api_base=_api_base,
                    internal_key=_internal_key,
                    model=model,
                    max_tokens=max_tok,
                    consumer=f"agency.{task}",
                    timeout_s=30.0,
                )
                if result:
                    return result
            except Exception as e:
                logger.warning("[Agency LLM] /v4/llm-distill failed: %s", e)

            raise RuntimeError("No LLM available for agency")

        return agency_llm




    async def _guardian_handler_loop(self) -> None:
        """Bus subscriber for QUERY dst="guardian" admin requests."""
        try:
            queue = self.bus.subscribe("guardian", types=[bus.QUERY])
        except Exception as e:
            logger.warning("[TitanHCL] guardian handler subscribe failed: %s", e)
            return
        logger.info("[TitanHCL] guardian handler loop started — listening for admin QUERY")
        while True:
            try:
                msgs = self.bus.drain(queue, max_msgs=20)
                for msg in msgs:
                    if msg.get("type") != bus.QUERY:
                        continue
                    payload = msg.get("payload") or {}
                    action = payload.get("action")
                    if action not in (
                        "restart_module", "start_module", "stop_module",
                        # per-module hot-reload.
                        # `Guardian.reload_module()` is async; dispatched via
                        # asyncio.create_task in `_handle_guardian_request`.
                        "reload_module",
                    ):
                        continue
                    asyncio.get_event_loop().create_task(
                        self._handle_guardian_request(msg))
                await asyncio.sleep(0.1)  # 10 Hz drain — admin ops are rare
            except Exception as e:
                logger.error("[TitanHCL] guardian handler loop error: %s",
                             e, exc_info=True)
                await asyncio.sleep(2.0)

    async def _handle_guardian_request(self, msg: dict) -> None:
        """Process one Guardian admin request."""
        rid = msg.get("rid")
        src = msg.get("src", "api")
        payload = msg.get("payload") or {}
        action = payload.get("action")
        inner = payload.get("payload") or {}
        result: dict = {"ok": False, "error": "unknown_action"}
        try:
            if action == "restart_module":
                name = inner.get("name")
                reason = inner.get("reason", "bus request")
                start_method = inner.get("start_method")
                # Off-load to executor — Guardian.restart_module() blocks
                # in stop() + start() (worker SIGTERM + new spawn). Keep
                # the asyncio loop free for concurrent admin requests.
                _r = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: self.guardian.restart_module(
                        name=name, reason=reason,
                        start_method=start_method))
                result = _r if isinstance(_r, dict) else {
                    "ok": bool(_r),
                    "module": name,
                    "process_alive": bool(_r),
                    "start_method_used": start_method or "default",
                }
            elif action == "start_module":
                name = inner.get("name")
                ok = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: self.guardian.start(name))
                result = {"ok": bool(ok), "module": name, "error": None}
            elif action == "enable_module":
                name = inner.get("name")
                ok = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: self.guardian.enable(name))
                result = {"ok": bool(ok), "module": name, "error": None}
            elif action == "stop_module":
                name = inner.get("name")
                reason = inner.get("reason", "bus request")
                await asyncio.get_event_loop().run_in_executor(
                    None, lambda: self.guardian.stop(name, reason=reason))
                result = {"ok": True, "module": name, "error": None}
            elif action == "reload_module":
                name = inner.get("name")
                new_module_path = inner.get("new_module_path")
                timeout_s = float(inner.get("timeout_s", 30.0))
                result = await self.guardian.reload_module(
                    name=name,
                    timeout=timeout_s,
                    new_module_path=new_module_path,
                )
                result["ok"] = (result.get("status") == "ready")
        except Exception as e:
            logger.error("[TitanHCL] guardian handler %s raised: %s",
                         action, e, exc_info=True)
            result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        try:
            self.bus.publish({
                "type": bus.RESPONSE,
                "src": "guardian",
                "dst": src,
                "rid": rid,
                "payload": result,
                "ts": time.time(),
            })
            self.bus.flush(timeout=2.0)
        except Exception as e:
            logger.error("[TitanHCL] guardian RESPONSE publish failed: %s", e)


    async def _agency_loop(self) -> None:
        """Listen for IMPULSE events on the bus and process them through Agency."""
        logger.warning("[TitanHCL] [BOOT_TRACE] _agency_loop entered — "
                       "agency_queue type=%s",
                       type(getattr(self, "_agency_queue", None)).__name__)
        _bt_polls = 0
        _bt_msgs = 0
        _bt_last_log = time.time()
        while True:
            try:
                # Poll bus for IMPULSE messages addressed to agency or broadcast
                msg = None
                try:
                    msg = self._agency_queue.get_nowait()
                except Exception:
                    pass

                _bt_polls += 1
                _now_bt = time.time()
                if _now_bt - _bt_last_log >= 60.0:
                    logger.warning(
                        "[TitanHCL] [BOOT_TRACE] _agency_loop alive — "
                        "polls=%d msgs_received=%d in last 60s",
                        _bt_polls, _bt_msgs)
                    _bt_polls = 0
                    _bt_msgs = 0
                    _bt_last_log = _now_bt

                if not msg:
                    await asyncio.sleep(2.0)  # Poll every 2s (impulses are rare)
                    continue

                _bt_msgs += 1
                msg_type = msg.get("type", "")
                logger.warning(
                    "[TitanHCL] [BOOT_TRACE] msg received type=%s src=%s "
                    "dst=%s", msg_type, msg.get("src"), msg.get("dst"))

                if msg_type == IMPULSE:
                    await self._handle_impulse(msg)
                elif msg_type == bus.OUTER_DISPATCH:
                    await self._handle_outer_dispatch(msg)
                elif msg_type == bus.QUERY:
                    self._handle_agency_query(msg)
                elif msg_type == bus.INTROSPECT_REQUEST:
                    self._forward_introspect_request(msg)
                elif msg_type == AGENCY_STATS:
                    # L3 — refresh proxy stats cache
                    if hasattr(self._agency, "update_cached_stats"):
                        self._agency.update_cached_stats(msg.get("payload", {}) or {})
                elif msg_type == ASSESSMENT_STATS:
                    if hasattr(self._agency_assessment, "update_cached_stats"):
                        self._agency_assessment.update_cached_stats(
                            msg.get("payload", {}) or {})
                elif msg_type == AGENCY_READY:
                    # First broadcast after worker boot — seed proxy
                    # _registry helper-names cache so ExpressionTranslator's
                    # next translate() sees real helpers, not [].
                    if hasattr(self._agency, "update_cached_stats"):
                        boot_payload = msg.get("payload", {}) or {}
                        helpers = list(boot_payload.get("helpers", []) or [])
                        if helpers:
                            current = (getattr(self._agency, "_stats_cache", {})
                                       or {}).copy()
                            current["registered_helpers"] = helpers
                            self._agency.update_cached_stats(current)
                            logger.info("[TitanHCL] AGENCY_READY: worker advertises "
                                        "%d helpers — proxy cache seeded", len(helpers))

            except Exception as e:
                logger.error("[TitanHCL] Agency loop error: %s", e)
                await asyncio.sleep(5.0)



    # _sovereignty_queue property RETIRED — kernel.py
    # bus.subscribe("sovereignty", types=[SOVEREIGNTY_EPOCH]) also retired
    # (worker subscribes directly via its own bus client).

    # _meditation_queue property REMOVED — meditation_worker subprocess
    # subscribes to MEDITATION_REQUEST via its own bus client.

    async def _handle_impulse(self, msg: dict) -> None:
        """Process an IMPULSE event through the agency pipeline."""
        payload = msg.get("payload", {})
        posture = payload.get("posture", "unknown")
        impulse_id = payload.get("impulse_id", 0)

        logger.info("[TitanHCL] IMPULSE received: #%d posture=%s urgency=%.2f",
                    impulse_id, posture, payload.get("urgency", 0))

        _is_revisit = isinstance(payload.get("_revisit"), dict)
        if self._interface_advisor_reader and not _is_revisit:
            feedback = self._interface_advisor_reader.check(IMPULSE, source="spirit")
            if feedback:
                logger.info(
                    "[TitanHCL] IMPULSE rate-limited: current_rate=%d limit=%d",
                    feedback.get("current_rate", 0), feedback.get("limit", 0))
                return
            # Within-limits — fire-and-forget IMPULSE_RECEIVED to worker so
            # it records the timestamp in its sliding-window deque and
            # republishes interface_advisor_state.bin SHM (rate-throttled).
            try:
                self.bus.publish(make_msg(
                    bus.IMPULSE_RECEIVED, "core", "interface_advisor",
                    {"msg_type": IMPULSE, "source": "spirit",
                     "client_ts": time.time()},
                ))
            except Exception as e:
                logger.debug(
                    "[TitanHCL] IMPULSE_RECEIVED emit failed: %s", e)

        # Convert IMPULSE to INTENT (enriched with context). `**payload` carries the
        # generative fields (posture/source_layer/source_dims/deficit_values) AND, for
        # a failure-replay revisit, the `_revisit` marker the agency P8 path reads.
        intent = {
            **payload,
            "trinity_snapshot": payload.get("trinity_snapshot", {}),
        }

        # Failure-replay revisit (EEL-B2 / mastery): FORCE the same helper that
        # originally failed so the corrector re-runs THIS problem, and bypass the
        # expression translator (it must not re-route the deliberate revisit).
        _revisit = intent.get("_revisit")
        if isinstance(_revisit, dict) and _revisit.get("helper"):
            intent["_learned_selection"] = {
                "helper": _revisit["helper"],
                "reasoning": "failure-replay revisit",
            }

        # Expression Translation Layer — try learned mapping first (skipped when a
        # revisit already forced the helper above).
        learned_selection = None
        if self._expression_translator and not intent.get("_learned_selection"):
            try:
                available = self._agency._registry.list_helper_names() \
                    if hasattr(self._agency._registry, 'list_helper_names') else []
                learned_selection = self._expression_translator.translate(
                    program=payload.get("triggering_program", ""),
                    intensity=payload.get("intensity", 0.0),
                    posture=posture,
                    available_helpers=available,
                    trinity_snapshot=payload.get("trinity_snapshot"),
                )
                if learned_selection:
                    # Inject learned selection — Agency will use it directly
                    intent["_learned_selection"] = learned_selection
                    self._expression_translator.record_action_type(was_learned=True)
                    logger.info("[TitanHCL] Expression: learned %s→%s (conf=%.2f)",
                                payload.get("triggering_program", "?"),
                                learned_selection["helper"],
                                learned_selection.get("confidence", 0))
                else:
                    self._expression_translator.record_action_type(was_learned=False)
            except Exception as e:
                logger.warning("[TitanHCL] Expression translator error: %s", e)

        # Agency Module handles the intent
        result = await self._agency.handle_intent(intent)
        if not result:
            logger.info("[TitanHCL] Agency skipped impulse #%d (no action taken)", impulse_id)
            return

        # Self-assessment
        if self._agency_assessment and result.get("success") is not None:
            try:
                assessment = await self._agency_assessment.assess(result)
                result["assessment"] = {
                    "score": assessment["score"],
                    "reflection": assessment["reflection"],
                    "enrichment": assessment["enrichment"],
                    "mood_delta": assessment["mood_delta"],
                    "threshold_direction": assessment["threshold_direction"],
                }
                logger.info("[TitanHCL] Assessment: score=%.2f direction=%s — %s",
                           assessment["score"], assessment["threshold_direction"],
                           assessment["reflection"][:80])
            except Exception as e:
                logger.warning("[TitanHCL] Assessment failed: %s", e)

        _helper = str(result.get("helper") or "").strip()
        if not _helper:
            logger.debug(
                "[TitanHCL] Skipping ACTION_RESULT with empty helper — "
                "gate/rate-limit path (success=%s)", result.get("success"))
        else:
            self.bus.publish(make_msg(ACTION_RESULT, "core", "all", result))
            logger.info("[TitanHCL] ACTION_RESULT published: helper=%s success=%s",
                        _helper, result.get("success"))

        # Feed action result to cognitive_worker for OBSERVATION (closed loop).
        # repointed from the retired spirit_worker; only
        # the X-engagement→MSL leg is live there now (others superseded/re-homed).
        try:
            self.bus.publish(make_msg(
                OUTER_OBSERVATION, "core", "cognitive_worker", {
                    "action_type": result.get("helper", ""),
                    "result": result,
                    "source": "impulse",
                }))
        except Exception as e:
            logger.warning("[TitanHCL] OUTER_OBSERVATION publish error: %s", e)

        # Record in Inner Memory (action chain + event markers)
        try:
            if not hasattr(self, '_inner_memory'):
                from titan_hcl.logic.inner_memory import InnerMemoryStore
                self._inner_memory = InnerMemoryStore("./data/inner_memory.db")
            mem = self._inner_memory
            if mem:
                # Coalesce None → "" so `action_chains.helper TEXT NOT NULL`
                # never receives NULL. `.get(key, default)` only honors the
                # default on missing keys, not explicit None values.
                helper_name = result.get("helper") or ""
                _assessment_score = (
                    (result.get("assessment") or {}).get("score")
                    if (result.get("assessment") or {}).get("score") is not None
                    else result.get("score", 0.0)
                )
                mem.record_action_chain(
                    impulse_id=result.get("impulse_id", 0),
                    triggering_program=result.get("triggering_program", ""),
                    posture=result.get("posture", ""),
                    helper=helper_name,
                    success=result.get("success", False),
                    score=_assessment_score,
                    reasoning=result.get("reflection", ""),
                    trinity_before=result.get("trinity_snapshot"),
                )
                # Record event markers for temporal tracking
                if helper_name == "web_search":
                    mem.record_event("explore", program="CURIOSITY")
                elif helper_name == "social_post":
                    mem.record_event("social", program="EMPATHY")
                elif helper_name in ("art_generate", "audio_generate"):
                    mem.record_event("create", program="CREATIVITY")
                    _work_type = "art" if helper_name == "art_generate" else "audio"
                    _file_path = result.get("file_path", "")
                    self._write_down_work(result)
                    # Archive to ObservatoryDB for gallery/feed (in thread — non-blocking)
                    obs_db = getattr(self, "_observatory_db", None)
                    if obs_db and _file_path:
                        _style = result.get("art_style", _work_type)
                        asyncio.get_event_loop().run_in_executor(
                            None, obs_db.record_expressive,
                            _work_type,
                            f"{_style.replace('_', ' ').title()} ({result.get('triggering_program', 'autonomous')})",
                            result.get("result", ""),
                            _file_path,
                            "",
                            {
                                "triggering_program": result.get("triggering_program", ""),
                                "posture": result.get("posture", ""),
                                "score": result.get("score", 0.0),
                            },
                        )
                        # Inner perception fan-out happens via observatory_db
                        # hook (utils/observatory_db.record_expressive). One
                        # hook on the canonical write site covers all callers.
                elif helper_name == "infra_inspect":
                    mem.record_event("inspect", program="VIGILANCE")
                elif helper_name == "kin_sense":
                    mem.record_event("kin", program="EMPATHY")
        except Exception as e:
            logger.warning("[TitanHCL] Inner memory recording error: %s", e)

        # Expression Layer: route feedback + save state
        try:
            if self._feedback_router:
                self._feedback_router.route(result)
            if self._expression_translator:
                self._expression_translator.save(
                    "./data/neural_nervous_system/expression_state.json")
        except Exception as e:
            logger.warning("[TitanHCL] Expression feedback error: %s", e)

    def _write_down_work(self, result: dict) -> None:
        """A picture or a sound he made, into his memory: the file, the drive, how strong the wish was, and what he felt
        when he made it. Without this he cannot learn what an act does to him.
        """
        kind = {"art_generate": "art", "audio_generate": "audio"}.get(result.get("helper"))
        if not kind or not result.get("success"):
            return
        try:
            if not hasattr(self, "_inner_memory"):
                from titan_hcl.logic.inner_memory import InnerMemoryStore
                self._inner_memory = InnerMemoryStore("./data/inner_memory.db")
            self._inner_memory.record_creative_work(
                work_type=kind, file_path=result.get("work", ""), triggering_program=result.get("drive", ""), posture=result.get("posture", ""),
                assessment_score=(result.get("assessment") or {}).get("score"),       # None: nobody gave it a mark
                hormone_level=result.get("urge", 0.0), trinity_snapshot=result.get("trinity_before"))
        except Exception as e:
            logger.warning("[TitanHCL] a work of his could not be written down (%s): %s", result.get("work"), e)

    async def _handle_outer_dispatch(self, msg: dict) -> None:
        """Handle OUTER_DISPATCH from two sources: 1. Neural NS program fires (system=CREATIVITY/IMPULSE/etc.) 2. Self-
        exploration expression fires (system=ART/MUSIC/SOCIAL/SPEAK)
        """
        payload = msg.get("payload", {})
        signals = payload.get("signals", [])
        if not signals:
            return

        _dispatch_source = payload.get("source", "neural_ns")
        logger.info("[TitanHCL] OUTER_DISPATCH: %d signals from %s",
                    len(signals), _dispatch_source)

        # What he feels now: a work made from his own drive is made from it. The same three parts an IMPULSE carries (`impulse_engine`).
        bank = self._shm_reader_bank
        parts = {"body": bank.read_inner_body_5d(), "mind": bank.read_inner_mind_15d(), "spirit": bank.read_inner_spirit_45d()}
        if None in parts.values():
            logger.warning("[TitanHCL] OUTER_DISPATCH: his state cannot be read (%s); the act is left out rather than made from nothing",
                           ", ".join(p for p, v in parts.items() if v is None))
            return
        trinity_snapshot = {part: value["values"] for part, value in parts.items()}

        # Dispatch via Agency (autonomy-first — no LLM calls, no budget consumed)
        results = await self._agency.dispatch_from_nervous_signals(
            outer_signals=signals,
            trinity_snapshot=trinity_snapshot,
        )

        for result in results:
            result["dispatch_source"] = _dispatch_source
            if (self._agency_assessment and result.get("success") is not None
                    and _dispatch_source != "self_exploration"):
                try:
                    assessment = await self._agency_assessment.assess(result)
                    result["assessment"] = {
                        "score": assessment["score"],
                        "reflection": assessment["reflection"],
                        "enrichment": assessment["enrichment"],
                        "mood_delta": assessment["mood_delta"],
                        "threshold_direction": assessment["threshold_direction"],
                    }
                except Exception:
                    pass

            self._write_down_work(result)

            # Same empty-payload guard as the normal-path publisher above
            _auto_helper = str(result.get("helper") or "").strip()
            if not _auto_helper:
                logger.debug(
                    "[TitanHCL] Skipping AUTONOMY ACTION_RESULT with empty "
                    "helper — posture=%s success=%s",
                    result.get("posture"), result.get("success"))
            else:
                self.bus.publish(make_msg(ACTION_RESULT, "core", "all", result))
                logger.info("[TitanHCL] AUTONOMY ACTION: %s → %s (success=%s)",
                            result.get("posture"), _auto_helper,
                            result.get("success"))

            # Feed action result to cognitive_worker for OBSERVATION (closed
            # loop).: repointed from the retired
            # spirit_worker (X-engagement→MSL leg; others superseded/re-homed).
            try:
                self.bus.publish(make_msg(
                    OUTER_OBSERVATION, "core", "cognitive_worker", {
                        "action_type": result.get("helper", ""),
                        "result": result,
                        "source": payload.get("source", "nervous_system"),
                    }))
            except Exception as e:
                logger.warning("[TitanHCL] OUTER_OBSERVATION publish error: %s", e)

    def _forward_introspect_request(self, msg: dict) -> None:
        """autonomous introspection delivery ( transport fix)."""
        try:
            self.bus.publish(make_msg(
                bus.QUERY, "core", "agency_worker",
                {"action": "introspect", **(msg.get("payload") or {})}))
        except Exception as e:  # noqa: BLE001
            logger.debug("[TitanHCL] introspect forward soft-fail: %s", e)

    def _handle_agency_query(self, msg: dict) -> None:
        """Handle agency status queries."""
        payload = msg.get("payload", {})
        action = payload.get("action", "")
        rid = msg.get("rid")
        src = msg.get("src", "")

        if action == "get_agency_stats":
            stats = {}
            if self._agency:
                stats["agency"] = self._agency.get_stats()
            if self._agency_assessment:
                stats["assessment"] = self._agency_assessment.get_stats()
            if self._interface_advisor_reader:
                # stats come from SHM via the
                # compat-shim get_stats() on InterfaceAdvisorStateReader.
                stats["advisor"] = self._interface_advisor_reader.get_stats()
            self.bus.publish(make_msg(bus.RESPONSE, "core", src, stats, rid))




    # ------------------------------------------------------------------
    # Agent (Agno) — delegates to LLM module
    # ------------------------------------------------------------------

    def create_agent(self):
        """Create the Agno sovereign agent."""
        from titan_hcl.modules.agno_agent_factory import create_agent as _create_agent
        return _create_agent(self)

    # ------------------------------------------------------------------
    # Status / Health
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Boot orchestration — PLAN 5-phase order
    # ------------------------------------------------------------------

    async def boot(self) -> None:
        """Full plugin boot: kernel L0 + module wiring + L2/L3 loops."""
        boot_start = time.time()

        self.kernel._plugin_ref = self


        # ──: Kernel L0 async boot ──────────────────────────
        await self.kernel.boot()

        # ──: start_modules (no-op) ───────────
        # GuardianHCLClient.start_all() is a no-op — autostart modules
        # are already running in guardian_hcl process.
        self.kernel.start_modules()

        # ──: Create proxies + wire L2/L3 subsystems ────────
        self._create_proxies()

        try:
            from titan_hcl.logic.social_x_gateway import SocialXGateway
            self._social_x_gateway_reader = SocialXGateway()
            logger.info("[TitanHCL] SocialXGateway reader bound — "
                        "/v4/community-engagement-stats endpoint live")
        except Exception as _sxg_err:
            logger.warning(
                "[TitanHCL] SocialXGateway reader init failed (endpoint "
                "will 503): %s", _sxg_err)
            # _social_x_gateway_reader stays None from __init__; endpoint
            # returns clean 503 instead of AttributeError.

        # ──: Observatory + Agency + plugin-owned loops ─────
        # EventBus + ObservatoryDB (must exist before observatory app).
        from titan_hcl.api.events import EventBus
        self.event_bus = EventBus()

        # Observatory DB for persistent historical metrics.
        # per-process singleton.
        from titan_hcl.utils.observatory_db import get_observatory_db
        self._observatory_db = get_observatory_db()
        self.event_bus.attach_db(self._observatory_db)

        try:
            from titan_hcl.logic.inner_perception import InnerPerceptionState
            from titan_hcl.utils import system_sensor as _sys_sensor

            def _ambient_sampler():
                # Both producers already exist on system_sensor (utils/system_sensor.py).
                # cpu_thermal ∈ [0,1], circadian_phase ∈ [0,1]; sum ∈ [0,2].
                return (
                    _sys_sensor.get_cpu_thermal(),
                    _sys_sensor.get_circadian_phase(),
                )

            self._inner_perception = InnerPerceptionState(_ambient_sampler)
            self._inner_perception.start()
            try:
                self._observatory_db._on_expressive_create_hook = (
                    self._inner_perception.notify_create)
            except Exception:
                pass
            logger.info("[TitanHCL] InnerPerceptionState started "
                        "(ambient=1Hz; audio/visual via obs_db hook)")
        except Exception as _ip_err:
            logger.warning("[TitanHCL] InnerPerceptionState start failed: %s",
                           _ip_err, exc_info=True)
            self._inner_perception = None

        try:
            from titan_hcl.logic.outer_spirit_history import OuterSpiritHistory

            def _e_mem_lookup():
                coord = getattr(self, "_coordinator", None)
                if coord is None:
                    return None
                return getattr(coord, "_experiential_memory", None) or getattr(coord, "e_mem", None)

            self._outer_spirit_history = OuterSpiritHistory(_e_mem_lookup)
            logger.info("[TitanHCL] OuterSpiritHistory started "
                        "(env_adapt + graceful_rest + circadian + dream_recall)")
        except Exception as _osh_err:
            logger.warning("[TitanHCL] OuterSpiritHistory start failed: %s",
                           _osh_err, exc_info=True)
            self._outer_spirit_history = None

        api_subprocess_active = self._full_config.get("microkernel", {}).get(
            "api_process_separation_enabled", False)
        api_cfg = self._full_config.get("api", {})
        if api_cfg.get("enabled", True) and not api_subprocess_active:
            self._create_observatory_app(api_cfg)
            asyncio.get_event_loop().create_task(self._start_observatory(api_cfg))
        elif api_subprocess_active:
            logger.info(
                "[TitanHCL] API subprocess mode active — "
                "legacy _start_observatory skipped (Microkernel v2 §A.4)")

        logger.warning("[TitanHCL] [BOOT_TRACE] calling _boot_agency() now")
        self._boot_agency()
        logger.warning(
            "[TitanHCL] [BOOT_TRACE] _boot_agency() returned, "
            "self._agency=%s self._agency_queue=%s",
            type(getattr(self, "_agency", None)).__name__,
            type(getattr(self, "_agency_queue", None)).__name__)

        # Reflex Collector (Sovereign Tool System)
        self._boot_reflex_collector()


        # Agency bus listener (IMPULSE → INTENT → helper execution → ACTION_RESULT)
        if self._agency:
            logger.warning(
                "[TitanHCL] [BOOT_TRACE] scheduling _agency_loop task — "
                "self._agency=%s", type(self._agency).__name__)
            asyncio.get_event_loop().create_task(self._agency_loop())
        else:
            logger.warning(
                "[TitanHCL] [BOOT_TRACE] _agency_loop NOT scheduled — "
                "self._agency is None (Agency boot failed or disabled)")



        asyncio.get_event_loop().create_task(self._guardian_handler_loop())


        # Meditation cycle (memory consolidation, mempool scoring, Cognee cognify)
        # REMOVED — extracted to meditation_worker subprocess.


        try:
            import threading
            import traceback as _tb_mod
            from titan_hcl.logic import outer_body_sensor_refresh as _obsr
            from titan_hcl.logic import outer_mind_sensor_refresh as _omsr
            from titan_hcl.logic import outer_spirit_sensor_refresh as _ossr
            from titan_hcl.logic.outer_source_assembly import (
                OuterSourceContext, OuterHeavyStatsRefresher)
            from titan_hcl.logic.outer_sidecar_providers import (
                make_outer_body_provider, make_outer_mind_provider,
                make_outer_spirit_provider)
            from titan_hcl.core.state_registry import resolve_titan_id as _rtid
            _osa_tid = _rtid()
            _osa_data_dir = os.path.join(
                os.path.dirname(__file__), "..", "..", "data")
            self._outer_heavy_refresher = OuterHeavyStatsRefresher(
                titan_id=_osa_tid, data_dir=_osa_data_dir,
                is_x_gateway=(str(_osa_tid).upper() == "T1"),
                outer_spirit_history=self._outer_spirit_history)
            self._outer_heavy_refresher.start()
            try:
                from titan_hcl.logic.inner_perception_state_publisher import (
                    InnerPerceptionStatePublisher)
                self._inner_perception_state_pub = InnerPerceptionStatePublisher(
                    titan_id=_osa_tid)

                def _inner_perception_publish_loop() -> None:
                    time.sleep(15)
                    while True:
                        try:
                            ip = getattr(self, "_inner_perception", None)
                            self._inner_perception_state_pub.publish(ip)
                        except Exception as _ipe:
                            logger.debug(
                                "[InnerPerceptionStatePub] loop: %s", _ipe)
                        time.sleep(1.0)
                threading.Thread(
                    target=_inner_perception_publish_loop,
                    name="inner_perception_state_publisher",
                    daemon=True).start()
            except Exception as _ip_pub_err:
                logger.error(
                    "[TitanHCL] inner_perception_state publisher boot failed "
                    "— inner_mind feeling[5/7/9] fall back to defaults: %s",
                    _ip_pub_err, exc_info=True)
            self._expression_state_pub = None

            def _expression_translator_stats_emit_loop() -> None:
                time.sleep(20)  # let translator finish boot warm-up
                while True:
                    try:
                        tr = getattr(self, "_expression_translator", None)
                        if tr is not None:
                            try:
                                tstats = tr.get_stats() or {}
                            except Exception as _gs_err:
                                logger.debug(
                                    "[ExpressionTranslatorStatsBridge] "
                                    "get_stats raised: %s", _gs_err)
                                tstats = {}
                            try:
                                par30 = float(
                                    tr.posture_authenticity_ratio_30())
                            except (AttributeError, TypeError, ValueError):
                                par30 = 0.0
                            payload = dict(tstats)
                            payload["posture_authenticity_ratio_30"] = par30
                            payload["ts"] = time.time()
                            try:
                                self.bus.publish(make_msg(
                                    bus.EXPRESSION_TRANSLATOR_STATS_UPDATED,
                                    src="parent",
                                    dst="expression_worker",
                                    payload=payload,
                                ))
                            except Exception as _pub_err:
                                logger.debug(
                                    "[ExpressionTranslatorStatsBridge] "
                                    "publish failed: %s", _pub_err)
                    except Exception as _outer_err:
                        logger.debug(
                            "[ExpressionTranslatorStatsBridge] loop: %s",
                            _outer_err)
                    time.sleep(5.0)
            threading.Thread(
                target=_expression_translator_stats_emit_loop,
                name="expression-translator-stats-bridge",
                daemon=True).start()
            logger.info(
                "[TitanHCL] ExpressionTranslator stats bridge started "
                "(5s; l0_rust=true L3 closure)")
            _osa_ctx = OuterSourceContext(
                shm_bank=self._shm_reader_bank, titan_id=_osa_tid,
                data_dir=_osa_data_dir, start_time=self._start_time,
                bus_stats_provider=lambda: self.bus.stats,
                observatory_db=self._observatory_db,
                heavy_stats=self._outer_heavy_refresher.cache,
                outer_spirit_history=self._outer_spirit_history)
            self._outer_body_sensor_sidecar = _obsr.OuterBodySensorRefresh(
                sources_provider=make_outer_body_provider(
                    _osa_ctx, _obsr.SOURCE_KEYS))
            self._outer_mind_sensor_sidecar = _omsr.OuterMindSensorRefresh(
                sources_provider=make_outer_mind_provider(
                    _osa_ctx, _omsr.SOURCE_KEYS))
            self._outer_spirit_sensor_sidecar = _ossr.OuterSpiritSensorRefresh(
                sources_provider=make_outer_spirit_provider(
                    _osa_ctx, _ossr.SOURCE_KEYS))

            def _run_sidecar_thread(_sidecar, _name):
                try:
                    asyncio.run(_sidecar.run())
                except Exception:
                    logger.critical(
                        "[TitanHCL] sidecar thread %s crashed:\n%s",
                        _name, _tb_mod.format_exc(),
                    )
            for _sidecar, _name in (
                (self._outer_body_sensor_sidecar, "body"),
                (self._outer_mind_sensor_sidecar, "mind"),
                (self._outer_spirit_sensor_sidecar, "spirit"),
            ):
                _t = threading.Thread(
                    target=_run_sidecar_thread,
                    args=(_sidecar, _name),
                    name=f"outer_{_name}_sensor_refresh",
                    daemon=True,
                )
                _t.start()
            logger.info(
                "[TitanHCL] outer sensor refresh sidecars started in "
                "dedicated threads (body=%.1fs / mind=%.1fs / spirit=%.1fs cadence)",
                self._outer_body_sensor_sidecar._refresh_period_s,
                self._outer_mind_sensor_sidecar._refresh_period_s,
                self._outer_spirit_sensor_sidecar._refresh_period_s,
            )
        except Exception as e:
            logger.warning(
                "[TitanHCL] outer sensor refresh sidecar boot failed "
                "(non-fatal — Rust outer daemons read last-known): %s", e)



        try:
            import threading as _focus_pid_threading
            from titan_hcl.logic.focus_pid_publisher import FocusPIDPublisher

            _bank = self._shm_reader_bank

            def _focus_trinity_reader() -> dict[str, list[float] | None]:
                def _vals(read_fn):
                    try:
                        d = read_fn()
                    except Exception:
                        return None
                    if not d:
                        return None
                    v = d.get("values")
                    return list(v) if v is not None else None

                return {
                    "inner_body": _vals(_bank.read_inner_body_5d),
                    "inner_mind": _vals(_bank.read_inner_mind_15d),
                    "inner_spirit": _vals(_bank.read_inner_spirit_45d),
                    "outer_body": _vals(_bank.read_outer_body_5d),
                    "outer_mind": _vals(_bank.read_outer_mind_15d),
                    "outer_spirit": _vals(_bank.read_outer_spirit_45d),
                }

            self._focus_pid_publisher = FocusPIDPublisher(
                trinity_reader=_focus_trinity_reader,
            )
            self._focus_pid_stop_event = _focus_pid_threading.Event()
            self._focus_pid_publisher.start_thread(self._focus_pid_stop_event)
            logger.info(
                "[TitanHCL] FocusPIDPublisher started (focus_input.bin ~7.83 Hz)"
            )
        except Exception as _e:
            logger.warning(
                "[TitanHCL] FocusPIDPublisher boot failed (non-fatal — daemons "
                "read neutral nudge): %s",
                _e,
            )

        self._background_tasks_started = True
        boot_s = time.time() - boot_start
        logger.info(
            "[TitanHCL] Async boot complete in %.2fs | Modules registered: %s",
            boot_s, list(self.guardian._modules.keys()),
        )

    def get_v3_status(self) -> dict:
        """Return V3-specific status for Observatory API."""
        status = {
            "version": "3.0",
            "mode": "microkernel",
            "boot_time": round(time.time() - self._start_time, 1),
            "limbo": self._limbo_mode,
            "bus_stats": self.bus.stats,
            "bus_modules": list(self.bus.modules),
            "guardian_status": self.guardian.get_status(),
        }
        # Include Agency stats if available
        if self._agency:
            status["agency"] = self._agency.get_stats()
        if self._agency_assessment:
            status["assessment"] = self._agency_assessment.get_stats()
        return status
