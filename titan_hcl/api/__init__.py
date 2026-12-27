"""titan_hcl.api — Sovereign Observatory REST API + WebSocket server."""
import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .events import EventBus
from .outside_door import closed_from_outside

logger = logging.getLogger(__name__)


def create_app(plugin, event_bus: EventBus, config: dict | None = None,
               agent=None, titan_state=None, chat_bridge_bus=None,
               agno_bridge=None) -> FastAPI:
    """Build the Sovereign Observatory FastAPI application."""
    config = config or {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("[Observatory] Starting Sovereign Observatory API...")
        for warmer_attr in (
            "_start_tc_status_warmer",
            "_start_tc_verify_warmer",
            "_start_vocabulary_warmer",
            "_start_v4_history_warmer",
        ):
            try:
                from titan_hcl.api import dashboard as _dash
                fn = getattr(_dash, warmer_attr, None)
                if fn is not None:
                    fn()
            except Exception as _eager_err:
                logger.warning(
                    "[Observatory] %s eager-start failed: %s",
                    warmer_attr, _eager_err)
        yield
        logger.info("[Observatory] Sovereign Observatory shutting down.")

    app = FastAPI(
        title="Titan Sovereign Observatory",
        description="Real-time window into the Titan's sovereign cognitive state.",
        version="2.0.0",
        lifespan=lifespan,
        dependencies=[Depends(closed_from_outside)],    # for every route, whoever adds it
    )

    from titan_hcl.core.kernel_rpc import CoreIsNotThere

    @app.exception_handler(CoreIsNotThere)
    async def _he_is_waking(request: Request, exc: CoreIsNotThere):
        """Every door that needs his core, while it starts or is away."""
        logger.warning("[Observatory] %s: his core is not there (%s)", request.url.path, exc)
        return JSONResponse(status_code=503, headers={"Retry-After": "20"}, content={"error": "He is waking up. Please ask again in a moment."})

    # CORS — configurable origins, default to localhost for dev
    cors_origins = config.get("cors_origins", ["http://localhost:3000", "http://localhost:5173"])
    if isinstance(cors_origins, str):
        cors_origins = [o.strip() for o in cors_origins.split(",") if o.strip()]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # Gzip compression for API responses (>500 bytes)
    from starlette.middleware.gzip import GZipMiddleware
    app.add_middleware(GZipMiddleware, minimum_size=500)

    request_timeout_s = float(config.get("request_timeout_s", 3.0))

    @app.middleware("http")
    async def _request_timeout(request: Request, call_next):
        # Cheap fast-path for health probes — never time them out.
        path = request.url.path
        if path in ("/health", "/ws", "/metrics"):
            return await call_next(request)
        if path.startswith("/v4/admin/"):
            return await call_next(request)
        if (path.startswith("/v6/admin/")
                or path.startswith("/v6/system/guardian/")):
            return await call_next(request)
        if path.startswith("/chat"):
            return await call_next(request)
        if path.startswith("/v6/pitch/") or path.startswith("/v4/pitch-chat"):
            return await call_next(request)
        # These ask a worker to do something and wait for its answer: `_ask_worker_async` has its own limit of 5 s.
        if path in ("/v6/social/signal-concept", "/v6/social/signal-co-occurrence", "/v6/social/relief"):
            return await call_next(request)
        if path in ("/v4/llm-distill", "/v4/llm-score"):
            return await call_next(request)
        if path in ("/v4/mood-narrative", "/v4/art-narration"):
            return await call_next(request)
        t0 = time.monotonic()
        try:
            return await asyncio.wait_for(
                call_next(request), timeout=request_timeout_s)
        except asyncio.TimeoutError:
            elapsed = time.monotonic() - t0
            logger.warning(
                "[RequestTimeout] %s %s exceeded %.1fs (elapsed=%.2fs) — "
                "endpoint should read from cache, not compute in-line",
                request.method, path, request_timeout_s, elapsed)
            return JSONResponse(
                status_code=504,
                content={
                    "status": "error",
                    "error": "request_timeout",
                    "path": path,
                    "timeout_s": request_timeout_s,
                    "hint": ("Endpoint did not return within budget. "
                             "Likely doing in-line slow work; should "
                             "read from SHM slots instead."),
                },
            )

    # Store plugin + event bus + agent in app.state for endpoint access
    app.state.titan_hcl = plugin
    app.state.event_bus = event_bus
    app.state.titan_agent = agent
    app.state.agno_bridge = agno_bridge
    if agno_bridge is not None:
        try:
            from titan_hcl.proxies.agno_proxy import AgnoProxy
            app.state.agno_proxy = AgnoProxy(bridge=agno_bridge)
            logger.info("[create_app] AgnoProxy installed with "
                        "AgnoBridgeClient backend (api_subprocess context)")
        except Exception as e:
            logger.warning(
                "[create_app] AgnoProxy bridge-backend install failed: %s — "
                "chat.py will lazy-construct on first request", e)
    else:
        # Parent / in-process — read pre-installed proxy with bus backend
        try:
            _proxies = getattr(plugin, "_proxies", None)
            if isinstance(_proxies, dict):
                _agno = _proxies.get("agno")
                if _agno is not None:
                    app.state.agno_proxy = _agno
        except Exception:
            pass
    app.state.chat_bridge_bus = chat_bridge_bus
    if titan_state is None:
        try:
            from titan_hcl.api.shm_reader_bank import ShmReaderBank
            from titan_hcl.api.command_sender import CommandSender
            from titan_hcl.api.state_accessor import TitanStateAccessor
            titan_state = TitanStateAccessor(
                shm=ShmReaderBank(),
                commands=CommandSender(send_queue=None),
                full_config=config or {},
            )
            logger.info(
                "[create_app] TitanStateAccessor constructed SHM-direct")
        except Exception as e:
            logger.warning(
                "[create_app] StateAccessor construction failed in legacy "
                "mode (%s) — endpoints reading titan_state.X will fail",
                e)
            titan_state = None
    app.state.titan_state = titan_state

    try:
        from titan_hcl.api.maker_presence_session import VerifiedMakerSessions
        app.state.maker_presence_sessions = VerifiedMakerSessions()
    except Exception as e:  # noqa: BLE001
        app.state.maker_presence_sessions = None
        logger.warning("[create_app] VerifiedMakerSessions init failed: %s", e)

    try:
        import os
        from titan_hcl.maker import (
            ProposalStore, ProposalType, TitanMaker, set_titan_maker,
        )
        from titan_hcl.maker.contract_bundle import (
            compute_bundle_hash_and_names, is_bundle_verified_on_disk,
        )
        # Storage path: data/maker_proposals.db (governance state, separate
        # from inner_memory.db; wired into Arweave via AUXILIARY_BACKUP_PATHS).
        _data_dir = config.get("data_dir", "data")
        _maker_db_path = os.path.join(_data_dir, "maker_proposals.db")
        _proposal_store = ProposalStore(db_path=_maker_db_path)
        # Maker pubkey from soul (may be None if soul not yet loaded)
        _maker_pubkey = None
        try:
            if plugin and titan_state.soul and getattr(
                    titan_state.soul, "_maker_pubkey", None):
                _maker_pubkey = str(titan_state.soul.maker_pubkey)
        except Exception:
            pass
        _titan_maker = TitanMaker(
            proposal_store=_proposal_store,
            maker_pubkey=_maker_pubkey,
        )
        _bus_target = (titan_state.bus
                       if titan_state is not None and getattr(titan_state, "bus", None) is not None
                       else getattr(plugin, "bus", None) if plugin else None)
        try:
            if _bus_target is not None:
                from titan_hcl.maker.somatic_channel import SomaticChannel
                _titan_maker.set_somatic_channel(
                    SomaticChannel(bus=_bus_target, src_module="titan_maker"))
                logger.info(
                    "[Observatory] TitanMaker SomaticChannel wired "
                    "(via %s)", type(_bus_target).__name__)
        except Exception as sc_err:
            logger.warning(
                "[Observatory] SomaticChannel wiring failed: %s", sc_err)
        # Tier 3 — wire NarrativeChannel + MakerProfile (same bus shim).
        try:
            if _bus_target is not None:
                from titan_hcl.maker.narrative_channel import NarrativeChannel
                from titan_hcl.maker.maker_profile import MakerProfile
                _narrative_ch = NarrativeChannel(
                    bus=_bus_target, src_module="titan_maker")
                _maker_profile = MakerProfile(db_path=_maker_db_path)
                _titan_maker.set_narrative_channel(_narrative_ch)
                _titan_maker._profile = _maker_profile
                logger.info(
                    "[Observatory] TitanMaker Tier 3 wired "
                    "(NarrativeChannel + MakerProfile)")
        except Exception as t3_err:
            logger.warning(
                "[Observatory] Tier 3 wiring failed: %s", t3_err)
        set_titan_maker(_titan_maker)
        logger.info(
            "[Observatory] TitanMaker substrate initialized "
            "(maker=%s, db=%s)",
            (_maker_pubkey[:16] + "...") if _maker_pubkey else "none",
            _maker_db_path)
        # Auto-seed contract bundle proposal if R8 not yet complete
        try:
            if not is_bundle_verified_on_disk():
                _bundle_hash, _contract_names = compute_bundle_hash_and_names()
                if _bundle_hash and _contract_names:
                    _titan_maker.autoseed_contract_bundle(
                        bundle_hash=_bundle_hash,
                        contract_count=len(_contract_names),
                        contract_names=_contract_names,
                        epoch=0,
                    )
                    logger.info(
                        "[Observatory] R8 contract bundle proposal "
                        "autoseeded (hash=%s..., contracts=%d)",
                        _bundle_hash[:16], len(_contract_names))
            else:
                logger.info(
                    "[Observatory] R8 contract bundle already verified "
                    "(no autoseed needed)")
        except Exception as r8_err:
            logger.warning("[Observatory] R8 autoseed failed: %s", r8_err)
    except Exception as tm_err:
        logger.warning("[Observatory] TitanMaker init failed: %s", tm_err)

    # Register routers
    from .dashboard import router as dashboard_router
    from .maker import router as maker_router
    from .webhook import router as webhook_router
    from .websocket import router as ws_router
    from .chat import router as chat_router
    from .pitch_chat import router as pitch_chat_router
    from .llm_proxy_endpoints import router as llm_proxy_router
    from .soul_diary_routes import router as soul_diary_router
    from .v6 import router as v6_router
    from .v6_deprecation import router as v6_deprecation_router

    app.include_router(dashboard_router)
    app.include_router(maker_router)
    app.include_router(webhook_router)
    app.include_router(ws_router)
    app.include_router(chat_router)
    app.include_router(pitch_chat_router)
    app.include_router(llm_proxy_router)
    # Soul-Diary public archive — read-only
    # serves the sanitized public projection; the daily X-post links here.
    app.include_router(soul_diary_router)
    app.include_router(v6_router)
    app.include_router(v6_deprecation_router)

    # Store factory args for API hot-reload
    app.state._api_factory_args = {
        "plugin": plugin, "event_bus": event_bus, "config": config, "agent": agent,
    }

    return app


def reload_api_app(current_app: FastAPI) -> FastAPI:
    """Hot-reload API by reimporting all route modules and recreating the app."""
    import importlib
    from . import dashboard, maker, webhook, websocket, chat, pitch_chat
    from . import v6_manifest, v6, v6_deprecation

    reloaded = []
    for mod in [dashboard, maker, webhook, websocket, chat,
                v6_manifest, v6, pitch_chat, v6_deprecation]:
        try:
            importlib.reload(mod)
            reloaded.append(mod.__name__.split(".")[-1])
        except Exception as e:
            logger.error("[API Reload] Failed to reload %s: %s", mod.__name__, e)

    # Rebuild app with fresh routes
    args = current_app.state._api_factory_args
    # Reload the __init__ module itself to pick up any create_app changes
    # (but NOT this function — it's already running)
    new_app = create_app(**args)

    logger.info("[API Reload] Rebuilt app with %d reloaded modules: %s",
                len(reloaded), ", ".join(reloaded))
    return new_app


async def start_server(plugin, event_bus: EventBus, config: dict | None = None, agent=None):
    """Launch the Observatory as a non-blocking uvicorn server."""
    import uvicorn

    config = config or {}
    host = config.get("host", "127.0.0.1")
    port = int(config.get("port", 7777))

    app = create_app(plugin, event_bus, config, agent=agent)

    uvi_config = uvicorn.Config(
        app=app,
        host=host,
        port=port,
        log_level="info",
        access_log=False,
    )
    server = uvicorn.Server(uvi_config)

    logger.info("[Observatory] Launching on %s:%d", host, port)

    # server.serve() is awaitable and runs until shutdown
    # The caller should wrap this in asyncio.create_task() for non-blocking
    await server.serve()

    return server
