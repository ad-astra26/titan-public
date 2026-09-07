"""titan_hcl/module_catalog.py — Canonical module catalog for guardian_hcl."""
from __future__ import annotations

import logging
import os

from titan_hcl import bus as _bus_constants
from titan_hcl.guardian_hcl import ModuleSpec
# dep-activation primitives — used by ModuleSpec
# dependencies fields in the carved catalog (mirrors plugin.py imports).
from titan_hcl.supervision import (
    Dependency, DependencyAction, DependencyKind, DependencySeverity,
)

logger = logging.getLogger(__name__)


def _mod_dep(name: str) -> Dependency:
    """declare an ENSURE_RUNNING critical MODULE dep. Used by the dep matrix population below."""
    return Dependency(
        name=name,
        kind=DependencyKind.MODULE,
        severity=DependencySeverity.CRITICAL,
        action=DependencyAction.ENSURE_RUNNING,
    )


def build_catalog(bus, guardian, *, titan_id: str, kernel=None) -> None:
    """Register the full Titan module catalog with Guardian. See module docstring."""
    from titan_hcl.params import get_params
    from titan_hcl.modules.memory_worker import memory_worker_main
    from titan_hcl.modules.llm_worker import llm_worker_main
    from titan_hcl.modules.agno_worker import agno_worker_main
    from titan_hcl.modules.body_worker import body_worker_main
    from titan_hcl.modules.mind_worker import mind_worker_main
    # spirit_worker retired — its L3 engines live
    # cognitive_worker / Rust daemons; the heartbeat stub is gone.
    from titan_hcl.modules.media_worker import media_worker_main
    from titan_hcl.modules.language_worker import language_worker_main
    from titan_hcl.modules.meta_teacher_worker import meta_teacher_worker_main
    from titan_hcl.modules.cgn_worker import cgn_worker_main
    from titan_hcl.modules.knowledge_worker import knowledge_worker_main
    from titan_hcl.modules.emot_cgn_worker import emot_cgn_worker_main
    from titan_hcl.modules.timechain_worker import timechain_worker_main
    from titan_hcl.modules.backup_orchestrator import backup_orchestrator_main
    from titan_hcl.persistence_entry import imw_main

    _spawn_grad = get_params("microkernel").get(
        "spawn_graduated_workers_enabled", False)

    # IMW — Inner Memory Writer Service. Registered FIRST so other modules
    # that write to inner_memory.db can connect on startup.
    # Autostart only when persistence.enabled=true in config.toml.
    _persistence_cfg = get_params("persistence")
    _imw_enabled = bool(_persistence_cfg.get("enabled", False))
    _data_dir_raw = get_params("memory_and_storage").get("data_dir", "./data")
    imw_config = {
        **_persistence_cfg,
        "db_path": _persistence_cfg.get("db_path") or (_data_dir_raw.rstrip("/") + "/inner_memory.db"),
    }
    guardian.register(ModuleSpec(
        name="imw",
        layer="L1",  # Microkernel v2 — L1 persistence service (writer for inner_memory.db, L1's DB)
        entry_fn=imw_main,
        config=imw_config,
        rss_limit_mb=300,  # asyncio + sqlite3 + msgpack only; stays lean
        autostart=_imw_enabled,   # Only start when master switch flipped on
        lazy=False,
        heartbeat_timeout=60.0,
        reply_only=True,  # IMW IPC is via unix socket, not bus broadcasts
        start_method="spawn",
        boot_priority="mandatory",
        # imw is a reply_only Unix-socket persistence daemon — no SHM lifecycle
        # slot; excluded from the /v6/readiness roster.
        reports_lifecycle_slot=False,
    ))

    from titan_hcl.modules.output_verifier_worker import (
        output_verifier_worker_main,
    )
    _ov_subproc_enabled = bool(
        get_params("microkernel").get(
            "a8_output_verifier_subprocess_enabled", False))
    guardian.register(ModuleSpec(
        name="output_verifier",
        layer="L2",  # security/verification gate — L2 service
        entry_fn=output_verifier_worker_main,
        config={},  # reads info_banner/memory_and_storage/network via get_params
        rss_limit_mb=400,    # Ed25519 + regex patterns + signature chain
        autostart=_ov_subproc_enabled,  # Only when flag flipped
        lazy=False,
        heartbeat_timeout=60.0,
        reply_only=True,
        start_method="spawn" if _spawn_grad else "fork",
        b2_1_swap_critical=False,  # not on hot ARC path; respawn-OK
        boot_priority="mandatory",
        dependencies=[
            _mod_dep('timechain'),
        ],
    ))


    from titan_hcl.modules.reflex_worker import reflex_worker_main
    _reflex_subproc_enabled = bool(
        get_params("microkernel").get(
            "a8_reflex_subprocess_enabled", False))
    guardian.register(ModuleSpec(
        name="reflex",
        layer="L3",  # reflex aggregation — L3 service
        entry_fn=reflex_worker_main,
        config={},  # reads info_banner/reflexes via get_params
        rss_limit_mb=300,    # stateless aggregator; tiny footprint
        autostart=_reflex_subproc_enabled,  # Only when flag flipped
        lazy=False,
        heartbeat_timeout=60.0,
        reply_only=True,
        start_method="spawn" if _spawn_grad else "fork",
        b2_1_swap_critical=False,  # per-call processor; respawn-OK
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.agency_worker import agency_worker_main
    _ag_subproc_enabled = bool(
        get_params("microkernel").get(
            "a8_agency_subprocess_enabled", False))
    guardian.register(ModuleSpec(
        name="agency_worker",
        layer="L3",  # impulse decoder + helper execution — L3 service
        entry_fn=agency_worker_main,
        config={},  # reads inference/agency/api/info_banner + helper sections via get_params
        # 8 helpers + LLM client + httpx + venice fallback + audio/art
        # buffers + sandbox subprocess — generous ceiling, the LLM fn
        # itself is light but helper.execute() can briefly spike.
        rss_limit_mb=600,
        autostart=_ag_subproc_enabled,  # Only when flag flipped
        lazy=False,
        heartbeat_timeout=120.0,  # LLM call can take 60s legitimately
        reply_only=True,
        start_method="spawn" if _spawn_grad else "fork",
        b2_1_swap_critical=False,  # impulse decoder is not on swap critical path
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.warning_monitor_worker import (
        warning_monitor_worker_main,
    )
    _wm_cfg = get_params("warning_monitor")
    guardian.register(ModuleSpec(
        name="warning_monitor",
        layer="L3",  # observability service — same tier as observatory
        entry_fn=warning_monitor_worker_main,
        config=_wm_cfg,
        rss_limit_mb=300,    # tail + small in-memory aggregations only
        autostart=True,       # Always on — visibility is non-negotiable
        lazy=False,
        heartbeat_timeout=120.0,
        reply_only=False,
        broadcast_topics=[_bus_constants.SILENT_SWALLOW_REPORT],
        start_method="spawn" if _spawn_grad else "fork",
        b2_1_swap_critical=False,  # M5: light-state worker; respawn-OK
        boot_priority="mandatory",
    ))

    from titan_hcl.modules.health_monitor_worker import (
        health_monitor_worker_main,
    )
    guardian.register(ModuleSpec(
        name="health_monitor",
        layer="L3",  # observability + advisory service
        entry_fn=health_monitor_worker_main,
        config={},  # _discover_plugins resolves solana/health_monitor + per-plugin sections via get_params
        rss_limit_mb=150,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[_bus_constants.MODULE_SHUTDOWN],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="mandatory",
    ))

    from titan_hcl.modules.pattern_logic_worker import pattern_logic_worker_main
    try:
        _pl_cfg = dict(get_params("pattern_logic") or {})
    except Exception:  # noqa: BLE001
        _pl_cfg = {}
    _pl_enabled = bool(_pl_cfg.get("enabled", True))  # all-flags-default-ON
    guardian.register(ModuleSpec(
        name="pattern_logic",
        layer="L2",
        entry_fn=pattern_logic_worker_main,
        config={"pattern_logic": _pl_cfg,
                "memory_and_storage": dict(get_params("memory_and_storage") or {})},
        rss_limit_mb=600,    # bge-small embedder (~130MB) + duckdb + numpy passes
        autostart=_pl_enabled,
        lazy=False,
        heartbeat_timeout=120.0,  # the bounded-cadence pass can hold the GIL briefly
        reply_only=False,         # needs the CGN_IMPASSE broadcast trigger
        broadcast_topics=["CGN_IMPASSE", _bus_constants.MODULE_SHUTDOWN],
        start_method="spawn" if _spawn_grad else "fork",
        b2_1_swap_critical=False,  # respawn-OK; duckdb reloads, snapshots re-read
        boot_priority="post_boot",  # depends on synthesis/cgn feeds; degrades gracefully
    ))

    _obs_persistence_cfg = get_params("persistence").get("observatory", {})
    _obs_writer_enabled = bool(_obs_persistence_cfg.get("enabled", False))
    # Per-instance defaults — namespaced so the two writers don't collide
    # on socket/WAL/journal/metrics paths. Maker can override any of these
    # in [persistence_observatory] in config.toml.
    _obs_data_dir = _data_dir_raw.rstrip("/")
    _obs_writer_config = {
        # Inherit defaults from main IMW; override the per-instance paths.
        **_persistence_cfg,
        **_obs_persistence_cfg,
        "socket_path": _obs_persistence_cfg.get(
            "socket_path", "data/run/observatory_writer.sock"),
        "wal_path": _obs_persistence_cfg.get(
            "wal_path", "data/run/observatory_writer.wal"),
        "journal_dir": _obs_persistence_cfg.get(
            "journal_dir", "data/run"),
        "db_path": _obs_persistence_cfg.get(
            "db_path", _obs_data_dir + "/observatory.db"),
        "shadow_db_path": _obs_persistence_cfg.get(
            "shadow_db_path", _obs_data_dir + "/observatory_shadow.db"),
    }
    guardian.register(ModuleSpec(
        name="observatory_writer",
        layer="L3",  # Microkernel v2 — L3 persistence service (writer for observatory.db, L3's DB)
        entry_fn=imw_main,                    # reuse same entry — fully parameterized by config
        config=_obs_writer_config,
        rss_limit_mb=300,
        autostart=_obs_writer_enabled,        # default OFF until Maker flips
        lazy=False,
        heartbeat_timeout=60.0,
        reply_only=True,                       # Unix-socket IPC, no bus broadcasts
        # spawn-mode (same rationale as 'imw' above
        # multi-threaded asyncio + heartbeat + bus-watcher; fork from
        # multi-threaded guardian_hcl deadlocks on inherited locks).
        start_method="spawn",
        boot_priority="post_boot",
        # Unix-socket persistence daemon — no SHM lifecycle slot.
        reports_lifecycle_slot=False,
    ))

    for _w_name, _w_subkey, _w_default_db in (
        ("social_graph_writer", "social_graph", "social_graph.db"),
        ("events_teacher_writer", "events_teacher", "events_teacher.db"),
        ("consciousness_writer", "consciousness", "consciousness.db"),
    ):
        _w_cfg_section = get_params("persistence").get(_w_subkey, {})
        _w_enabled = bool(_w_cfg_section.get("enabled", False))
        _w_sock_default = f"data/run/{_w_name}.sock"
        _w_wal_default = f"data/run/{_w_name}.wal"
        _w_db_default = f"{_obs_data_dir}/{_w_default_db}"
        _w_shadow_default = f"{_obs_data_dir}/{_w_default_db.replace('.db', '_shadow.db')}"
        _w_writer_config = {
            **_persistence_cfg,
            **_w_cfg_section,
            "socket_path": _w_cfg_section.get("socket_path", _w_sock_default),
            "wal_path": _w_cfg_section.get("wal_path", _w_wal_default),
            "journal_dir": _w_cfg_section.get("journal_dir", "data/run"),
            "db_path": _w_cfg_section.get("db_path", _w_db_default),
            "shadow_db_path": _w_cfg_section.get(
                "shadow_db_path", _w_shadow_default),
        }
        guardian.register(ModuleSpec(
            name=_w_name,
            layer="L3",
            entry_fn=imw_main,
            config=_w_writer_config,
            rss_limit_mb=300,
            autostart=_w_enabled,
            lazy=False,
            heartbeat_timeout=60.0,
            reply_only=True,
            # spawn-mode (same rationale as 'imw'
            # 'observatory_writer' above).
            start_method="spawn",
            # Unix-socket persistence daemon — no SHM lifecycle slot.
            reports_lifecycle_slot=False,
        ))

    # Memory module (FAISS + Kuzu + DuckDB)
    memory_config = {
        **get_params("inference"),
        **get_params("memory_and_storage"),
    }
    guardian.register(ModuleSpec(
        name="memory",
        layer="L2",  # Microkernel v2 — L2 cognitive substrate (FAISS+Kuzu+DuckDB)
        entry_fn=memory_worker_main,
        config=memory_config,
        rss_limit_mb=2000,
        autostart=True,
        lazy=False,
        heartbeat_timeout=120.0,  # Memory queries can block for 30s+
        reply_only=True,  # Memory only needs targeted QUERY messages, not broadcasts
        start_method="spawn" if _spawn_grad else "fork",
        boot_priority="post_boot",
    ))


    guardian.register(ModuleSpec(
        name="llm",
        layer="L3",  # Microkernel v2 — L3 pluggable (Agno inference, human-time)
        entry_fn=llm_worker_main,
        config=get_params("inference"),
        rss_limit_mb=1000,
        autostart=True,  # Changed: Language Teacher needs llm at boot
        lazy=False,
        heartbeat_timeout=120.0,  # LLM calls can block 30s+; match Spirit/Memory timeout
        broadcast_topics=[_bus_constants.LLM_TEACHER_REQUEST],
        start_method="spawn" if _spawn_grad else "fork",
        boot_priority="post_boot",
    ))

    _agno_cfg = {
        **get_params("inference"),
        **get_params("agent"),
    }
    # Surface the [agent] block as a nested key for downstream usage too
    _agno_cfg["agent"] = get_params("agent")
    _agno_cfg["inference"] = get_params("inference")
    _agno_cfg["chat"] = get_params("chat")
    _agno_cfg["synthesis"] = get_params("synthesis")
    guardian.register(ModuleSpec(
        name="agno_worker",
        layer="L2",  # Microkernel v2 — L2 module (chat pipeline owner)
        entry_fn=agno_worker_main,
        config=_agno_cfg,
        rss_limit_mb=1000,
        autostart=True,
        lazy=False,
        heartbeat_timeout=180.0,
        broadcast_topics=[
            _bus_constants.CHAT_REQUEST,
            _bus_constants.CHAT_STREAM_REQUEST,
            _bus_constants.KERNEL_EPOCH_TICK,
            _bus_constants.SAVE_NOW,
            _bus_constants.DREAM_INBOX_REPLAY,
            _bus_constants.META_SKILL_COMPILED,
            _bus_constants.META_SKILL_REJECTED,
            # fold-in: CGN lexicon snapshot refresh. agno
            # refreshes plugin.cgn_lexicon on this event so the P7
            # _ground_for_goal_hook returns real concept_ids.
            _bus_constants.CGN_LEXICON_UPDATED,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=True,  # data/agno_sessions.db is critical-data
        boot_priority="post_boot",
        dependencies=[
            _mod_dep('memory'),
            _mod_dep('output_verifier'),
            _mod_dep('timechain'),
        ],
    ))

    # Body module (5DT somatic sensors — lightweight, always-on)
    # Note: RSS includes inherited parent process memory from fork (~250MB),
    # so limit must account for that baseline.
    body_config = {
        **get_params("body"),
        "api_port": int(get_params("api").get("port", 7777)),
        "microkernel": get_params("microkernel"),
    }
    guardian.register(ModuleSpec(
        name="body",
        layer="L1",  # Microkernel v2 — L1 Trinity daemon (5DT somatic)
        entry_fn=body_worker_main,
        config=body_config,
        rss_limit_mb=800,
        autostart=True,  # Body senses must always be active
        lazy=False,
        broadcast_topics=[
            _bus_constants.FILTER_DOWN, _bus_constants.FOCUS_NUDGE,
            _bus_constants.CONVERSATION_STIMULUS, _bus_constants.INTERFACE_INPUT,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        boot_priority="mandatory",
    ))

    # Mind module (MoodEngine, SocialGraph — ~200MB)
    mind_config = {
        "data_dir": get_params("memory_and_storage").get("data_dir", "./data"),
        # Microkernel / — shm feature flags
        # (same passthrough pattern as body/spirit; without this,
        # mind shm fast-path is silently no-op).
        "microkernel": get_params("microkernel"),
    }
    # mind drain at modules/mind_worker.py consumes these broadcasts;
    # MODULE_SHUTDOWN + QUERY are targeted. OUTER_SOURCES_SNAPSHOT dropped
    # mind_worker now reads outer-source state SHM-direct.
    guardian.register(ModuleSpec(
        name="mind",
        layer="L1",  # Microkernel v2 — L1 Trinity daemon (5DT cognitive)
        entry_fn=mind_worker_main,
        config=mind_config,
        rss_limit_mb=700,
        autostart=True,  # Mind senses should always be active
        lazy=False,
        broadcast_topics=[
            _bus_constants.FILTER_DOWN, _bus_constants.FOCUS_NUDGE,
            _bus_constants.CONVERSATION_STIMULUS, _bus_constants.INTERFACE_INPUT,
            _bus_constants.SENSE_VISUAL, _bus_constants.SENSE_AUDIO,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        boot_priority="mandatory",
    ))


    cognitive_worker_config = {
        "data_dir": get_params("memory_and_storage").get("data_dir", "./data"),
        # Microkernel flag passthrough — cognitive_worker_main checks it
        # defensively even though registration is already gated.
        "microkernel": get_params("microkernel"),
        # Banner config for titan_id resolution.
        "info_banner": get_params("info_banner"),
        "titan_vm": get_params("titan_vm"),
    }
    from titan_hcl.modules.cognitive_worker import (
        cognitive_worker_main,
        _COGNITIVE_WORKER_SUBSCRIBE_TOPICS,
    )
    from titan_hcl.modules.expression_worker import (
        expression_worker_main,
        _EXPRESSION_WORKER_SUBSCRIBE_TOPICS,
    )
    guardian.register(ModuleSpec(
        name="cognitive_worker",
        layer="L2",  # Microkernel v2 — L2 (cognitive engine host)
        entry_fn=cognitive_worker_main,
        config=cognitive_worker_config,
        rss_limit_mb=2000,  # ReasoningEngine + MetaReasoningEngine + V5 NS net
        autostart=True,     # Required for /v4/* cognitive routes to populate
        lazy=False,
        heartbeat_timeout=120.0,  # Cognitive epoch can include LLM calls
        start_method="spawn" if _spawn_grad else "fork",
        broadcast_topics=_COGNITIVE_WORKER_SUBSCRIBE_TOPICS,
        boot_priority="post_boot",
        dependencies=[
            _mod_dep('memory'),
        ],
    ))

    guardian.register(ModuleSpec(
        name="expression_worker",
        layer="L2",
        entry_fn=expression_worker_main,
        config={
            "data_dir": get_params("memory_and_storage").get("data_dir", "./data"),
            "microkernel": get_params("microkernel"),
            "info_banner": get_params("info_banner"),
        },
        rss_limit_mb=400,   # ExpressionManager + 6 composites is light
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=_EXPRESSION_WORKER_SUBSCRIBE_TOPICS,
        start_method="spawn" if _spawn_grad else "fork",
        boot_priority="post_boot",
        dependencies=[
            _mod_dep('cognitive_worker'),
        ],
    ))

    if get_params("microkernel").get("outer_interface_worker_enabled", True):
        outer_interface_worker_config = {
            "data_dir": get_params("memory_and_storage").get("data_dir", "./data"),
            "microkernel": get_params("microkernel"),
            "info_banner": get_params("info_banner"),
            "outer_interface":   get_params("outer_interface"),
            "self_exploration":  get_params("self_exploration"),
            "action_decoder":    get_params("action_decoder"),
            "action_narrator":   get_params("action_narrator"),
            "kin":               get_params("kin"),
        }
        from titan_hcl.modules.outer_interface_worker import outer_interface_worker_main
        guardian.register(ModuleSpec(
            name="outer_interface_worker",
            layer="L2",
            entry_fn=outer_interface_worker_main,
            config=outer_interface_worker_config,
            rss_limit_mb=500,
            autostart=True,
            lazy=False,
            heartbeat_timeout=60.0,
            broadcast_topics=[
                _bus_constants.REASONING_STATS_UPDATED, _bus_constants.NEUROMOD_STATS_UPDATED,
                _bus_constants.CHI_UPDATED, _bus_constants.KERNEL_EPOCH_TICK,
                _bus_constants.EXPRESSION_FIRED, _bus_constants.CONVERSATION_STIMULUS,
                _bus_constants.SPEAK_REQUEST_PENDING, _bus_constants.GREAT_KIN_PULSE,
            ],
            b2_1_swap_critical=False,
            start_method="spawn" if _spawn_grad else "fork",
            boot_priority="post_boot",
        ))

    if get_params("microkernel").get("self_reflection_worker_enabled", True):
        self_reflection_worker_config = {
            "data_dir": get_params("memory_and_storage").get("data_dir", "./data"),
            "microkernel": get_params("microkernel"),
            "info_banner": get_params("info_banner"),
            "self_reflection":  get_params("self_reflection"),
            "self_reasoning":   get_params("self_reasoning"),
            "prediction":       get_params("prediction_engine"),
            "cgn":              get_params("cgn"),
        }
        from titan_hcl.modules.self_reflection_worker import self_reflection_worker_main
        guardian.register(ModuleSpec(
            name="self_reflection_worker",
            layer="L2",
            entry_fn=self_reflection_worker_main,
            config=self_reflection_worker_config,
            rss_limit_mb=800,
            autostart=True,
            lazy=False,
            heartbeat_timeout=90.0,
            broadcast_topics=[
                _bus_constants.REASONING_STATS_UPDATED, _bus_constants.META_REASONING_STATS_UPDATED,
                _bus_constants.EXPERIENCE_STIMULUS, _bus_constants.DREAMING_STATE_UPDATED,
                _bus_constants.CGN_CROSS_INSIGHT, _bus_constants.KERNEL_EPOCH_TICK,
                _bus_constants.META_INTROSPECT_REQUEST,
            ],
            b2_1_swap_critical=True,
            start_method="spawn" if _spawn_grad else "fork",
            boot_priority="post_boot",
            dependencies=[
                _mod_dep('cognitive_worker'),
            ],
        ))

    if get_params("microkernel").get("social_worker_enabled", False):
        social_worker_config = {
            "data_dir": get_params("memory_and_storage").get("data_dir", "./data"),
            "microkernel": get_params("microkernel"),
            "info_banner": get_params("info_banner"),
            # social_x section carries: gateway db path, archetype configs,
            # canonical_poller_titan_id, recency-boost tunables, post limits.
            "social_x": get_params("social_x"),
        }
        from titan_hcl.modules.social_worker import social_worker_main
        guardian.register(ModuleSpec(
            name="social_worker",
            layer="L2",
            entry_fn=social_worker_main,
            config=social_worker_config,
            rss_limit_mb=500,
            autostart=True,
            lazy=False,
            heartbeat_timeout=120.0,
            broadcast_topics=[
                _bus_constants.EXPRESSION_FIRED,
                _bus_constants.MEDITATION_COMPLETE,
                _bus_constants.KIN_SIGNAL,
                _bus_constants.SOCIAL_RECEIVED,
                _bus_constants.SOCIAL_CATALYST,
                _bus_constants.MENTION_RECEIVED,
                _bus_constants.FELT_EXPERIENCE_CAPTURED,
                _bus_constants.ENGAGEMENT_SNAPSHOT_TAKEN,
            ],
            start_method="spawn" if _spawn_grad else "fork",
            boot_priority="post_boot",
            dependencies=[
                _mod_dep('social_graph'),
            ],
        ))

    from titan_hcl.modules.social_graph_worker import (
        social_graph_worker_main,
    )
    guardian.register(ModuleSpec(
        name="social_graph",
        layer="L2",
        entry_fn=social_graph_worker_main,
        config={
            "data_dir": get_params("memory_and_storage").get("data_dir", "./data"),
            "info_banner": get_params("info_banner"),
            "social_graph": get_params("social_graph"),
        },
        rss_limit_mb=150,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[
            _bus_constants.MODULE_SHUTDOWN,
            _bus_constants.SAVE_NOW,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=True,
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.metabolism_worker import (
        metabolism_worker_main,
    )
    guardian.register(ModuleSpec(
        name="metabolism",
        layer="L2",
        entry_fn=metabolism_worker_main,
        config={
            "growth_metrics": get_params("growth_metrics"),
            "network": get_params("network"),
            "info_banner": get_params("info_banner"),
        },
        rss_limit_mb=100,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[
            _bus_constants.SOLANA_BALANCE_UPDATED,
            _bus_constants.MODULE_SHUTDOWN,
            _bus_constants.SAVE_NOW,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.journey_persistence_worker import (
        journey_persistence_worker_main,
    )
    _journey_cfg = {
        "info_banner": get_params("info_banner"),
        "consciousness_db": get_params("memory_and_storage").get("consciousness_db", "./data/consciousness.db"),
    }
    guardian.register(ModuleSpec(
        name="journey_persistence",
        layer="L2",
        entry_fn=journey_persistence_worker_main,
        config=_journey_cfg,
        rss_limit_mb=150,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[
            _bus_constants.BODY_BALANCE_GIFT,
            _bus_constants.MIND_BALANCE_GIFT,
            _bus_constants.MODULE_SHUTDOWN,
            _bus_constants.SAVE_NOW,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.corrective_events_persistence_worker import (
        corrective_events_persistence_worker_main,
    )
    guardian.register(ModuleSpec(
        name="corrective_events_persistence",
        layer="L2",
        entry_fn=corrective_events_persistence_worker_main,
        config=_journey_cfg,  # same consciousness_db path + info_banner
        rss_limit_mb=150,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[
            _bus_constants.EXTREME_IMBALANCE_DETECTED,
            _bus_constants.CORRECTIVE_NUDGE,
            _bus_constants.MODULE_SHUTDOWN,
            _bus_constants.SAVE_NOW,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.life_force_worker import (
        life_force_worker_main,
    )
    guardian.register(ModuleSpec(
        name="life_force",
        layer="L2",
        entry_fn=life_force_worker_main,
        config={
            "life_force": get_params("life_force"),
            "info_banner": get_params("info_banner"),
        },
        rss_limit_mb=100,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[
            _bus_constants.KERNEL_EPOCH_TICK,
            _bus_constants.DREAM_STATE_CHANGED,
            _bus_constants.MEDITATION_COMPLETE,
            _bus_constants.EXPRESSION_FIRED,
            _bus_constants.NEUROMOD_STATS_UPDATED,
            _bus_constants.MODULE_SHUTDOWN,
            _bus_constants.SAVE_NOW,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.studio_worker import studio_worker_main
    guardian.register(ModuleSpec(
        name="studio",
        layer="L2",
        entry_fn=studio_worker_main,
        config={
            "titan_id": get_params("network").get(
                "titan_id"),
            "expressive": get_params("expressive"),
            "inference": get_params("inference"),
        },
        rss_limit_mb=200,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[
            _bus_constants.KERNEL_EPOCH_TICK,
            _bus_constants.MODULE_SHUTDOWN,
            _bus_constants.SAVE_NOW,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.dream_state_worker import (
        dream_state_worker_main,
    )
    guardian.register(ModuleSpec(
        name="dream_state",
        layer="L2",
        entry_fn=dream_state_worker_main,
        config={
            "titan_id": get_params("network").get(
                "titan_id"),
        },
        rss_limit_mb=200,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[
            _bus_constants.DREAMING_STATE_UPDATED,
            _bus_constants.KERNEL_EPOCH_TICK,
            _bus_constants.MODULE_SHUTDOWN,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.synthesis_worker import synthesis_worker_main
    guardian.register(ModuleSpec(
        name="synthesis",
        layer="L2",
        entry_fn=synthesis_worker_main,
        config={
            "titan_id": get_params("network").get(
                "titan_id"),
            "memory_db_path": os.path.join(
                get_params("memory_and_storage").get(
                    "data_dir", "./data"),
                "synthesis.duckdb"),
            "inference": dict(get_params("inference") or {}),
            "synthesis": dict(get_params("synthesis") or {}),
        },
        rss_limit_mb=700,
        autostart=True,
        lazy=False,
        heartbeat_timeout=180.0,
        broadcast_topics=[
            _bus_constants.MEMORY_RETRIEVAL_USED,
            # Operator-closure C1: per-TURN knowledge-moment signal
            # from agno (post-LLM). synthesis_worker's SovereigntyRatioMeter
            # records the per-turn denominator from this (not per-item).
            _bus_constants.KNOWLEDGE_MOMENT,
            # Operator-closure C2: chat-time self-oracle tool (coding_
            # sandbox) ships its pre-computed verdict → OracleRouter companion
            # buffer → dream-boundary OracleVerdictBatch flush (coverage).
            _bus_constants.TOOL_CALL_VERDICT_RECORD,
            # v1.1 (S2) — the self_learning
            # worker's distilled macro-strategy → write the Reasoning node under Self.
            _bus_constants.SELF_LEARN_MACRO_READY,
            # Unified failure-replay loop (EEL-B2 / mastery) — agency's
            # corrector → enqueue a new failure / report a revisit outcome. Synthesis
            # owns the failed_attempts store + the revisit driver.
            _bus_constants.FAILED_ATTEMPT_ENQUEUE,
            _bus_constants.FAILED_ATTEMPT_REVISIT_RESULT,
            _bus_constants.AUTONOMOUS_SKILL_SCORE,
            # (DK.1) — memory_worker anchored a confirmed research
            # finding → seed the declarative `Engram` concept (sole spine writer).
            _bus_constants.RESEARCH_CONCEPT_SEED,
            _bus_constants.RESEARCH_CONFIRMED,
            # (C1′) — agno PostHook's non-verifiable turn (direct/research/IDK)
            # → graph a Reasoning(kind='turn') record (reward=NULL, judged later).
            _bus_constants.TURN_REASONING_RECORD,
            # a Maker rating → graph a MakerAssessment bond node under Self.
            _bus_constants.MAKER_ASSESSMENT_RECORD,
            # a fact ABOUT the Maker → graph a
            # MakerFact under the Maker hub (Self → SELF_HAS_MAKER → Maker → MakerFact).
            _bus_constants.MAKER_FACT_RECORD,
            # a verified Maker-presence
            # (api edge → here) → cross-platform maker_bond → DA affective nudge.
            _bus_constants.MAKER_PRESENCE_VERIFIED,
            # a non-Maker chat
            # turn (agno PostHook) → PresenceCapture records the asserted-identity
            # autobiographical atom (the Maker rides MAKER_PRESENCE_VERIFIED above).
            _bus_constants.PERSON_TURN_PRESENCE,
            _bus_constants.CYCLE_CLOSED,
            _bus_constants.TIMECHAIN_SEALED,
            _bus_constants.RETRIEVAL_SAMPLE,
            _bus_constants.MAINTAIN_BUNDLE,
            _bus_constants.DREAM_STATE_CHANGED,
            _bus_constants.SYNTHESIS_FORK_COMMAND,
            _bus_constants.SYNTHESIS_BUFFER_COMMAND,
            _bus_constants.META_SKILL_COMPILATION_CANDIDATE,
            _bus_constants.META_SKILL_COMPILED,
            _bus_constants.META_SKILL_VERIFIED,
            _bus_constants.META_SKILL_REJECTED,
            _bus_constants.META_SKILL_SOFT_RETIRED,
            _bus_constants.SKILL_REPAIR_FORK_SPAWNED,
            _bus_constants.USER_FEEDBACK_SIGNAL,
            # Affective Grounding Loop chain_reuse — agno emits KNOWLEDGE_REUSE_HIT
            # on a knowledge-cache reuse; synthesis folds it into the chain_reuse nudge.
            _bus_constants.KNOWLEDGE_REUSE_HIT,
            _bus_constants.CGN_CONCEPT_GROUNDED,
            _bus_constants.KERNEL_EPOCH_TICK,
            _bus_constants.MODULE_SHUTDOWN,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="post_boot",
        dependencies=[
            _mod_dep('timechain'),
            _mod_dep('memory'),
        ],
    ))

    from titan_hcl.modules.felt_teaching_worker import felt_teaching_worker_main
    guardian.register(ModuleSpec(
        name="felt_teaching",
        layer="L2",
        entry_fn=felt_teaching_worker_main,
        config={},  # reads cgn/info_banner/inference via get_params
        rss_limit_mb=300,    # lean consumer; record_outcome-only (no SHM weight load)
        autostart=True,
        lazy=False,
        heartbeat_timeout=120.0,  # a felt-perturbation LLM call can take ~30s
        broadcast_topics=[
            _bus_constants.ENGRAM_FELT_CANDIDATE,
            _bus_constants.CGN_CONCEPT_GROUNDED,
            _bus_constants.MODULE_SHUTDOWN,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,  # own store is rebuildable from the bus events
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.soul_diary_worker import soul_diary_worker_main
    guardian.register(ModuleSpec(
        name="soul_diary",
        layer="L2",
        entry_fn=soul_diary_worker_main,
        config={"soul_diary": get_params("soul_diary")},  # only mint_enabled(config) reads it; provider/network via get_params
        rss_limit_mb=300,    # lean orchestrator + one httpx LLM call/day
        autostart=True,
        lazy=False,
        heartbeat_timeout=120.0,  # a daily compose can take ~30-90s
        broadcast_topics=[
            _bus_constants.MEDITATION_COMPLETE,
            _bus_constants.MODULE_SHUTDOWN,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,  # writes are atomic-immediate; nothing to flush
        boot_priority="post_boot",
    ))

    _self_learning_enabled = bool(
        ((get_params("synthesis") or {}).get("self_learning", {}) or {}).get(
            "enabled", False))
    from titan_hcl.modules.self_learning_worker import self_learning_worker_main
    guardian.register(ModuleSpec(
        name="self_learning",
        layer="L2",
        entry_fn=self_learning_worker_main,
        config={"synthesis": get_params("synthesis")},  # _cfg override seam reads config[synthesis][self_learning]
        rss_limit_mb=250,    # numpy policy + a small duckdb; no LLM, no SHM weight load
        autostart=_self_learning_enabled,   # only when the flag is flipped on
        lazy=False,
        heartbeat_timeout=120.0,
        broadcast_topics=[
            _bus_constants.SELF_LEARN_DECISION,
            _bus_constants.SELF_LEARN_REWARD,
            _bus_constants.MODULE_SHUTDOWN,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,  # policy is saved on every update; nothing to flush
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.observatory_worker import (
        observatory_worker_main,
        V4_EVENT_TYPES as _OBSERVATORY_V4_EVENT_TYPES,
    )
    guardian.register(ModuleSpec(
        name="observatory",
        layer="L3",
        entry_fn=observatory_worker_main,
        config={
            "titan_id": get_params("network").get(
                "titan_id"),
            "frontend": get_params("frontend"),
        },
        rss_limit_mb=150,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[
            *_OBSERVATORY_V4_EVENT_TYPES,
            _bus_constants.MODULE_SHUTDOWN,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="mandatory",
    ))

    from titan_hcl.modules.meditation_worker import (
        meditation_worker_main,
    )
    guardian.register(ModuleSpec(
        name="meditation",
        layer="L2",
        entry_fn=meditation_worker_main,
        config={
            "titan_id": get_params("network").get(
                "titan_id"),
        },
        rss_limit_mb=150,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[
            _bus_constants.MEDITATION_REQUEST,
            _bus_constants.MEDITATION_FORCE_END,
            _bus_constants.EXPRESSION_FIRED,
            _bus_constants.KERNEL_EPOCH_TICK,
            # MODULE_READY removed — meditation_worker no longer
            # waits on memory's MODULE_READY broadcast
            # (Guardian's pre-start activation guarantees dep readiness).
            _bus_constants.SAVE_NOW,
            _bus_constants.MODULE_SHUTDOWN,
        ],
        dependencies=[
            Dependency(
                name="memory",
                kind=DependencyKind.MODULE,
                severity=DependencySeverity.CRITICAL,
                action=DependencyAction.ENSURE_RUNNING,
                check=lambda: guardian.is_running("memory"),
            ),
            # adds timechain to
            # meditation's deps (meditation persists its anchor block via
            # TimeChain on every cycle close).
            _mod_dep("timechain"),
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.sovereignty_worker import (
        sovereignty_worker_main,
    )
    guardian.register(ModuleSpec(
        name="sovereignty",
        layer="L2",
        entry_fn=sovereignty_worker_main,
        config={},
        rss_limit_mb=150,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[
            _bus_constants.MODULE_SHUTDOWN,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="mandatory",
        dependencies=[
            _mod_dep('timechain'),
        ],
    ))

    from titan_hcl.modules.interface_advisor_worker import (
        interface_advisor_worker_main,
    )
    guardian.register(ModuleSpec(
        name="interface_advisor",
        layer="L2",
        entry_fn=interface_advisor_worker_main,
        config={
            "titan_id": get_params("network").get(
                "titan_id"),
        },
        rss_limit_mb=100,
        autostart=True,
        lazy=False,
        heartbeat_timeout=60.0,
        broadcast_topics=[
            _bus_constants.MODULE_SHUTDOWN,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        critical_data_writer=False,
        boot_priority="post_boot",
    ))

    from titan_hcl.modules.ns_worker import ns_worker_main
    from titan_hcl.modules.neuromod_worker import neuromod_worker_main
    from titan_hcl.modules.hormonal_worker import hormonal_worker_main

    _state_worker_config = {}
    _mk = get_params("microkernel") or {}

    _STATE_WORKER_BROADCAST_TOPICS = [
        _bus_constants.MODULE_SHUTDOWN,
        _bus_constants.KERNEL_EPOCH_TICK,
        _bus_constants.EPOCH_TICK,
        _bus_constants.SAVE_NOW,
    ]
    _NS_WORKER_BROADCAST_TOPICS = _STATE_WORKER_BROADCAST_TOPICS + [
        _bus_constants.ACTION_RESULT,
    ]
    _HORMONAL_WORKER_BROADCAST_TOPICS = _STATE_WORKER_BROADCAST_TOPICS + [
        _bus_constants.HORMONE_STIMULUS,
    ]
    if _mk.get("shm_ns_enabled", True):
        guardian.register(ModuleSpec(
            name="ns_module",
            layer="L2",  # NeuralNervousSystem owner — L2 cognitive support
            entry_fn=ns_worker_main,
            config=_state_worker_config,
            rss_limit_mb=400,   # NeuralReflexNet + 11 program registers; lean
            autostart=True,     # Required for /v4/nervous-system + titanvm_registers slot
            lazy=False,
            heartbeat_timeout=60.0,
            start_method="spawn" if _spawn_grad else "fork",
            broadcast_topics=_NS_WORKER_BROADCAST_TOPICS,
            boot_priority="post_boot",
        ))
    if _mk.get("shm_neuromod_enabled", True):
        guardian.register(ModuleSpec(
            name="neuromod_module",
            layer="L2",  # NeuromodulatorSystem owner
            entry_fn=neuromod_worker_main,
            config=_state_worker_config,
            rss_limit_mb=400,
            autostart=True,     # Required for neuromod_state.bin slot freshness
            lazy=False,
            heartbeat_timeout=60.0,
            start_method="spawn" if _spawn_grad else "fork",
            broadcast_topics=_STATE_WORKER_BROADCAST_TOPICS,
            boot_priority="post_boot",
        ))
    if _mk.get("shm_hormonal_enabled", True):
        guardian.register(ModuleSpec(
            name="hormonal_module",
            layer="L2",  # HormonalSystem owner
            entry_fn=hormonal_worker_main,
            config=_state_worker_config,
            rss_limit_mb=400,
            autostart=True,     # Required for hormonal_state.bin slot freshness
            lazy=False,
            heartbeat_timeout=60.0,
            start_method="spawn" if _spawn_grad else "fork",
            broadcast_topics=_HORMONAL_WORKER_BROADCAST_TOPICS,
            boot_priority="post_boot",
        ))

    # Media module (image/audio perception — lazy, starts on first media)
    media_config = {
        "queue_dir": os.path.join(
            os.path.dirname(__file__), "..", "..", "data", "media_queue"
        ),
    }
    guardian.register(ModuleSpec(
        name="media",
        layer="L3",  # Microkernel v2 — L3 pluggable (expression: speech/art/music)
        entry_fn=media_worker_main,
        config=media_config,
        rss_limit_mb=800,
        autostart=True,   # Always on — art/audio generated frequently
        lazy=False,
        heartbeat_timeout=180.0,  # Image/audio digest can block 30-90s
        reply_only=True,
        start_method="spawn" if _spawn_grad else "fork",
        b2_1_swap_critical=False,  # M5: light-state worker; respawn-OK
        boot_priority="post_boot",
    ))

    # Language module (composition, teaching, vocabulary — higher cognitive)
    language_config = {
        **get_params("language"),
        "data_dir": get_params("memory_and_storage").get("data_dir", "./data"),
    }
    guardian.register(ModuleSpec(
        name="language",
        layer="L2",  # Microkernel v2 — L2 higher cognition (Language Teacher)
        entry_fn=language_worker_main,
        config=language_config,
        rss_limit_mb=500,
        autostart=True,   # Language must be ready for SPEAK_REQUEST
        lazy=False,
        heartbeat_timeout=120.0,  # Teacher LLM calls can take 30s+
        broadcast_topics=[
            _bus_constants.SPEAK_REQUEST, _bus_constants.LLM_TEACHER_RESPONSE,
            _bus_constants.META_LANGUAGE_RESULT, _bus_constants.MAKER_NARRATION_REQUEST,
            _bus_constants.CGN_DREAM_CONSOLIDATE, _bus_constants.CGN_CROSS_INSIGHT,
            _bus_constants.CGN_WEIGHTS_MAJOR, _bus_constants.CGN_KNOWLEDGE_RESP,
            _bus_constants.QUERY_RESPONSE, _bus_constants.SOCIAL_PERCEPTION,
            _bus_constants.CGN_SOCIAL_TRANSITION, _bus_constants.CGN_HAOV_VERIFY_REQ,
            _bus_constants.META_REASON_RESPONSE, _bus_constants.EPOCH_TICK,
            _bus_constants.WORD_PERTURBATION_HINT,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        boot_priority="post_boot",
        dependencies=[
            _mod_dep('llm'),
        ],
    ))

    _meta_teacher_cfg = get_params("meta_teacher")
    meta_teacher_config = {
        **_meta_teacher_cfg,
        "inference": get_params("inference"),
        "data_dir": get_params("memory_and_storage").get(
            "data_dir", "./data"),
    }
    guardian.register(ModuleSpec(
        name="meta_teacher",
        layer="L2",  # Microkernel v2 — L2 higher cognition (philosopher-critic)
        entry_fn=meta_teacher_worker_main,
        config=meta_teacher_config,
        rss_limit_mb=800,
        autostart=True,     # Worker always up so META_CHAIN_COMPLETE has a
                            # subscriber; critique gated on config[enabled]
        lazy=False,
        heartbeat_timeout=180.0,
        broadcast_topics=[_bus_constants.META_CHAIN_COMPLETE],
        start_method="spawn" if _spawn_grad else "fork",
        boot_priority="post_boot",
        dependencies=[
            _mod_dep('llm'),
        ],
    ))

    # CGN Cognitive Kernel (shared V(s) + per-consumer Q(s,a) + HAOV + Sigma)
    cgn_config = {
        "state_dir": "data/cgn",
        "db_path": get_params("memory_and_storage").get("data_dir", "./data") + "/inner_memory.db",
        "shm_path": "/dev/shm/cgn_live_weights.bin",
        "online_consolidation_every": 50,
        "shm_write_on_every_outcome": True,
        **get_params("cgn"),
    }
    guardian.register(ModuleSpec(
        name="cgn",
        layer="L2",  # Microkernel v2 — L2 concept-value state registry (per project_cgn_as_higher_state_registry.md)
        entry_fn=cgn_worker_main,
        config=cgn_config,
        rss_limit_mb=800,
        autostart=True,    # Must be ready before language/spirit need it
        lazy=False,
        heartbeat_timeout=60.0,
        reply_only=False,  # Receives broadcasts (CGN_CONSOLIDATE from spirit)
        broadcast_topics=[
            "CGN_TRANSITION", "CGN_REGISTER",
            "CGN_CONSOLIDATE", "CGN_SURPRISE",
            _bus_constants.CGN_HAOV_VERIFY_RSP, _bus_constants.CGN_INFERENCE_REQ,
            _bus_constants.CGN_KNOWLEDGE_REQ,
            _bus_constants.CGN_HAOV_RULE_APPLIED,
            # fold-in: CGN_LEXICON_UPDATED — cgn_worker
            # is the SOLE emitter. Listed here so the bus broker doesn't
            # silently drop the topic. Payload: {ts, lexicon_size, snapshot_path}.
            _bus_constants.CGN_LEXICON_UPDATED,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        boot_priority="post_boot",
    ))

    # Knowledge Worker (4th CGN consumer — knowledge acquisition + Stealth Sage)
    _data_dir = get_params("memory_and_storage").get("data_dir", "./data")
    knowledge_config = {
        "db_path": _data_dir + "/inner_memory.db",
        "cgn_state_dir": "data/cgn",
        "shm_path": "/dev/shm/cgn_live_weights.bin",
        # SearXNG + Stealth Sage
        **get_params("stealth_sage"),
        # Inference (for LLM distillation)
        **{k: v for k, v in get_params("inference").items()
           if k.startswith("ollama_cloud") or k == "inference_provider"},
        # Twitter API (for X research path)
        "twitterapi_io_key": get_params("twitter_social").get("twitterapi_io_key", ""),
        # Knowledge Pipeline v2 (router/cache/health/budgets/alerts)
        **get_params("knowledge_pipeline"),
    }
    guardian.register(ModuleSpec(
        name="knowledge",
        layer="L3",
        entry_fn=knowledge_worker_main,
        config=knowledge_config,
        rss_limit_mb=800,
        autostart=True,      # Must be ready for knowledge requests
        lazy=False,
        heartbeat_timeout=180.0,  # Research takes 10-45s + queue wait time
        reply_only=False,    # Receives CGN_KNOWLEDGE_REQ broadcasts
        broadcast_topics=[
            _bus_constants.CGN_KNOWLEDGE_REQ, _bus_constants.META_REASON_RESPONSE,
            _bus_constants.CGN_KNOWLEDGE_USAGE, _bus_constants.CGN_HAOV_VERIFY_REQ,
            _bus_constants.SEARCH_PIPELINE_BUDGET_RESET, _bus_constants.CGN_WEIGHTS_MAJOR,
            _bus_constants.CGN_CROSS_INSIGHT, _bus_constants.KNOWLEDGE_QUERY_CONCEPT,
            _bus_constants.KNOWLEDGE_SEARCH, _bus_constants.KNOWLEDGE_CONCEPTS_FOR_PERSON,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        boot_priority="post_boot",
    ))

    # TimeChain — Proof of Thought memory chain
    timechain_config = {
        **get_params("timechain"),
    }
    guardian.register(ModuleSpec(
        name="timechain",
        layer="L2",  # Microkernel v2 — L2 cognitive substrate (episodic/declarative/procedural forks)
        entry_fn=timechain_worker_main,
        config=timechain_config,
        rss_limit_mb=850,
        autostart=True,       # Must be ready before other modules emit thoughts
        lazy=False,
        heartbeat_timeout=120.0,  # Extended: integrity check + healing takes ~60s
        reply_only=False,     # Receives EPOCH_TICK, TIMECHAIN_COMMIT, etc.
        broadcast_topics=[
            # System-upgrade events (5)
            _bus_constants.SYSTEM_UPGRADE_QUEUED, _bus_constants.SYSTEM_UPGRADE_STARTING,
            _bus_constants.SYSTEM_RESUMED, _bus_constants.SYSTEM_UPGRADE_PENDING_DEFERRED,
            _bus_constants.SYSTEM_UPGRADE_THOUGHT,
            # Core timechain events (7)
            _bus_constants.TIMECHAIN_COMMIT, _bus_constants.EPOCH_TICK, _bus_constants.DREAM_STATE_CHANGED,
            _bus_constants.MEDITATION_COMPLETE, _bus_constants.EXPRESSION_FIRED,
            _bus_constants.TIMECHAIN_STATUS, _bus_constants.TIMECHAIN_QUERY,
            # Timechain query ops (5)
            _bus_constants.TIMECHAIN_RECALL, _bus_constants.TIMECHAIN_CHECK,
            _bus_constants.TIMECHAIN_COMPARE, _bus_constants.TIMECHAIN_AGGREGATE,
            _bus_constants.TIMECHAIN_SIMILAR,
            # Contract events (6)
            _bus_constants.CONTRACT_DEPLOY, _bus_constants.CONTRACT_LIST, _bus_constants.CONTRACT_STATUS,
            _bus_constants.CONTRACT_PROPOSE, _bus_constants.CONTRACT_APPROVE, _bus_constants.CONTRACT_VETO,
            # timechain_guardian heal path: owning worker for
            # HEAL_REQUEST(action="reseed_primary_fork") → idempotent reseed.
            _bus_constants.HEAL_REQUEST,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        boot_priority="mandatory",
    ))

    _spawn_ref = get_params("microkernel").get(
        "spawn_reference_worker_enabled", False)
    guardian.register(ModuleSpec(
        name="backup",
        layer="L3",  # Microkernel v2 — L3 pluggable (on-chain anchoring + 3-2-1 cold storage)
        entry_fn=backup_orchestrator_main,  # (was backup_worker_main)
        config={},  # reads backup/network/info_banner/mainnet_budget/memory_and_storage via get_params
        rss_limit_mb=500,
        autostart=True,       # Must be ready by 1st meditation of the day
        lazy=False,
        heartbeat_timeout=600.0,  # Personality+TimeChain tarball build + upload can take 4-6 min
        reply_only=False,     # Subscribes to MEDITATION_COMPLETE + BACKUP_TRIGGER_MANUAL broadcasts
        start_method="spawn" if _spawn_ref else "fork",
        b2_1_swap_critical=False,  # M5: light-state worker; respawn-OK
        broadcast_topics=[
            _bus_constants.MEDITATION_COMPLETE,
            _bus_constants.BACKUP_TRIGGER_MANUAL,
            _bus_constants.BACKUP_CLEAR_HALT,
        ],
        boot_priority="post_boot",
        dependencies=[
            _mod_dep('timechain'),
        ],
    ))

    _emot_titan_id = "T1"
    try:
        import json as _json_id
        _id_path = "data/titan_identity.json"
        if os.path.exists(_id_path):
            with open(_id_path) as _idf:
                _emot_titan_id = _json_id.load(_idf).get("titan_id", "T1")
    except Exception:
        pass
    from titan_hcl.logic.emot_kin_protocol import (
        KIN_EMOT_STATE_MSG_TYPE)
    guardian.register(ModuleSpec(
        name="emot_cgn",
        layer="L2",  # Microkernel v2 — L2 CGN consumer (emotional grounding)
        entry_fn=emot_cgn_worker_main,
        config={
            **get_params("emot_cgn"),
            "titan_id": _emot_titan_id,
            "shm_state_path":
                f"/dev/shm/titan_{_emot_titan_id}/emot_state.bin",
            "shm_grounding_path":
                f"/dev/shm/titan_{_emot_titan_id}/emot_grounding.bin",
        },
        rss_limit_mb=700,
        autostart=True,       # Must be up before meta_reasoning emits EMOT_CHAIN_EVIDENCE
        lazy=False,
        heartbeat_timeout=90.0,
        reply_only=False,    # Subscribes to EMOT_CHAIN_EVIDENCE + FELT_CLUSTER_UPDATE
        broadcast_topics=[
            _bus_constants.EMOT_CHAIN_EVIDENCE, _bus_constants.FELT_CLUSTER_UPDATE,
            _bus_constants.META_REASON_RESPONSE, _bus_constants.CGN_HAOV_VERIFY_REQ,
            _bus_constants.CGN_CROSS_INSIGHT, KIN_EMOT_STATE_MSG_TYPE,
            _bus_constants.HORMONE_FIRED,
            _bus_constants.NS_URGENCIES_UPDATE,      # ns_worker → emot_cgn (NEW)
            _bus_constants.SPACE_TOPOLOGY_UPDATE,    # cognitive_worker → emot_cgn (NEW)
            _bus_constants.NEUROMOD_LEVELS_UPDATE,   # neuromod_worker → emot_cgn (NEW)
            _bus_constants.PI_PHASE_UPDATE,          # cognitive_worker → emot_cgn (NEW)
            # verified Maker-presence
            # (api edge → here) grounds the inner MAKER_PRESENCE primitive + LOVE.
            _bus_constants.MAKER_PRESENCE_VERIFIED,
        ],
        start_method="spawn" if _spawn_grad else "fork",
        boot_priority="post_boot",
    ))

    logger.info("[TitanHCL] Registered %d supervised modules", len(guardian._modules))

# ------------------------------------------------------------------
# Microkernel v2 (S5) — api_subprocess module registration
# ------------------------------------------------------------------



    # api entry now lives
    # titan_hcl/api/api_main.py:entry which sets setproctitle('titan_hcl_api')
    # before delegating to the unchanged api_subprocess_main body.
    from titan_hcl.api.api_main import entry as api_main_entry
    api_cfg = get_params("api")
    sub_config = {
        "api": api_cfg,
        # microkernel block forwarded for any subprocess-side flag
        # checks (e.g., during reload).
        "microkernel": get_params("microkernel"),
        # network block carries vault_program_id, RPC URLs, premium_rpc
        # — used by vault PDA derivation + /health vault check.
        "network": get_params("network"),
        # mainnet/devnet flag and other env-related settings the api
        # endpoints may need (frontend mode toggles).
        "frontend": get_params("frontend"),
    }
    guardian.register(ModuleSpec(
        name="api",
        entry_fn=api_main_entry,
        config=sub_config,
        start_method="spawn",
        rss_limit_mb=800,
        autostart=False,
        kernel_supervised=True,
        lazy=False,
        heartbeat_timeout=60.0,
        layer="L3",
        broadcast_topics=[],
        reply_only=True,
        boot_priority="mandatory",
        dependencies=[
            _mod_dep('agno_worker'),
            _mod_dep('memory'),
        ],
    ))
    logger.info(
        "[guardian_hcl] titan_hcl_api registered as L3 module (name=titan_hcl_api, start_method=spawn)")

    from titan_hcl.probes import PROBE_REGISTRY
    _probe_misses: list[str] = []
    for _probe_name, _probe_fn in PROBE_REGISTRY.items():
        info = guardian._modules.get(_probe_name)
        if info is None:
            _probe_misses.append(_probe_name)
            continue
        info.spec.probe_fn = _probe_fn
    if _probe_misses:
        logger.warning(
            "[guardian_hcl] / 11H probe wiring: %d modules not registered in catalog (flag-gated off?) — skipping probe "
            "attachment: %s",
            len(_probe_misses), sorted(_probe_misses))
    logger.info(
        "[guardian_hcl] / 11H probes wired on %d/10 heaviest workers",
        len(PROBE_REGISTRY) - len(_probe_misses))
