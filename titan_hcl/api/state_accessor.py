"""titan_hcl/api/state_accessor.py — TitanStateAccessor + sub-accessors."""
from __future__ import annotations

import logging
from typing import Any

from titan_hcl.api.command_sender import CommandSender
from titan_hcl.api.shm_reader_bank import ShmReaderBank

logger = logging.getLogger(__name__)


# ── Base mixin for graceful fallback ──────────────────────────────────


class _SubAccessorBase:
    """Base class for typed sub-accessors. Provides __getattr__ fallback so endpoint code calling unrecognized
    methods doesn't 500 — instead we synthesize an empty-default getter per Preamble.
    """

    def __getattr__(self, name: str):
        # Skip Python internals + private attrs (real AttributeError).
        if name.startswith("_") or name.startswith("__"):
            raise AttributeError(name)
        cls = type(self).__name__.replace("Accessor", "").lower()
        return _CacheGetter(cls)


# ── Sub-accessors ─────────────────────────────────────────────────────


class NetworkAccessor(_SubAccessorBase):
    """Solana network state — SHM-direct via network_state.bin (publisher: titan_HCL kernel monitor_tick loop).
    migration: bus-cache retired per Preamble.
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    @property
    def balance(self) -> float:
        """Current SOL balance — last cached value (typically <30s old)."""
        state = self._shm.read_network_state() or {}
        return float(state.get("balance_sol", 0.0) or 0.0)

    @property
    def pubkey(self) -> str:
        state = self._shm.read_network_state() or {}
        return str(state.get("pubkey", "") or "")

    @property
    def rpc_urls(self) -> list[str]:
        state = self._shm.read_network_state() or {}
        urls = state.get("rpc_urls", []) or []
        return list(urls) if isinstance(urls, list) else []

    @property
    def premium_rpc(self) -> str | None:
        state = self._shm.read_network_state() or {}
        return state.get("premium_rpc")

    @property
    def rpc_endpoint(self) -> str:
        state = self._shm.read_network_state() or {}
        ep = state.get("rpc_endpoint", "")
        if ep:
            return str(ep)
        urls = self.rpc_urls
        return urls[0] if urls else "https://api.mainnet-beta.solana.com"

    @property
    def is_available(self) -> bool:
        state = self._shm.read_network_state() or {}
        return bool(state.get("network_available", False))

    def get_raw_account_data(self, pda: str) -> dict | None:
        """Return cached raw account data for a vault PDA, if recently fetched. Endpoints that need fresh data publish
        SOLANA_ACCOUNT_REFRESH_REQUEST via state.commands.publish(...) and read on next bus tick. served from
        network_state.bin recent_account_data field.
        """
        state = self._shm.read_network_state() or {}
        accounts = state.get("recent_account_data", {}) or {}
        return accounts.get(pda)


class TrinityAccessor(_SubAccessorBase):
    """Trinity 162D state — direct shm read. Body/mind/spirit composite."""


    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def read(self) -> dict | None:
        return self._shm.read_trinity()

    @property
    def is_available(self) -> bool:
        return self._shm.read_trinity() is not None


class NeuromodAccessor(_SubAccessorBase):
    """Neuromodulator levels — direct shm read."""


    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def read(self) -> dict | None:
        return self._shm.read_neuromod()

    def level(self, name: str) -> float:
        data = self._shm.read_neuromod()
        if data is None:
            return 0.0
        mods = data.get("modulators", {})
        entry = mods.get(name, {})
        return float(entry.get("level", 0.0)) if isinstance(entry, dict) else 0.0


class EpochAccessor(_SubAccessorBase):
    """Consciousness epoch counter — direct shm read."""


    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def current(self) -> int:
        data = self._shm.read_epoch()
        return data.get("epoch", 0) if data else 0

    def read(self) -> dict | None:
        return self._shm.read_epoch()


class SpiritAccessor(_SubAccessorBase):
    """Inner Spirit state — SHM-direct (45D fast tensor + composite reads from canonical Rust L0+L1 slots)."""


    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def read_45d(self) -> dict | None:
        """SAT-15 + CHIT-15 + ANANDA-15 fast tensor (S3b)."""
        return self._shm.read_inner_spirit_45d()

    def read_inner_trinity(self) -> dict:
        """Composite inner-trinity payload — SHM-direct composition from canonical Rust L1 slots per Preamble + (state
        registry is the matrix). gap-2 closure: bus-cache retired.
        """
        _shm = self._shm
        return {
            "body": _shm.read_inner_body_5d() or {},
            "mind": _shm.read_inner_mind_15d() or {},
            "spirit": _shm.read_inner_spirit_45d() or {},
            "outer_body": _shm.read_outer_body_5d() or {},
            "outer_mind": _shm.read_outer_mind_15d() or {},
            "outer_spirit": _shm.read_outer_spirit_45d() or {},
            "topology": _shm.read_topology_30d() or {},
        }

    def get_trinity(self) -> dict:
        """Legacy method name — callers from old endpoint code expect dict."""
        return self.read_inner_trinity()

    def get_coordinator(self) -> dict:
        """Composite coordinator view — SHM-direct overlay per Preamble."""
        coord: dict[str, Any] = {}

        # SHM-direct overlays (canonical Python L2 + Rust slots)
        _shm = self._shm
        _shm_overlays: list[tuple[str, Any]] = [
            ("chi", _shm.read_chi()),
            ("pi_heartbeat", _shm.read_pi_heartbeat()),
            ("dreaming", _shm.read_dream_state()),
            ("expression_composites", _shm.read_expression_state()),
            ("neuromodulators", _shm.read_neuromod()),
            ("language", _shm.read_language_state()),
            ("topology", _shm.read_topology_30d()),
        ]
        for coord_key, payload in _shm_overlays:
            if isinstance(payload, dict) and payload:
                coord[coord_key] = payload

        _phase_a4_overlays: list[tuple[str, Any]] = [
            ("msl", _shm.read_msl_state()),
            ("meta_reasoning", _shm.read_meta_reasoning_state()),
            ("reasoning", _shm.read_reasoning_state()),
        ]
        for coord_key, payload in _phase_a4_overlays:
            if isinstance(payload, dict) and payload:
                coord[coord_key] = payload

        try:
            ns_payload = self._shm.read_titanvm_registers()
            if isinstance(ns_payload, dict) and ns_payload:
                coord["neural_nervous_system"] = ns_payload
            res = self._shm.read_resonance_metadata()
            if isinstance(res, dict) and res:
                coord["resonance"] = res
            us = self._shm.read_unified_spirit_metadata()
            if isinstance(us, dict) and us:
                coord["unified_spirit"] = us
        except Exception as _shm_err:
            # SHM overlay is defensive; if any reader fails, keep the
            # cache-only path. Log once at INFO so it's visible without
            # spamming on persistent SHM unavailability.
            import logging
            logging.getLogger(__name__).debug(
                "[SpiritAccessor.get_coordinator] SHM overlay failed: %s",
                _shm_err)

        return coord

    def get_v4_state(self) -> dict:
        """Composite V4 Time Awareness state — SHM-direct composition per Preamble."""
        _shm = self._shm
        epoch_payload = _shm.read_epoch() or {}
        unified_spirit = _shm.read_unified_spirit_metadata() or {}
        return {
            "sphere_clock": _shm.read_sphere_clocks() or {},
            "chi": _shm.read_chi() or {},
            "topology": _shm.read_topology_30d() or {},
            "epoch": int(epoch_payload.get("epoch", 0) or 0),
            "neuromodulators": _shm.read_neuromod() or {},
            "resonance": _shm.read_resonance_metadata() or {},
            "unified_spirit": unified_spirit,
            "consciousness": unified_spirit.get("latest_epoch") or {},
            "filter_down": _shm.read_filter_down_state() or {},
        }

    def get_sphere_clocks(self) -> dict:
        """SHM-direct via sphere_clocks.bin (Rust L1 producer per line 1243 / row 763). gap-2 closure: bus-cache fallback
        retired.
        """
        return self._shm.read_sphere_clocks() or {}

    def get_nervous_system(self) -> dict:
        """V5 Neural NervousSystem stats. Empty dict if SHM unavailable."""
        return self._shm.read_titanvm_registers() or {}

    def get_expression_composites(self) -> dict:
        """Read 6 expression composites (SPEAK/ART/MUSIC/SOCIAL/KIN/LONGING) SHM-direct via expression_state.bin.
        migration: bus-cache retired per Preamble (publisher: expression_worker per glossary).
        """
        return self._shm.read_expression_state() or {}

    def get_resonance(self) -> dict:
        """ResonanceDetector stats. Empty dict if SHM unavailable."""
        return self._shm.read_resonance_metadata() or {}

    def get_unified_spirit(self) -> dict:
        """UnifiedSpirit stats (epoch_count, velocity, stale, focus_multiplier, full_130dt, latest_epoch, etc.). Empty
        dict if SHM unavailable.
        """
        return self._shm.read_unified_spirit_metadata() or {}


class BodyAccessor(_SubAccessorBase):
    """migration: bus-cache retired per Preamble (state transport is SHM, never bus). Source-of-truth slot schema per
    row 790.
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_body_tensor(self) -> dict:
        return self._shm.read_body_state() or {}


class MindAccessor(_SubAccessorBase):
    """migration: bus-cache retired per Preamble. Source-of-truth slot schema per row 789."""

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_mind_tensor(self) -> dict:
        return self._shm.read_mind_state() or {}


class IdentityAccessor(_SubAccessorBase):
    """Titan identity — SHM-direct. titan_id, maker_pubkey, kernel_instance_nonce."""


    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    @property
    def titan_id(self) -> str:
        data = self._shm.read_identity()
        if data:
            return data.get("titan_id", "")
        return self._shm.titan_id

    @property
    def maker_pubkey(self) -> str:
        data = self._shm.read_identity()
        if data and data.get("maker_pubkey"):
            return data["maker_pubkey"]
        # fallback — SHM-direct via soul_state.bin (publisher
        # sovereignty_worker). Replaces soul.state bus-cache.
        soul = self._shm.read_soul_state() or {}
        return str(soul.get("maker_pubkey", ""))

    @property
    def kernel_instance_nonce(self) -> str:
        data = self._shm.read_identity()
        return data.get("kernel_instance_nonce", "") if data else ""


class SoulAccessor(_SubAccessorBase):
    """Soul governance state — SHM-direct via soul_state.bin (publisher: sovereignty_worker). migration: bus-cache
    retired per Preamble. Includes maker_pubkey, nft_address, current_gen, active_directives.
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    @property
    def maker_pubkey(self) -> str:
        soul = self._shm.read_soul_state() or {}
        return str(soul.get("maker_pubkey", ""))

    @property
    def nft_address(self) -> str:
        soul = self._shm.read_soul_state() or {}
        return str(soul.get("nft_address", ""))

    @property
    def current_gen(self) -> int:
        soul = self._shm.read_soul_state() or {}
        return int(soul.get("current_gen", 0))

    def get_active_directives(self) -> list:
        soul = self._shm.read_soul_state() or {}
        return list(soul.get("active_directives", []))


class CGNAccessor(_SubAccessorBase):
    """CGN state — SHM-direct via cgn_engine_state.bin (publisher: cgn_worker). migration: bus-cache retired per
    Preamble. Sibling to cgn_live_weights.bin (tensor) + cgn_beta_state.bin (8-float per-consumer reward EMA).
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_stats(self) -> dict:
        return self._shm.read_cgn_engine_state() or {}


class ReasoningAccessor(_SubAccessorBase):
    """Reasoning engine state — SHM-direct via reasoning_state.bin (publisher: cognitive_worker). migration: bus-
    cache retired per Preamble.
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_stats(self) -> dict:
        return self._shm.read_reasoning_state() or {}


class DreamingAccessor(_SubAccessorBase):
    """Dreaming state — SHM-direct via dream_state.bin (publisher: dream_state_worker per row 801). migration: bus-
    cache retired per Preamble.
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_state(self) -> dict:
        return self._shm.read_dream_state() or {}

    @property
    def is_dreaming(self) -> bool:
        return bool(self.get_state().get("is_dreaming", False))


class GuardianAccessor(_SubAccessorBase):
    """Guardian/module state — SHM-direct via guardian_state.bin (publisher: guardian — Python L1 supervisor).
    migration: bus-cache retired per Preamble. get_status returns the per-module dict in the same shape callers
    expect (compatible with earlier bus-cache payload).
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_status(self) -> dict:
        payload = self._shm.read_guardian_state() or {}
        # Return the per-module dict (which is the shape the legacy
        # bus-cache key carried — guardian.status = {module_name: info_dict}).
        return payload.get("modules", {}) or {}

    def get_modules_by_layer(self, layer: str) -> list:
        payload = self._shm.read_guardian_state() or {}
        by_layer = payload.get("modules_by_layer", {}) or {}
        result = by_layer.get(layer, [])
        if isinstance(result, list):
            return list(result)
        # Fallback: derive from modules dict if modules_by_layer is empty
        modules = payload.get("modules", {}) or {}
        return [
            name for name, info in modules.items()
            if isinstance(info, dict) and info.get("layer") == layer
        ]


class AgencyAccessor(_SubAccessorBase):
    """migration: bus-cache retired per Preamble."""

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_stats(self) -> dict:
        return self._shm.read_agency_state() or {}


class LanguageAccessor(_SubAccessorBase):
    """migration: bus-cache retired per Preamble."""

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_stats(self) -> dict:
        return self._shm.read_language_state() or {}


class MetaTeacherAccessor(_SubAccessorBase):
    """Meta teacher state — SHM-direct via meta_teacher_state.bin (publisher: cognitive_worker). migration: bus-cache
    retired per Preamble.
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_stats(self) -> dict:
        return self._shm.read_meta_teacher_state() or {}


class ExperienceAccessor(_SubAccessorBase):
    """Experience-orchestrator stats — SHM-direct via experience_stats.bin (publisher: cognitive_worker /
    ExperienceOrchestrator per / D--PHASE15). chunk 15.1: replaces the retired frozen ExperienceMemory.get_stats
    recompute-on-read path per Preamble.
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_stats(self) -> dict:
        return self._shm.read_experience_stats() or {}


class SocialAccessor(_SubAccessorBase):
    """Social/persona state — SHM-direct via social_graph_state.bin (publisher: social_graph_worker per row 794).
    migration: bus-cache retired per Preamble.
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_stats(self) -> dict:
        return self._shm.read_social_graph_state() or {}


class MemoryAccessor(_SubAccessorBase):
    """migration: bus-cache retired per Preamble + memory_state.bin schema expanded with top_memories /
    mempool_preview / knowledge_graph fields, eliminating the memory_proxy work-RPC fallback for these previously-
    bus-cache state-lookups. Mirrors plugin._proxies['memory'] (MemoryProxy) interface for legacy endpoint code.
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_memory_status(self) -> dict:
        return self._shm.read_memory_state() or {}

    def get_topology(self) -> dict:
        state = self._shm.read_memory_state() or {}
        return state.get("topology_clusters_summary", {}) or {}

    def get_top_memories(self, n: int = 10) -> list:
        """SHM-direct via memory_state.bin `top_memories` field ( gap-1 closure)."""
        state = self._shm.read_memory_state() or {}
        items = state.get("top_memories", []) or []
        if not isinstance(items, list):
            return []
        return list(items[:n])

    def get_neuromod_state(self) -> dict:
        # route through canonical neuromod_state.bin (Rust
        # writer cognitive_worker per row 760). This was the
        # `memory.neuromod_state` cache key — same data, canonical source.
        return self._shm.read_neuromod() or {}

    def get_ns_state(self) -> dict:
        # route through canonical titanvm_registers.bin
        # (publisher ns_worker per row 765). Same data as old
        # `memory.ns_state` cache key.
        return self._shm.read_titanvm_registers() or {}

    def get_reasoning_state(self) -> dict:
        # SHM-direct via reasoning_state.bin (publisher
        # cognitive_worker). Replaces memory.reasoning_state
        # bus-cache key.
        return self._shm.read_reasoning_state() or {}

    def get_persistent_count(self) -> int:
        status = self._shm.read_memory_state() or {}
        if isinstance(status, dict):
            return int(status.get("persistent_count", 0) or 0)
        return 0

    def fetch_mempool(self) -> list:
        """SHM-direct via memory_state.bin `mempool_preview` field ( gap-1 closure)."""
        state = self._shm.read_memory_state() or {}
        items = state.get("mempool_preview", []) or []
        return list(items) if isinstance(items, list) else []

    def fetch_social_metrics(self) -> dict:
        return self._shm.read_social_graph_state() or {}

    def get_knowledge_graph(self, limit: int = 200) -> dict:
        """SHM-direct via memory_state.bin `knowledge_graph` field ( gap-1 closure). The `limit` arg is preserved for
        endpoint API compatibility but the SHM payload carries a fixed summary shape (node_count + edge_count + per-
        table counts); heavy full-graph queries that exceeded slot capacity remain on memory_proxy.
        """
        state = self._shm.read_memory_state() or {}
        kg = state.get("knowledge_graph", {}) or {}
        return kg if isinstance(kg, dict) else {}

    @property
    def _cognee_ready(self) -> bool:
        status = self.get_memory_status()
        return bool(status.get("cognee_ready", False))




class LLMAccessor(_SubAccessorBase):
    """LLM state — SHM-direct via llm_state.bin (publisher: llm_worker). migration: bus-cache retired per Preamble."""

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_stats(self) -> dict:
        return self._shm.read_llm_state() or {}


class MediaAccessor(_SubAccessorBase):
    """Media state — SHM-direct via media_state.bin (publisher: studio_worker). migration: bus-cache retired per
    Preamble.
    """

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_stats(self) -> dict:
        return self._shm.read_media_state() or {}


class TimechainAccessor(_SubAccessorBase):
    """migration: bus-cache retired per Preamble."""

    def __init__(self, shm: ShmReaderBank) -> None:
        self._shm = shm

    def get_stats(self) -> dict:
        return self._shm.read_timechain_state() or {}


class ConfigAccessor:
    """Static config — loaded once at boot from the config dict."""


    def __init__(self, full_config: dict) -> None:
        self._config = full_config or {}

    def get(self, key: str, default: Any = None) -> Any:
        # Supports dotted-path lookup like "network.vault_program_id"
        parts = key.split(".")
        cur: Any = self._config
        for p in parts:
            if isinstance(cur, dict) and p in cur:
                cur = cur[p]
            else:
                return default
        return cur

    def section(self, name: str) -> dict:
        sect = self._config.get(name, {})
        return sect if isinstance(sect, dict) else {}

    @property
    def full(self) -> dict:
        return self._config


# ── Top-level accessor ────────────────────────────────────────────────


class TitanStateAccessor:
    """Single state-access object. Endpoint code reads via `request.app.state.titan_state.X.Y`."""

    pass

    def __init__(
        self,
        shm: ShmReaderBank,
        commands: CommandSender,
        full_config: dict | None = None,
    ) -> None:
        self.shm = shm
        self.commands = commands

        self.network = NetworkAccessor(shm)
        self.trinity = TrinityAccessor(shm)
        self.neuromods = NeuromodAccessor(shm)
        self.epoch = EpochAccessor(shm)
        self.spirit = SpiritAccessor(shm)
        self.body = BodyAccessor(shm)
        self.mind = MindAccessor(shm)
        self.identity = IdentityAccessor(shm)
        self.dreaming = DreamingAccessor(shm)
        self.agency = AgencyAccessor(shm)
        self.language = LanguageAccessor(shm)
        self.social = SocialAccessor(shm)
        self.memory = MemoryAccessor(shm)
        self.timechain = TimechainAccessor(shm)
        self.soul = SoulAccessor(shm)
        self.cgn = CGNAccessor(shm)
        self.reasoning = ReasoningAccessor(shm)
        self.guardian = GuardianAccessor(shm)
        self.meta_teacher = MetaTeacherAccessor(shm)
        self.experience = ExperienceAccessor(shm)
        self.llm = LLMAccessor(shm)
        self.media = MediaAccessor(shm)
        self.config = ConfigAccessor(full_config or {})

        self.event_bus = _EventBusShim(commands)
        self.bus = _BusShim(commands)

        logger.info(
            "[TitanStateAccessor] initialized for titan_id=%s "
            "(shm registries=%d, commands=%s)",
            shm.titan_id,
            sum(1 for v in shm.availability_report().values() if v),
            "yes" if commands._send_queue is not None else "stub",
        )

    # -- fallback accessor for less-common sub-accessors ---------------

    def __getattr__(self, name: str):
        """Synthesize an empty-default fallback for any unknown sub-accessor name. bus-cache lookup retired; the fallback
        returns an empty-default _CacheGetter (no real cache reads).
        """
        if name.startswith("_"):
            raise AttributeError(name)
        return _CacheGetter(name)

    # -- introspection ------------------------------------------------

    def availability(self) -> dict[str, Any]:
        """Per-accessor availability — used by /v4/api-status diagnostic."""
        return {
            "shm_registries": self.shm.availability_report(),
            "titan_id": self.shm.titan_id,
        }


_UNKNOWN_ACCESS_LOG_THROTTLE: dict[str, int] = {}


class _CacheGetter:
    """Generic empty-default fallback accessor for sub-accessors not explicitly typed."""


    def __init__(self, name: str) -> None:
        self._name = name
        self._log_unknown_access(name)

    @staticmethod
    def _log_unknown_access(name: str) -> None:
        count = _UNKNOWN_ACCESS_LOG_THROTTLE.get(name, 0)
        _UNKNOWN_ACCESS_LOG_THROTTLE[name] = count + 1
        if count == 0 or count == 100 or count % 1000 == 0:
            logger.warning(
                "[StateAccessor] unenumerated sub-accessor '%s' accessed via _CacheGetter fallback (count=%d) — returns empty "
                "default; add explicit SHM-direct sub-accessor for this path",
                name, count + 1)

    def __getattr__(self, attr: str):
        if attr.startswith("_"):
            raise AttributeError(attr)
        return _CacheGetter(f"{self._name}.{attr}")

    def __call__(self, *args, **kwargs):
        return {}

    def __await__(self):
        return _CallableValue({}).__await__()

    def __bool__(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"<_CacheGetter name={self._name}>"


class _CallableValue:
    """Wrapped value usable as both a value and as a no-arg callable."""

    __slots__ = ("_v",)

    def __init__(self, v) -> None:
        self._v = v

    def __call__(self, *args, **kwargs):
        return self._v

    def __getattr__(self, name: str):
        return getattr(self._v, name)

    def __getitem__(self, key):
        return self._v[key]

    def __iter__(self):
        return iter(self._v)

    def __len__(self):
        return len(self._v)

    def __bool__(self):
        return bool(self._v)

    def __eq__(self, other):
        return self._v == other

    def __await__(self):
        if False:
            yield  # makes this a generator → __await__ protocol
        return self._v

    def __repr__(self):
        return f"<_CallableValue {self._v!r}>"


_MISSING = object()


def _empty_callable(*args, **kwargs) -> dict:
    return {}




class _EventBusShim:
    """Compat shim for `plugin.event_bus.emit(type, payload)`."""

    __slots__ = ("_commands",)

    def __init__(self, commands: CommandSender) -> None:
        self._commands = commands

    def emit(self, event_type: str, payload: dict | None = None):
        rid = self._commands.emit(event_type, payload)
        return _AwaitableValue(rid)

    @property
    def subscriber_count(self) -> int:
        # Microkernel v2: WebSocket subscribers managed by api_subprocess
        # internals; cache key updated per-tick. Returns 0 when not yet
        # populated (frontend treats as "not connected").
        return 0


class _BusShim:
    """Compat shim for `plugin.bus`."""

    __slots__ = ("_commands",)

    def __init__(self, commands: CommandSender) -> None:
        self._commands = commands

    def publish(self, msg: dict) -> int:
        """Mimic DivineBus.publish(msg) — accepts a make_msg-shaped dict."""
        if not isinstance(msg, dict):
            return 0
        msg_type = str(msg.get("type", ""))
        dst = str(msg.get("dst", "all"))
        payload = msg.get("payload", {}) or {}
        rid = self._commands.publish(msg_type, dst, payload,
                                     src=str(msg.get("src", "api")))
        return 1 if rid else 0

    @property
    def stats(self) -> dict:
        """Bus broker stats — returns empty dict; canonical bus stats come from kernel_rpc proxy at
        `app.state.titan_hcl.kernel.bus_broker_stats()` (see `api/dashboard.py:/v4/state`'s bus_broker_stats path).
        """
        return {}

    def __bool__(self) -> bool:
        return True

    def __getattr__(self, name: str):
        # Catch-all for less-common bus attributes — returns a no-op
        # callable so legacy code doesn't crash on miss.
        if name.startswith("_"):
            raise AttributeError(name)
        return _empty_callable


class _AwaitableValue:
    """A value that is also `await`-able (resolves to itself)."""

    __slots__ = ("_v",)

    def __init__(self, v) -> None:
        self._v = v

    def __await__(self):
        if False:
            yield  # pragma: no cover — generator marker
        return self._v

    def __repr__(self) -> str:
        return f"<_AwaitableValue {self._v!r}>"
