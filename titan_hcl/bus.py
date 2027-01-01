"""Divine Bus — IPC message router for Titan V3.0 microkernel."""
import asyncio
import concurrent.futures
import logging
import threading
import time
import uuid
from collections import OrderedDict
from queue import Empty, Full, Queue as ThreadQueue
from multiprocessing import Queue as MPQueue
from typing import Callable, Iterable, Optional, Union

from .shared_blackboard import SharedBlackboard
from .core import bus_census as _census  # opt-in instrumentation (TITAN_BUS_CENSUS=1)
from .utils.silent_swallow import swallow_warn  # Pattern C — visibility for cross-process emit failures
from titan_hcl.utils.silent_swallow import swallow_warn

# Type alias: either threading or multiprocessing Queue
AnyQueue = Union[ThreadQueue, MPQueue]

logger = logging.getLogger(__name__)



_KERNEL_INTERNAL_NAMES: frozenset[str] = frozenset({
    # Guardian self
    "guardian",
    "core", "kernel",
    # Plugin control loops (titan_hcl/core/plugin.py:1470,2099,2640 +
    # legacy_core.py:1193,1386,1848). NOTE: "agency" (NOT "agency_queue" —
    # the Python attr is `_agency_queue` but the bus name is "agency").
    "agency", "chat_handler", "v4_bridge",
    # State register (titan_hcl/logic/state_register.py:430)
    "state_register",
    "rl_proxy_stats",
    # Legacy in-process API (api_process_separation_enabled=false path)
    "api",
})

# Suffixes that mark a subscriber as kernel-internal:
# - "_proxy"  → kernel-side proxy reply queue (12 proxies in titan_hcl/proxies/)
# - "_query"  → reflex_executors.py query reply queues
_KERNEL_INTERNAL_SUFFIXES: tuple[str, ...] = ("_proxy", "_query")


def _is_kernel_internal(module_name: str) -> bool:
    """discriminator — True if subscriber is kernel-side."""
    if module_name in _KERNEL_INTERNAL_NAMES:
        return True
    return module_name.endswith(_KERNEL_INTERNAL_SUFFIXES)


_bus_ipc_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
_bus_ipc_pool_lock = threading.Lock()
_BUS_IPC_DEFAULT_WORKERS = 8


def get_bus_ipc_pool() -> concurrent.futures.ThreadPoolExecutor:
    """Returns the dedicated thread pool for bus IPC reply waits."""
    global _bus_ipc_pool
    if _bus_ipc_pool is not None:
        return _bus_ipc_pool
    with _bus_ipc_pool_lock:
        if _bus_ipc_pool is not None:
            return _bus_ipc_pool
        size = _BUS_IPC_DEFAULT_WORKERS
        try:
            cfg = load_titan_params() or {}
            size = int(cfg.get("runtime", {}).get("pools", {}).get(
                "bus_ipc_workers", _BUS_IPC_DEFAULT_WORKERS))
        except Exception:
            pass
        _bus_ipc_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, size),
            thread_name_prefix="bus-ipc",
        )
        logger.info("[DivineBus] bus_ipc_pool initialized — max_workers=%d", size)
        return _bus_ipc_pool

# ── Message type constants ──────────────────────────────────────────

# Tensor updates (periodic)
BODY_STATE = "BODY_STATE"
MIND_STATE = "MIND_STATE"
SPIRIT_STATE = "SPIRIT_STATE"

# Sense data (event-driven)
# RESERVED: SENSE_INPUT is the generic superclass type — specific channels
# (SENSE_VISUAL / SENSE_AUDIO) are what's actually published today.
SENSE_INPUT = "SENSE_INPUT"
SENSE_VISUAL = "SENSE_VISUAL"
SENSE_AUDIO = "SENSE_AUDIO"

# Counterpart messages
FOCUS_NUDGE = "FOCUS_NUDGE"
# LEGACY:INTUITION_SUGGEST/OUTCOME + FILTER_DOWN (V3) are v1 names.
# Active intuition path: direct IntuitionEngine.suggest/record_outcome calls
# from spirit_worker. Active filter-down path: FILTER_DOWN_V5.
INTUITION_SUGGEST = "INTUITION_SUGGEST"
INTUITION_OUTCOME = "INTUITION_OUTCOME"  # LEGACY:
FILTER_DOWN = "FILTER_DOWN"              # LEGACY:

# Interface messages (Step 5: human ↔ digital plane)
INTERFACE_INPUT = "INTERFACE_INPUT"

# Agency messages (Step 7: autonomous impulse → action)
IMPULSE = "IMPULSE"
# RESERVED: INTENT was designed as an intermediate stage between IMPULSE and
# ACTION_RESULT; current pipeline goes straight IMPULSE → action → ACTION_RESULT.
# Kept as reserved hook-point for future two-phase agency (impulse→intent→action).
INTENT = "INTENT"
ACTION_RESULT = "ACTION_RESULT"
RATE_LIMIT = "RATE_LIMIT"

AGENCY_READY = "AGENCY_READY"
AGENCY_STATS = "AGENCY_STATS"
ASSESSMENT_STATS = "ASSESSMENT_STATS"

# Control messages
MODULE_READY = "MODULE_READY"
MODULE_HEARTBEAT = "MODULE_HEARTBEAT"
MODULE_SHUTDOWN = "MODULE_SHUTDOWN"
MODULE_CRASHED = "MODULE_CRASHED"

MODULE_ERROR = "MODULE_ERROR"
# Backpressure notification — broker rate-limits per-module ModuleError emissions
# to 10/s when sustained rate exceeds 100/s; this event signals
# the flood-state to observers so they can render degraded-mode UX.
MODULE_ERROR_FLOOD = "MODULE_ERROR_FLOOD"
MODULE_CRITICAL_DOWN = "MODULE_CRITICAL_DOWN"
MODULE_PROBE_REQUEST = "MODULE_PROBE_REQUEST"
MODULE_PROBE_RESPONSE = "MODULE_PROBE_RESPONSE"

MEMORY_RETRIEVAL_USED = "MEMORY_RETRIEVAL_USED"
SYNTHESIS_RECOMPUTE_DONE = "SYNTHESIS_RECOMPUTE_DONE"
KNOWLEDGE_MOMENT = "KNOWLEDGE_MOMENT"
TOOL_CALL_VERDICT_RECORD = "TOOL_CALL_VERDICT_RECORD"
RETRIEVAL_SAMPLE = "RETRIEVAL_SAMPLE"
VERIFIED_TRANSITION = "VERIFIED_TRANSITION"
PATTERN_MODEL_READY = "PATTERN_MODEL_READY"
CGN_MODEL_CORROBORATION = "CGN_MODEL_CORROBORATION"

SELF_LEARN_DECISION = "SELF_LEARN_DECISION"
# synthesis_worker (OracleRouter score-event flush) → self_learning_worker. The
# joined reward for a stashed decision. Payload: {parent_tool_call_tx, reward
# (+1 verified-true / −1 false), oracle_id, goal_class, ts}.
SELF_LEARN_REWARD = "SELF_LEARN_REWARD"
MODEL_QUALITY_FEEDBACK = "MODEL_QUALITY_FEEDBACK"
SELF_LEARN_MACRO_READY = "SELF_LEARN_MACRO_READY"
SELF_LEARN_EXPLORE_REQUEST = "SELF_LEARN_EXPLORE_REQUEST"
FAILED_ATTEMPT_ENQUEUE = "FAILED_ATTEMPT_ENQUEUE"
FAILED_ATTEMPT_REVISIT_RESULT = "FAILED_ATTEMPT_REVISIT_RESULT"
AUTONOMOUS_SKILL_SCORE = "AUTONOMOUS_SKILL_SCORE"
RESEARCH_CONFIRMED = "RESEARCH_CONFIRMED"
RESEARCH_CONCEPT_SEED = "RESEARCH_CONCEPT_SEED"
RESEARCH_CURIOSITY_GROUNDED = "RESEARCH_CURIOSITY_GROUNDED"
INTROSPECT_REQUEST = "INTROSPECT_REQUEST"
TURN_REASONING_RECORD = "TURN_REASONING_RECORD"
MAKER_ASSESSMENT_RECORD = "MAKER_ASSESSMENT_RECORD"

MAKER_FACT_RECORD = "MAKER_FACT_RECORD"

MAKER_PRESENCE_VERIFIED = "MAKER_PRESENCE_VERIFIED"

WORLD_ANSWERED = "WORLD_ANSWERED"
ANSWER_OBSERVED = "ANSWER_OBSERVED"
# What somebody brought him moves him ("He feels through the door"): outer_interface_worker -> the four programs of body and mind, one message for each
# {part, values: what is added to each value it senses, half_s: after how long half of it is gone}. They hold it and let it fade (`felt_push.rs`).
FELT_PUSH = "FELT_PUSH"

PERSON_TURN_PRESENCE = "PERSON_TURN_PRESENCE"

PRESENCE_GRAPH_ENRICH = "PRESENCE_GRAPH_ENRICH"

CYCLE_CLOSED = "CYCLE_CLOSED"

MAINTAIN_BUNDLE = "MAINTAIN_BUNDLE"

SYNTHESIS_FORK_COMMAND = "SYNTHESIS_FORK_COMMAND"
SYNTHESIS_FORK_COMMAND_RESULT = "SYNTHESIS_FORK_COMMAND_RESULT"

SYNTHESIS_BUFFER_COMMAND = "SYNTHESIS_BUFFER_COMMAND"

META_SKILL_COMPILATION_CANDIDATE = "META_SKILL_COMPILATION_CANDIDATE"
META_SKILL_COMPILED = "META_SKILL_COMPILED"
META_SKILL_VERIFIED = "META_SKILL_VERIFIED"
META_SKILL_REJECTED = "META_SKILL_REJECTED"
META_SKILL_SOFT_RETIRED = "META_SKILL_SOFT_RETIRED"
CGN_LEXICON_UPDATED = "CGN_LEXICON_UPDATED"

SKILL_REPAIR_FORK_SPAWNED = "SKILL_REPAIR_FORK_SPAWNED"
USER_FEEDBACK_SIGNAL = "USER_FEEDBACK_SIGNAL"

MODULE_RELOAD_REQUEST = "MODULE_RELOAD_REQUEST"
MODULE_RELOAD_ACK = "MODULE_RELOAD_ACK"
MODULE_START_REQUEST = "MODULE_START_REQUEST"
MODULE_STOP_REQUEST = "MODULE_STOP_REQUEST"

MODULE_NAME_ALL = "__all__"
MODULE_RESTART_REQUEST = "MODULE_RESTART_REQUEST"
EPOCH_TICK = "EPOCH_TICK"

SUPERVISION_CHILD_DOWN = "SUPERVISION_CHILD_DOWN"
SUPERVISION_CHILD_RESTARTED = "SUPERVISION_CHILD_RESTARTED"
SUPERVISION_ESCALATION = "SUPERVISION_ESCALATION"
SUPERVISION_ESCALATION_RESPONSE = "SUPERVISION_ESCALATION_RESPONSE"
SUPERVISION_DEPENDENCY_BLOCKED = "SUPERVISION_DEPENDENCY_BLOCKED"
SUPERVISION_DEPENDENCY_BLOCKED_ESCALATED = "SUPERVISION_DEPENDENCY_BLOCKED_ESCALATED"
SUPERVISION_DEPENDENCY_RECOVERED = "SUPERVISION_DEPENDENCY_RECOVERED"
SUPERVISION_DEPENDENCY_DEGRADED = "SUPERVISION_DEPENDENCY_DEGRADED"
# Guardian emits before recursively starting
# a STOPPED ENSURE_RUNNING dep at the dependent's first-start. P1 informational.
SUPERVISION_DEPENDENCY_ACTIVATING = "SUPERVISION_DEPENDENCY_ACTIVATING"

BUS_PEER_DIED = "BUS_PEER_DIED"

SOVEREIGNTY_EPOCH = "SOVEREIGNTY_EPOCH"

SOVEREIGNTY_CONFIRM_MAKER = "SOVEREIGNTY_CONFIRM_MAKER"

SOVEREIGNTY_INCREMENT_GREAT_CYCLE = "SOVEREIGNTY_INCREMENT_GREAT_CYCLE"

IMPULSE_RECEIVED = "IMPULSE_RECEIVED"

RL_CYCLE_REQUEST = "RL_CYCLE_REQUEST"

ANCHOR_REQUEST = "ANCHOR_REQUEST"


# V5 Dual-Layer Nervous System
OUTER_DISPATCH = "OUTER_DISPATCH"  # Outer program → Agency direct dispatch
OUTER_OBSERVATION = "OUTER_OBSERVATION"  # Action result → Spirit worker observation feedback

# Hot-Reload (Tier 2)
RELOAD = "RELOAD"          # Request worker module reload
# RESERVED: RELOAD_COMPLETE — workers currently confirm via MODULE_READY
# after restart instead of a separate COMPLETE signal. Kept for future
# two-phase reload protocol (request → confirm distinct from ready).
RELOAD_COMPLETE = "RELOAD_COMPLETE"  # Worker confirms reload success

OBSERVATORY_EVENT = "OBSERVATORY_EVENT"  # kernel/spirit → api (WebSocket emit translation)

CHAT_REQUEST = "CHAT_REQUEST"      # api_subproc → agno_worker (was chat_handler pre-; dst rerouted, semantics preserved)
CHAT_RESPONSE = "CHAT_RESPONSE"    # agno_worker → api_subproc (was chat_handler pre)
CHAT_MODE_OWN_WORDS = "own_words"  # `mode` of an answer he gave without his language model: nobody scores it or learns from it
CHAT_STREAM_REQUEST = "CHAT_STREAM_REQUEST"   # api_subproc → agno_worker (SSE path; NEW)
CHAT_STREAM_CHUNK = "CHAT_STREAM_CHUNK"       # agno_worker → api_subproc (per-token; correlation_id; NEW)
AGNO_WORKER_READY = "AGNO_WORKER_READY"       # agno_worker → guardian_HCL (once on boot; NEW)


# Lifecycle events — broadcast (dst="all"), Titan-aware
SYSTEM_UPGRADE_QUEUED = "SYSTEM_UPGRADE_QUEUED"                  # orchestrator → all (upgrade scheduled)
SYSTEM_UPGRADE_PENDING = "SYSTEM_UPGRADE_PENDING"                # orchestrator → all (still waiting on blockers — emitted every 5s during readiness wait)
SYSTEM_UPGRADE_PENDING_DEFERRED = "SYSTEM_UPGRADE_PENDING_DEFERRED"  # orchestrator → all (120s grace exceeded — upgrade NOT firing, deferred)
SYSTEM_UPGRADE_STARTING = "SYSTEM_UPGRADE_STARTING"              # orchestrator → all (readiness clear, hibernate firing now)
SYSTEM_RESUMED = "SYSTEM_RESUMED"                                # shadow kernel → all (post-swap, on the new kernel's bus)

# Readiness query/response (orchestrator ↔ workers, request/reply with rid)
UPGRADE_READINESS_QUERY = "UPGRADE_READINESS_QUERY"              # orchestrator → all workers
UPGRADE_READINESS_REPORT = "UPGRADE_READINESS_REPORT"            # workers → "shadow_swap" (HARD/SOFT blockers + ETA)

# Hibernation protocol (orchestrator ↔ workers)
HIBERNATE = "HIBERNATE"                                          # orchestrator → all workers (save state + checksum)
HIBERNATE_ACK = "HIBERNATE_ACK"                                  # workers → "shadow_swap" (state_path + checksum + elapsed_ms)
HIBERNATE_CANCEL = "HIBERNATE_CANCEL"                            # orchestrator → all (rollback — resume from hibernation, shadow boot failed)


# Subscription protocol (worker ↔ broker)
BUS_SUBSCRIBE = "BUS_SUBSCRIBE"          # worker → broker on (re)connect (registers name + topics)
BUS_UNSUBSCRIBE = "BUS_UNSUBSCRIBE"      # worker → broker (drop topics)

# Heartbeat (broker ↔ workers, every PING_INTERVAL_S=5s; 3 missed → broker drops)
BUS_PING = "BUS_PING"                    # broker → worker (every 5s)
BUS_PONG = "BUS_PONG"                    # worker → broker (auto-reply)

# Backpressure observability (broker → all, debounced 1×/60s per slow subscriber)
BUS_SLOW_CONSUMER = "BUS_SLOW_CONSUMER"  # broker → all (when sub's drop_rate_60s > 5%)

# Self-awareness signal (kernel → all, last act before shadow swap exit)
BUS_HANDOFF = "BUS_HANDOFF"              # kernel → all (informs workers a swap is happening; socket reattach is mechanical)

# worker-supervision-transfer protocol (workers literally outlive kernel swap)
BUS_WORKER_ADOPT_REQUEST = "BUS_WORKER_ADOPT_REQUEST"  # worker → shadow Guardian (rid-routed; payload: name, pid, start_method, boot_ts)
BUS_WORKER_ADOPT_ACK = "BUS_WORKER_ADOPT_ACK"          # shadow Guardian → worker (rid-matched; payload: status="adopted"|"rejected", reason, shadow_pid)
BUS_HANDOFF_CANCELED = "BUS_HANDOFF_CANCELED"          # kernel → all (P-2c unwind: swap aborted, re-arm PDEATHSIG, restore strict watcher)

SWAP_HANDOFF = "SWAP_HANDOFF"                          # canonical for BUS_HANDOFF
SWAP_HANDOFF_CANCELED = "SWAP_HANDOFF_CANCELED"        # canonical for BUS_HANDOFF_CANCELED
ADOPTION_REQUEST = "ADOPTION_REQUEST"                  # canonical for BUS_WORKER_ADOPT_REQUEST
ADOPTION_ACK = "ADOPTION_ACK"                          # canonical for BUS_WORKER_ADOPT_ACK
KERNEL_EPOCH_TICK = "KERNEL_EPOCH_TICK"                # canonical for EPOCH_TICK

OUTER_BODY_STATE = "OUTER_BODY_STATE"
OUTER_MIND_STATE = "OUTER_MIND_STATE"
OUTER_SPIRIT_STATE = "OUTER_SPIRIT_STATE"
OUTER_TRINITY_STATE = "OUTER_TRINITY_STATE"
# parent → outer_trinity worker (fire-and-forget; sources payload pre-flattened by parent)
OUTER_TRINITY_COLLECT_REQUEST = "OUTER_TRINITY_COLLECT_REQUEST"
SPHERE_PULSE = "SPHERE_PULSE"
BIG_PULSE = "BIG_PULSE"
GREAT_PULSE = "GREAT_PULSE"
# UP-leg gift events published by titan-{inner,outer}-{body,mind}-rs
# on their own sphere clock's balanced rising-edge. Spirit daemons subscribe;
# journey_persistence_worker on Python L2 also subscribes for SQL durability.
BODY_BALANCE_GIFT = "BODY_BALANCE_GIFT"
MIND_BALANCE_GIFT = "MIND_BALANCE_GIFT"
# C / polarity-homeostat corrective event chain.
# body/mind → spirit on imbalance detection; spirit → body/mind on nudge.
EXTREME_IMBALANCE_DETECTED = "EXTREME_IMBALANCE_DETECTED"
CORRECTIVE_NUDGE = "CORRECTIVE_NUDGE"
# LEGACY:FILTER_DOWN_V4 superseded by FILTER_DOWN_V5 (162D TITAN_SELF).
# V4 FilterDown engine is still instantiated for back-compat but the bus
# message type is no longer published — V5 carries the live multipliers.
FILTER_DOWN_V4 = "FILTER_DOWN_V4"

# V4 Sovereign Reflex Arc messages
CONVERSATION_STIMULUS = "CONVERSATION_STIMULUS"  # chat → workers (input features)
# LEGACY:REFLEX_SIGNAL + REFLEX_RESULT were the v1 reflex arc carrier types.
# Current path: TitanVM evaluates reflexes inline and emits REFLEX_REWARD
# directly to FilterDown. Kept for future multi-worker reflex arbitration.
REFLEX_SIGNAL = "REFLEX_SIGNAL"                  # LEGACY:workers → collector (Intuition signals)
REFLEX_RESULT = "REFLEX_RESULT"                  # LEGACY:collector → consciousness (fired reflexes)
REFLEX_REWARD = "REFLEX_REWARD"                  # TitanVM → FilterDown (interaction reward score)
STATE_SNAPSHOT = "STATE_SNAPSHOT"                  # StateRegister → Spirit (full 30DT for enrichment)
OBSERVABLES_SNAPSHOT = "OBSERVABLES_SNAPSHOT"
TITAN_SELF_STATE = "TITAN_SELF_STATE"
FILTER_DOWN_V5 = "FILTER_DOWN_V5"

DREAM_STATE_CHANGED = "DREAM_STATE_CHANGED"  # dream_state_worker → all + → timechain (sleep/wake transition; producer)
DREAM_WAKE_REQUEST = "DREAM_WAKE_REQUEST"
DREAM_WAKE_FORWARD = "DREAM_WAKE_FORWARD"
DREAM_INBOX_ENQUEUE = "DREAM_INBOX_ENQUEUE"
DREAM_INBOX_REPLAY = "DREAM_INBOX_REPLAY"
FORCE_DREAM_REQUEST = "FORCE_DREAM_REQUEST"  # CommandSender → cognitive (was → spirit; rewired post)

STUDIO_WORKER_READY = "STUDIO_WORKER_READY"
STUDIO_RENDER_REQUEST = "STUDIO_RENDER_REQUEST"
STUDIO_RENDER_COMPLETED = "STUDIO_RENDER_COMPLETED"

CHI_UPDATED = "CHI_UPDATED"                                    # spirit → all (chi.state)
PI_HEARTBEAT_UPDATED = "PI_HEARTBEAT_UPDATED"                  # spirit → all (pi_heartbeat.state)
DREAMING_STATE_UPDATED = "DREAMING_STATE_UPDATED"              # spirit → all (dreaming.state)
META_REASONING_STATS_UPDATED = "META_REASONING_STATS_UPDATED"  # spirit → all (meta_reasoning.state)
MSL_STATE_UPDATED = "MSL_STATE_UPDATED"                        # reserved (msl.state) — no producer yet
SOLANA_BALANCE_UPDATED = "SOLANA_BALANCE_UPDATED"              # kernel → all (network.balance)
MEMORY_STATUS_UPDATED = "MEMORY_STATUS_UPDATED"                # memory → all (memory.status)
MEMORY_MEMPOOL_UPDATED = "MEMORY_MEMPOOL_UPDATED"              # memory → all (memory.mempool)
MEMORY_TOP_UPDATED = "MEMORY_TOP_UPDATED"                      # memory → all (memory.top)
MEMORY_TOPOLOGY_UPDATED = "MEMORY_TOPOLOGY_UPDATED"            # memory → all (memory.topology)
MEMORY_KNOWLEDGE_GRAPH_UPDATED = "MEMORY_KNOWLEDGE_GRAPH_UPDATED"  # memory → all (memory.knowledge_graph)
TOPOLOGY_STATE_UPDATED = "TOPOLOGY_STATE_UPDATED"              # spirit → all (topology.state — Batch E)
REASONING_STATS_UPDATED = "REASONING_STATS_UPDATED"            # spirit → all (reasoning.state)
EXPRESSION_COMPOSITES_UPDATED = "EXPRESSION_COMPOSITES_UPDATED"  # spirit → all (expression.composites)
EXPRESSION_TRANSLATOR_STATS_UPDATED = "EXPRESSION_TRANSLATOR_STATS_UPDATED"
NEUROMOD_STATS_UPDATED = "NEUROMOD_STATS_UPDATED"              # spirit → all (neuromods.full)
# Producer-event change-edge notifications. Consumed by trinity 130D dim
# formulas (plugin._STATS_CACHE_EVENT_TYPES) + observatory writers; api
# subprocess reads canonical state SHM-direct per Preamble.
SOCIAL_STATS_UPDATED = "SOCIAL_STATS_UPDATED"                  # persona → all (social.stats)
LANGUAGE_STATS_UPDATED = "LANGUAGE_STATS_UPDATED"              # language teacher → all (language.stats)
META_TEACHER_STATS_UPDATED = "META_TEACHER_STATS_UPDATED"      # meta-teacher → all (meta_teacher.stats)
CGN_STATS_UPDATED = "CGN_STATS_UPDATED"                        # cgn → all (cgn.stats)
SOCIAL_PERCEPTION_STATS_UPDATED = "SOCIAL_PERCEPTION_STATS_UPDATED"

EXTERNAL_INTENT = "EXTERNAL_INTENT"              # wallet_observer → spirit (DI/I/donation)

# Observatory V2: real-time frontend events (spirit → v4_bridge → WebSocket)
NEUROMOD_UPDATE = "NEUROMOD_UPDATE"      # spirit → v4_bridge (every Tier 2 tick)
HORMONE_FIRED = "HORMONE_FIRED"          # spirit → v4_bridge (on program fire)
EXPRESSION_FIRED = "EXPRESSION_FIRED"    # spirit → v4_bridge (on composite fire)

NEUROMOD_EXTERNAL_NUDGE = "NEUROMOD_EXTERNAL_NUDGE"

HORMONE_STIMULUS = "HORMONE_STIMULUS"    # ns_worker → hormonal_worker (per-hormone stimulus accumulation)
HORMONE_CONSUME = "HORMONE_CONSUME"      # expression_worker → hormonal_worker (per-hormone depletion on composite fire)

SPEAK_REQUEST = "SPEAK_REQUEST"          # spirit → language (compose from felt-state)
TEACHER_SIGNALS = "TEACHER_SIGNALS"      # language → spirit (MSL signals + vocab updates)
LANGUAGE_STATS_UPDATE = "LANGUAGE_STATS_UPDATE"  # language → spirit (periodic stats broadcast)

ADVISOR_REFRACTORY_STATE = "ADVISOR_REFRACTORY_STATE"  # outer_interface_worker → cognitive_worker (on change; coalesce=("titan_id",))
WORD_PERTURBATION_HINT = "WORD_PERTURBATION_HINT"      # outer_interface_worker → language_worker (per pending; TTL≤200ms consumer-side)
SPEAK_REQUEST_PENDING = "SPEAK_REQUEST_PENDING"        # expression_worker → cognitive_worker + outer_interface_worker (SPEAK has fired; consumer assembles full SPEAK_REQUEST)


EXPRESSION_WORKER_READY = "EXPRESSION_WORKER_READY"    # expression_worker → all (informational, on boot)

NS_REWARD = "NS_REWARD"                                # expression_worker → cognitive_worker (composite → NS program reward)

EXPERIENCE_RECORD = "EXPERIENCE_RECORD"                # producers → cognitive_worker (Record stage of distillation loop)

EPISODE_RECORD = "EPISODE_RECORD"                      # producers → cognitive_worker (Record stage of the Episodic faculty)

OUTER_INTERFACE_STATS_UPDATED = "OUTER_INTERFACE_STATS_UPDATED"  # 2.5s coalesced — /v4/self-exploration
KIN_SIGNATURE_UPDATED = "KIN_SIGNATURE_UPDATED"                  # 2.5s coalesced — /v4/kin-signature
KIN_SOCIETY_UPDATED = "KIN_SOCIETY_UPDATED"                      # 10s coalesced  — /v4/kin-society

SELF_REFLECTION_STATS_UPDATED = "SELF_REFLECTION_STATS_UPDATED"  # 2.5s coalesced — /v4/self-reflection
SELF_REASONING_INSIGHT = "SELF_REASONING_INSIGHT"                # on insight    — cognitive_worker meta-feed
CODING_EXPLORER_STATS_UPDATED = "CODING_EXPLORER_STATS_UPDATED"  # 5s coalesced  — /v4/coding-explorer
CODING_INSIGHT = "CODING_INSIGHT"                                # on insight    — cgn_module cross-insight propagation
PREDICTION_STATS_UPDATED = "PREDICTION_STATS_UPDATED"
PREDICTION_GENERATED = "PREDICTION_GENERATED"                    # on prediction — cognitive_worker novelty consumer

# Query/Response (sync via request-id)
QUERY = "QUERY"
RESPONSE = "RESPONSE"

META_CGN_SIGNAL = "META_CGN_SIGNAL"

EMOT_CGN_SIGNAL = "EMOT_CGN_SIGNAL"

EMOT_CHAIN_EVIDENCE = "EMOT_CHAIN_EVIDENCE"
FELT_CLUSTER_UPDATE = "FELT_CLUSTER_UPDATE"

CGN_STATE_SNAPSHOT = "CGN_STATE_SNAPSHOT"

CGN_BETA_SNAPSHOT = "CGN_BETA_SNAPSHOT"

TRAJECTORY_UPDATE = "TRAJECTORY_UPDATE"

NS_URGENCIES_UPDATE = "NS_URGENCIES_UPDATE"

SPACE_TOPOLOGY_UPDATE = "SPACE_TOPOLOGY_UPDATE"

NEUROMOD_LEVELS_UPDATE = "NEUROMOD_LEVELS_UPDATE"

PI_PHASE_UPDATE = "PI_PHASE_UPDATE"


BUS_BACKPRESSURE = "BUS_BACKPRESSURE"

META_REASON_REQUEST = "META_REASON_REQUEST"
META_REASON_RESPONSE = "META_REASON_RESPONSE"
META_REASON_OUTCOME = "META_REASON_OUTCOME"

TIMECHAIN_SIMILAR = "TIMECHAIN_SIMILAR"
TIMECHAIN_SIMILAR_RESP = "TIMECHAIN_SIMILAR_RESP"

META_CHAIN_COMPLETE = "META_CHAIN_COMPLETE"
META_TEACHER_FEEDBACK = "META_TEACHER_FEEDBACK"
META_TEACHER_GROUNDING = "META_TEACHER_GROUNDING"
META_TEACHER_PEER_QUERY = "META_TEACHER_PEER_QUERY"
META_TEACHER_PEER_RESPONSE = "META_TEACHER_PEER_RESPONSE"


def make_msg(
    msg_type: str,
    src: str,
    dst: str,
    payload: Optional[dict] = None,
    rid: Optional[str] = None,
) -> dict:
    """Create a properly formatted bus message."""
    return {
        "type": msg_type,
        "src": src,
        "dst": dst,
        "ts": time.time(),
        "rid": rid,
        "payload": payload or {},
    }


def make_request(src: str, dst: str, payload: dict) -> dict:
    """Create a QUERY message with a unique request ID for sync request/response."""
    return make_msg(QUERY, src, dst, payload, rid=str(uuid.uuid4()))


class DivineBus:
    """Central message router using Queue per module."""

    # State message types → routed to blackboard (latest-value, no queue pressure)
    STATE_MSG_TYPES = {
        BODY_STATE, MIND_STATE, SPIRIT_STATE,
        OUTER_BODY_STATE, OUTER_MIND_STATE, OUTER_SPIRIT_STATE,
        OUTER_TRINITY_STATE, SPHERE_PULSE, FILTER_DOWN_V4,
    }

    _STATE_NO_BROADCAST_TYPES = frozenset({
        BODY_STATE,    # Schumann body 7.83 Hz  — consumers read inner/outer_body_5d
        MIND_STATE,    # Schumann mind 23.49 Hz — read inner/outer_mind_15d
        SPIRIT_STATE,  # Schumann spirit 70.47 Hz — read inner/outer_spirit_45d
    })

    _HIGH_RATE_BROADCAST_TYPES = frozenset({
        SPHERE_PULSE,
        "PI_HEARTBEAT_UPDATED",                 # ~10 Hz π-heartbeat (SSE stream)
        "BIG_PULSE",                            # frequent state aggregation (SSE stream)
        "TOPOLOGY_STATE_UPDATED",               # frequent topology snapshots (SSE stream)
        # Rust types (no Python module constants — Rust-only publishers)
        "INNER_SPIRIT_FILTER_DOWN",             # 70.47 Hz from inner-spirit-rs
        "UNIFIED_SPIRIT_FILTER_DOWN",           # GLOBAL filter at Schumann
        "UNIFIED_SPIRIT_SELF_ASSEMBLED",        # 70.47 Hz from unified-spirit-rs
        "TRINITY_SUBSTRATE_TOPOLOGY_UPDATED",   # high-freq from trinity-rs
    })

    def __init__(self, maxsize: int = 1000, multiprocess: bool = False):
        self._maxsize = maxsize
        self._multiprocess = multiprocess
        self._blackboard = SharedBlackboard()
        self._broker = None
        self._client = None
        # module_name → list[Queue]  (a module may have multiple subscribers)
        self._subscribers: dict[str, list[AnyQueue]] = {}
        # All registered module names (for broadcast)
        self._modules: set[str] = set()
        # Modules that only receive targeted messages (excluded from dst="all" broadcasts)
        self._reply_only: set[str] = set()
        self._broadcast_filters: dict[str, frozenset[str]] = {}
        self._lock = threading.RLock()
        self._stats = {
            "published": 0, "dropped": 0, "routed": 0,
            "filtered_broadcasts": 0,
            "non_kernel_internal_subscribe_under_socket": 0,
        }
        # Optional callback called during request() polling to drain worker send queues.
        # Set by TitanCore to guardian.drain_send_queues so responses flow back.
        self._poll_fn: Optional[Callable] = None
        self._timeout_warned_at: "OrderedDict[tuple[str, str], float]" = OrderedDict()
        self._TIMEOUT_WARNED_MAX = 2048
        # Bus census: if enabled via TITAN_BUS_CENSUS=1, register
        # this bus as the depth sampler so the census writer can sample
        # qsize() of every subscriber queue periodically.
        _census.register_depth_sampler(self.sample_census_depths)

    def subscribe(self, module_name: str, reply_only: bool = False,
                  types: Optional[Iterable[str]] = None) -> AnyQueue:
        """Register a module and return its dedicated receive queue."""
        if self._broker is not None and not _is_kernel_internal(module_name):
            with self._lock:
                self._stats["non_kernel_internal_subscribe_under_socket"] += 1
            logger.warning(
                "[DivineBus] CONTRACT VIOLATION: bus.subscribe('%s', reply_only=%s) called under socket mode for a "
                "non-kernel-internal name. Workers must use setup_worker_bus → BusSocketClient. Returning in-process Queue "
                "defensively, but this caller is off-contract.md Update _KERNEL_INTERNAL_NAMES if this name IS kernel-internal.",
                module_name, reply_only,
            )
        if self._multiprocess:
            q: AnyQueue = MPQueue(maxsize=self._maxsize)
        else:
            q = ThreadQueue(maxsize=self._maxsize)
        with self._lock:
            self._subscribers.setdefault(module_name, []).append(q)
            self._modules.add(module_name)
            if reply_only:
                self._reply_only.add(module_name)
            if types is not None:
                new_set = frozenset(types)
                existing = self._broadcast_filters.get(module_name)
                if existing is None:
                    self._broadcast_filters[module_name] = new_set
                else:
                    self._broadcast_filters[module_name] = existing | new_set
            queue_count = len(self._subscribers[module_name])
            filter_size = (
                len(self._broadcast_filters[module_name])
                if module_name in self._broadcast_filters else None
            )
        logger.info(
            "[DivineBus] Module '%s' subscribed (queues: %d, reply_only=%s, "
            "broadcast_filter=%s)",
            module_name, queue_count, reply_only,
            "wildcard" if filter_size is None else f"{filter_size} types",
        )
        return q

    def unsubscribe(self, module_name: str, q: AnyQueue) -> None:
        """Remove a specific queue for a module."""
        with self._lock:
            if module_name in self._subscribers:
                try:
                    self._subscribers[module_name].remove(q)
                except ValueError:
                    pass
                if not self._subscribers[module_name]:
                    del self._subscribers[module_name]
                    self._modules.discard(module_name)
                    # Clear filter + reply_only when the last queue for
                    # this name goes away — keeps state in lockstep with
                    # subscription lifetime.
                    self._broadcast_filters.pop(module_name, None)
                    self._reply_only.discard(module_name)
        logger.info("[DivineBus] Module '%s' unsubscribed", module_name)

    @property
    def blackboard(self) -> SharedBlackboard:
        """Access the shared blackboard for latest-value state reads."""
        return self._blackboard

    def get_broadcast_filter(self, module_name: str) -> Optional[frozenset[str]]:
        """Option B introspection — return the broadcast filter for a name."""
        with self._lock:
            return self._broadcast_filters.get(module_name)

    def publish(self, msg: dict) -> int:
        """Route a message to destination queue(s). State messages also written to blackboard (latest-value)."""
        dst = msg.get("dst", "")
        msg_type = msg.get("type", "")
        self._stats["published"] += 1
        _census.record_emission(msg_type, dst)
        delivered = 0

        # State messages → write to blackboard (latest-value, zero backpressure)
        if msg_type in self.STATE_MSG_TYPES:
            bb_key = f"{msg.get('src', 'unknown')}_{msg_type}"
            self._blackboard.write(bb_key, msg)

        if msg_type in self._STATE_NO_BROADCAST_TYPES:
            return delivered

        if dst == "all":
            src = msg.get("src", "")
            filtered_count = 0
            high_rate_skip = (
                msg_type in self._HIGH_RATE_BROADCAST_TYPES
            )
            with self._lock:
                snapshot = []
                for mod_name, queues in list(self._subscribers.items()):
                    if mod_name == src:
                        continue
                    if mod_name in self._reply_only:
                        continue
                    flt = self._broadcast_filters.get(mod_name)
                    if high_rate_skip and flt is None:
                        filtered_count += 1
                        continue
                    if flt is not None and msg_type not in flt:
                        filtered_count += 1
                        continue
                    snapshot.append((mod_name, list(queues)))
            if filtered_count:
                self._stats["filtered_broadcasts"] += filtered_count
            for mod_name, queues in snapshot:
                for q in queues:
                    if self._try_put(q, msg, subscriber=mod_name):
                        delivered += 1
        else:
            with self._lock:
                queues = list(self._subscribers.get(dst, []))
            if queues:
                for q in queues:
                    if self._try_put(q, msg, subscriber=dst):
                        delivered += 1
            else:
                logger.debug("[DivineBus] No subscriber for dst='%s', msg type=%s",
                             dst, msg.get("type"))

        broker = self._broker
        if broker is not None:
            try:
                broker.publish(msg)
            except Exception:  # noqa: BLE001
                logger.exception("[DivineBus] broker.publish raised; in-process delivery unaffected")
        else:
            client = self._client
            if client is not None:
                try:
                    client.publish(msg)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "[DivineBus] client.publish raised; in-process delivery unaffected")

        self._stats["routed"] += delivered
        return delivered

    def publish_in_process(self, msg: dict) -> int:
        """"""
        msg = dict(msg)  # defensive copy
        msg.setdefault("ts", time.time())
        src = msg.get("src", "?")
        dst = msg.get("dst", "all")
        msg_type = msg.get("type", "")

        with self._lock:
            self._stats["published"] += 1

        if msg_type in self._STATE_NO_BROADCAST_TYPES:
            return 0

        delivered = 0
        if dst == "all":
            # Option B filter applied here too — broker-callback path is
            # the v2 mode's hot route from worker → kernel-side subscribers.
            filtered_count = 0
            high_rate_skip = (
                msg_type in self._HIGH_RATE_BROADCAST_TYPES
            )
            with self._lock:
                snapshot = []
                for mod_name, queues in list(self._subscribers.items()):
                    if mod_name == src:
                        continue
                    if mod_name in self._reply_only:
                        continue
                    flt = self._broadcast_filters.get(mod_name)
                    if high_rate_skip and flt is None:
                        filtered_count += 1
                        continue
                    if flt is not None and msg_type not in flt:
                        filtered_count += 1
                        continue
                    snapshot.append((mod_name, list(queues)))
            if filtered_count:
                self._stats["filtered_broadcasts"] += filtered_count
            for mod_name, queues in snapshot:
                for q in queues:
                    if self._try_put(q, msg, subscriber=mod_name):
                        delivered += 1
        else:
            with self._lock:
                queues = list(self._subscribers.get(dst, []))
            for q in queues:
                if self._try_put(q, msg, subscriber=dst):
                    delivered += 1
        self._stats["routed"] += delivered
        return delivered

    # ── Microkernel — broker attach/detach ──────────────────

    def attach_broker(self, broker) -> None:
        """Attach a started BusSocketServer so publish() also fans out to cross-process subscribers. Idempotent (re-
        attach replaces).
        """
        self._broker = broker
        logger.info("[DivineBus] socket broker attached (path=%s)",
                    getattr(broker, "sock_path", "?"))

    def detach_broker(self) -> None:
        """Detach the broker (kernel shutdown). Bus reverts to in-process-only delivery for any final messages.
        Idempotent.
        """
        if self._broker is not None:
            logger.info("[DivineBus] socket broker detached")
            self._broker = None

    @property
    def has_socket_broker(self) -> bool:
        """True if a Unix-socket broker is attached ( mode)."""
        return self._broker is not None

    # ── Microkernel — outbound client attach/detach ─────

    def attach_client(self, client) -> None:
        """Attach an outbound BusSocketClient (l0_rust mode)."""
        self._client = client
        logger.info(
            "[DivineBus] outbound bus client attached (name=%s, sock=%s)",
            getattr(client, "name", "?"),
            getattr(client, "sock_path", "?"))

    def detach_client(self) -> None:
        """Detach the outbound client (kernel shutdown). Idempotent."""
        if self._client is not None:
            logger.info("[DivineBus] outbound bus client detached")
            self._client = None

    @property
    def has_socket_client(self) -> bool:
        """True if an outbound client is attached ( mode)."""
        return self._client is not None

    def flush(self, timeout: float = 5.0) -> bool:
        """passthrough — block until outbound buffer drained."""
        client = self._client
        if client is None:
            return True
        try:
            return client.flush(timeout=timeout)
        except Exception:  # noqa: BLE001
            logger.exception("[DivineBus] flush raised — treating as drained")
            return True

    def _try_put(self, q: AnyQueue, msg: dict, subscriber: str = "?") -> bool:
        """Non-blocking put. Returns True on success, False if queue full."""
        try:
            q.put_nowait(msg)
            return True
        except Full:
            self._stats["dropped"] += 1
            _census.record_drop(subscriber, msg.get("type", ""))
            logger.warning("[DivineBus] Queue full for '%s', dropped msg type=%s dst=%s",
                           subscriber, msg.get("type"), msg.get("dst"))
            return False

    def drain(self, q: AnyQueue, max_msgs: int = 100) -> list[dict]:
        """Read up to max_msgs from a queue (non-blocking)."""
        msgs = []
        for _ in range(max_msgs):
            try:
                msgs.append(q.get_nowait())
            except Empty:
                break
        if msgs:
            _census.record_drain("?", len(msgs))
        return msgs

    def sample_census_depths(self) -> None:
        """Sample qsize() of all subscriber queues into census log."""
        with self._lock:
            snapshot = {k: list(v) for k, v in self._subscribers.items()}
        _census.sample_queue_depths(snapshot)

    _DEPRECATION_WARNED: "set[tuple[str, int]]" = set()

    def request(
        self, src: str, dst: str, payload: dict, timeout: float = 10.0, reply_queue: Optional[AnyQueue] = None
    ) -> Optional[dict]:
        """Synchronous request/response over the bus."""
        # One-shot deprecation warning per call site (file, line).
        try:
            import inspect
            import warnings as _warnings
            frame = inspect.currentframe()
            if frame is not None and frame.f_back is not None:
                caller = frame.f_back
                site = (caller.f_code.co_filename, caller.f_lineno)
                if site not in DivineBus._DEPRECATION_WARNED:
                    DivineBus._DEPRECATION_WARNED.add(site)
                    _warnings.warn(
                        f"DivineBus.request() is deprecated. Caller: {site[0]}:{site[1]}. Use SHM "
                        f"via StateRegistryReader for state lookup or "
                        f"bus.request_async with explicit timeout for "
                        f"work.",
                        DeprecationWarning, stacklevel=2,
                    )
        except Exception:
            # Never let deprecation telemetry break the call path itself.
            pass

        msg = make_request(src, dst, payload)
        rid = msg["rid"]
        if reply_queue is None:
            logger.error("[DivineBus] request() requires a reply_queue")
            return None

        self.publish(msg)

        deadline = time.time() + timeout
        while time.time() < deadline:
            # Drain worker send queues so responses flow back through bus
            if self._poll_fn:
                try:
                    self._poll_fn()
                except Exception:
                    pass
            try:
                reply = reply_queue.get(timeout=min(0.2, max(0.01, deadline - time.time())))
                if reply.get("type") == RESPONSE and reply.get("rid") == rid:
                    return reply
                # Not our reply — only keep RESPONSE messages (discard stale broadcasts)
                if reply.get("type") == RESPONSE:
                    self._try_put(reply_queue, reply)
                # else: silently discard broadcast messages that leaked into reply queue
            except Empty:
                continue

        pair = (src, dst)
        now = time.time()
        last = self._timeout_warned_at.get(pair, 0)
        if now - last >= 30.0:
            logger.warning("[DivineBus] Request timed out: %s → %s (rid=%s)", src, dst, rid)
            # L3: OrderedDict + FIFO cap at 2048 entries.
            self._timeout_warned_at[pair] = now
            self._timeout_warned_at.move_to_end(pair)
            while len(self._timeout_warned_at) > self._TIMEOUT_WARNED_MAX:
                self._timeout_warned_at.popitem(last=False)
        else:
            logger.debug("[DivineBus] Request timed out (throttled): %s → %s (rid=%s)",
                         src, dst, rid)
        return None

    async def request_async(
        self,
        src: str,
        dst: str,
        payload: dict,
        timeout: float = 10.0,
        reply_queue: Optional[AnyQueue] = None,
    ) -> Optional[dict]:
        """Async wrapper around request() — routes the blocking reply wait through the dedicated bus_ipc_pool (NOT the
        default asyncio pool).
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            get_bus_ipc_pool(),
            self.request,
            src, dst, payload, timeout, reply_queue,
        )

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    @property
    def modules(self) -> set[str]:
        return set(self._modules)



_emit_gate_last_ts: dict[tuple, float] = {}
import threading as _threading
from titan_hcl.params import load_titan_params
_emit_gate_lock = _threading.Lock()


def emit_meta_cgn_signal(
    sender,
    src: str,
    consumer: str,
    event_type: str,
    intensity: float = 1.0,
    domain: Optional[str] = None,
    narrative_context: Optional[dict] = None,
    reason: Optional[str] = None,
    min_interval_s: float = 0.5,
) -> bool:
    """Emit a META_CGN_SIGNAL with architectural invariants enforced."""
    # 1. Mapping check — refuse to emit orphan signals.
    try:
        from .logic.meta_cgn import SIGNAL_TO_PRIMITIVE
    except ImportError:
        SIGNAL_TO_PRIMITIVE = None

    if SIGNAL_TO_PRIMITIVE is not None and (consumer, event_type) not in SIGNAL_TO_PRIMITIVE:
        try:
            from .core.bus_health import get_global_monitor
            m = get_global_monitor()
            if m is not None:
                m.record_orphan(consumer, event_type)
        except Exception:
            pass
        logger.warning(
            "[emit_meta_cgn_signal] REFUSED orphan emission from %s: "
            "(%s, %s) has no SIGNAL_TO_PRIMITIVE mapping. reason=%s",
            src, consumer, event_type, reason,
        )
        return False

    # 2. Rate gate — drop if we emitted too recently for this tuple.
    key = (src, consumer, event_type)
    now = time.time()
    with _emit_gate_lock:
        last = _emit_gate_last_ts.get(key, 0.0)
        if now - last < min_interval_s:
            try:
                from .core.bus_health import get_global_monitor
                m = get_global_monitor()
                if m is not None:
                    m.record_rate_drop(src, consumer, event_type)
            except Exception:
                pass
            return False
        _emit_gate_last_ts[key] = now

    # 3. Build message (shape identical for both transports).
    payload = {
        "consumer": consumer,
        "event_type": event_type,
        "intensity": float(max(0.0, min(1.0, intensity))),
    }
    if domain is not None:
        payload["domain"] = str(domain)[:40]
    if narrative_context is not None:
        payload["narrative_context"] = narrative_context
    if reason is not None:
        payload["reason"] = str(reason)[:120]

    msg = {
        "type": META_CGN_SIGNAL,
        "src": src,
        "dst": "cognitive_worker",
        "ts": now,
        "rid": None,
        "payload": payload,
    }

    # 4. Dispatch via duck-typed sender.
    _is_main_bus = False
    try:
        if hasattr(sender, "put_nowait"):
            # Worker path: multiprocessing.Queue-like. Guardian drain loop
            # will observe + record emission in parent's BusHealthMonitor.
            sender.put_nowait(msg)
        elif hasattr(sender, "publish"):
            # Main-process path: DivineBus. Publish directly; we'll record
            # emission here (step 5) since Guardian drain only observes
            # worker send_queues.
            sender.publish(msg)
            _is_main_bus = True
        else:
            logger.warning(
                "[emit_meta_cgn_signal] Unknown sender type %s — cannot dispatch "
                "(%s, %s) from %s",
                type(sender).__name__, consumer, event_type, src)
            return False
    except Exception as _disp_err:
        swallow_warn(
            f"[emit_meta_cgn_signal] dispatch failed ({consumer}, "
            f"{event_type}) from {src}",
            _disp_err, key="bus.emit_meta_cgn_signal")
        return False

    try:
        from .core.bus_health import get_global_monitor
        m = get_global_monitor()
        if m is not None:
            m.record_emission(src, consumer, event_type, intensity)
    except Exception:
        pass

    return True




def emit_emot_cgn_signal(
    sender,
    src: str,
    consumer: str,
    event_type: str,
    intensity: float = 1.0,
    domain: Optional[str] = None,
    narrative_context: Optional[dict] = None,
    reason: Optional[str] = None,
    min_interval_s: float = 0.5,
) -> bool:
    """Emit an EMOT_CGN_SIGNAL with same invariant guards as emit_meta_cgn_signal."""
    # 1. Mapping check — refuse orphan emissions.
    try:
        from .logic.emot_cgn import EMOT_SIGNAL_TO_PRIMITIVE
    except ImportError:
        EMOT_SIGNAL_TO_PRIMITIVE = None

    if EMOT_SIGNAL_TO_PRIMITIVE is not None and (consumer, event_type) not in EMOT_SIGNAL_TO_PRIMITIVE:
        try:
            from .core.bus_health import get_global_monitor
            m = get_global_monitor()
            if m is not None:
                m.record_orphan(consumer, event_type)
        except Exception:
            pass
        logger.warning(
            "[emit_emot_cgn_signal] REFUSED orphan emission from %s: "
            "(%s, %s) has no EMOT_SIGNAL_TO_PRIMITIVE mapping. reason=%s",
            src, consumer, event_type, reason,
        )
        return False

    # 2. Rate gate.
    key = ("emot", src, consumer, event_type)
    now = time.time()
    with _emit_gate_lock:
        last = _emit_gate_last_ts.get(key, 0.0)
        if now - last < min_interval_s:
            try:
                from .core.bus_health import get_global_monitor
                m = get_global_monitor()
                if m is not None:
                    m.record_rate_drop(src, consumer, event_type)
            except Exception:
                pass
            return False
        _emit_gate_last_ts[key] = now

    # 3. Build message.
    payload = {
        "consumer": consumer,
        "event_type": event_type,
        "intensity": float(max(0.0, min(1.0, intensity))),
    }
    if domain is not None:
        payload["domain"] = str(domain)[:40]
    if narrative_context is not None:
        payload["narrative_context"] = narrative_context
    if reason is not None:
        payload["reason"] = str(reason)[:120]

    msg = {
        "type": EMOT_CGN_SIGNAL,
        "src": src,
        "dst": "all",
        "ts": now,
        "rid": None,
        "payload": payload,
    }

    # 4. Dispatch.
    _is_main_bus = False
    try:
        if hasattr(sender, "put_nowait"):
            sender.put_nowait(msg)
        elif hasattr(sender, "publish"):
            sender.publish(msg)
            _is_main_bus = True
        else:
            logger.warning(
                "[emit_emot_cgn_signal] Unknown sender type %s — cannot dispatch "
                "(%s, %s) from %s",
                type(sender).__name__, consumer, event_type, src)
            return False
    except Exception as _disp_err:
        swallow_warn(
            f"[emit_emot_cgn_signal] dispatch failed ({consumer}, "
            f"{event_type}) from {src}",
            _disp_err, key="bus.emit_emot_cgn_signal")
        return False

    try:
        from .core.bus_health import get_global_monitor
        m = get_global_monitor()
        if m is not None:
            m.record_emission(src, consumer, event_type, intensity)
    except Exception:
        pass

    return True




def emit_emot_chain_evidence(
    sender, src: str, chain_id: int,
    dominant_at_start: str, dominant_at_end: str,
    terminal_reward: float, ctx: Optional[dict] = None,
) -> bool:
    """Send EMOT_CHAIN_EVIDENCE to emot_cgn worker. Called from meta_reasoning._conclude_chain per chain. Returns
    True if sent.
    """
    try:
        msg = {
            "type": EMOT_CHAIN_EVIDENCE,
            "src": src, "dst": "emot_cgn", "ts": time.time(), "rid": None,
            "payload": {
                "chain_id": int(chain_id),
                "dominant_at_start": str(dominant_at_start),
                "dominant_at_end": str(dominant_at_end),
                "terminal_reward": float(terminal_reward),
                "ctx": dict(ctx) if ctx else {},
            },
        }
        if hasattr(sender, "put_nowait"):
            sender.put_nowait(msg)
        elif hasattr(sender, "publish"):
            sender.publish(msg)
        else:
            return False
        return True
    except Exception as e:
        swallow_warn("[emit_emot_chain_evidence] failed", e,
                     key="bus.emit_emot_chain_evidence")
        return False


def emit_meta_chain_complete(
    sender, src: str, chain_id: int, primitives_used: list,
    primitive_transitions: list, chain_length: int, domain: str,
    task_success: float, chain_iql_confidence: float,
    start_epoch: int, conclude_epoch: int,
    context_summary: Optional[dict] = None,
    haov_hypothesis_id: Optional[str] = None,
    final_observation: Optional[dict] = None,
    outer_summary: Optional[dict] = None,
    step_arguments: Optional[list] = None,
    context_signature: Optional[list] = None,
    binding_outcome: Optional[dict] = None,
) -> bool:
    """Send META_CHAIN_COMPLETE to meta_teacher (and any other subscribers). Called from
    meta_reasoning._conclude_chain after all existing hooks. Emitted unconditionally — teacher worker decides
    whether to critique.
    """
    try:
        payload: dict = {
            "chain_id": int(chain_id),
            "primitives_used": list(primitives_used),
            "primitive_transitions": [
                (str(a), str(b)) for a, b in primitive_transitions
            ],
            "chain_length": int(chain_length),
            "domain": str(domain or "general"),
            "task_success": float(max(0.0, min(1.0, task_success))),
            "chain_iql_confidence": float(
                max(0.0, min(1.0, chain_iql_confidence))),
            "start_epoch": int(start_epoch),
            "conclude_epoch": int(conclude_epoch),
            "context_summary": dict(context_summary) if context_summary else {},
            "haov_hypothesis_id": haov_hypothesis_id,
            "final_observation": dict(final_observation) if final_observation else {},
        }
        # additions — only included when non-None / non-empty so
        # legacy-chain payloads stay byte-for-byte compatible.
        if outer_summary:
            payload["outer_summary"] = dict(outer_summary)
        if step_arguments:
            payload["step_arguments"] = list(step_arguments)
        if context_signature is not None:
            payload["context_signature"] = list(context_signature)
        if binding_outcome:
            payload["binding_outcome"] = dict(binding_outcome)
        msg = {
            "type": META_CHAIN_COMPLETE,
            "src": src, "dst": "all", "ts": time.time(), "rid": None,
            "payload": payload,
        }
        if hasattr(sender, "put_nowait"):
            sender.put_nowait(msg)
        elif hasattr(sender, "publish"):
            sender.publish(msg)
        else:
            return False
        return True
    except Exception as e:
        swallow_warn("[emit_meta_chain_complete] failed", e,
                     key="bus.emit_meta_chain_complete")
        return False


def emit_felt_cluster_update(
    sender, src: str, feature_vec_150d: Optional[list] = None,
    felt_tensor_130d: Optional[list] = None,
) -> bool:
    """Send FELT_CLUSTER_UPDATE to emot_cgn worker. Called from spirit (or meta_reasoning._start_chain). Callers can
    pass EITHER the full 150D feature vector OR just the 130D felt tensor — worker builds the 150D from 130D using
    its own context if only 130D provided. Returns True if sent.
    """
    try:
        payload = {}
        if feature_vec_150d is not None:
            payload["feature_vec_150d"] = list(feature_vec_150d)
        if felt_tensor_130d is not None:
            payload["felt_tensor_130d"] = list(felt_tensor_130d)
        if not payload:
            return False
        msg = {
            "type": FELT_CLUSTER_UPDATE,
            "src": src, "dst": "emot_cgn", "ts": time.time(), "rid": None,
            "payload": payload,
        }
        if hasattr(sender, "put_nowait"):
            sender.put_nowait(msg)
        elif hasattr(sender, "publish"):
            sender.publish(msg)
        else:
            return False
        return True
    except Exception as e:
        swallow_warn("[emit_felt_cluster_update] failed", e,
                     key="bus.emit_felt_cluster_update")
        return False


# Bus-hygiene: per-domain coalescing
# guard so a domain event storm in any one producer process cannot become a bus
# storm. Per-process state (each worker is its own process).
EXPERIENCE_RECORD_MIN_INTERVAL_S = 2.0
_experience_record_last_emit: dict = {}


def emit_experience_record(
    sender, src: str, domain: str, action_taken: str, outcome_score: float,
    context: Optional[dict] = None, epoch_id: int = 0,
    min_interval_s: Optional[float] = None, coalesce_key: Optional[str] = None,
) -> bool:
    """Emit a targeted EXPERIENCE_RECORD frame — Record stage of the ExperienceOrchestrator Record→Distill→Bias loop
    ( phase_c_restoration_and_enrichment.md). Per-worker producers call this with the SEMANTIC content they own;
    cognitive_worker enriches + records.
    """
    now = time.time()
    iv = (EXPERIENCE_RECORD_MIN_INTERVAL_S
          if min_interval_s is None else min_interval_s)
    if not str(domain):
        return False
    key = str(coalesce_key) if coalesce_key else str(domain)
    if now - _experience_record_last_emit.get(key, 0.0) < iv:
        return False  # coalesced — bus hygiene
    msg = {
        "type": EXPERIENCE_RECORD,
        "src": src,
        "dst": "cognitive_worker",
        "ts": now,
        "rid": None,
        "payload": {
            "domain": str(domain),
            "action_taken": str(action_taken)[:200],
            "outcome_score": float(outcome_score),
            "context": context if isinstance(context, dict) else {},
            "epoch_id": int(epoch_id or 0),
            "ts": now,
        },
    }
    try:
        if hasattr(sender, "put_nowait"):
            sender.put_nowait(msg)
        elif hasattr(sender, "publish"):
            sender.publish(msg)
        else:
            return False
        _experience_record_last_emit[key] = now
        return True
    except Exception as e:
        swallow_warn("[emit_experience_record] failed", e,
                     key="bus.emit_experience_record")
        return False


# EPISODE_RECORD producer — the durable-twin
# clone of emit_experience_record. Targeted dst="cognitive_worker", non-blocking,
# per-event-type min-interval coalescing, drop-safe.
EPISODE_RECORD_MIN_INTERVAL_S = 2.0
_episode_record_last_emit: dict = {}


def emit_episode_record(
    sender, src: str, event_type: str, description: str = "",
    metric: float = 0.0, epoch_id: int = 0,
    min_interval_s: Optional[float] = None, coalesce_key: Optional[str] = None,
    significance: Optional[float] = None, felt_impact: Optional[float] = None,
    person_id: str = "",
) -> bool:
    """Emit a targeted EPISODE_RECORD frame — Record stage of the ACT-R Episodic faculty. Producers pass the SEMANTIC
    content they own (event_type / description / metric); cognitive_worker enriches (felt-state + hormones),
    scores emergent significance from `metric`, and records.
    """
    now = time.time()
    iv = (EPISODE_RECORD_MIN_INTERVAL_S
          if min_interval_s is None else min_interval_s)
    if not str(event_type):
        return False
    key = str(coalesce_key) if coalesce_key else str(event_type)
    if now - _episode_record_last_emit.get(key, 0.0) < iv:
        return False  # coalesced — bus hygiene
    msg = {
        "type": EPISODE_RECORD,
        "src": src,
        "dst": "cognitive_worker",
        "ts": now,
        "rid": None,
        "payload": {
            "event_type": str(event_type),
            "description": str(description)[:500],
            "metric": float(metric),
            "epoch_id": int(epoch_id or 0),
            "ts": now,
            "significance": (float(significance)
                             if significance is not None else None),
            "felt_impact": (float(felt_impact)
                            if felt_impact is not None else None),
            "person_id": str(person_id) if person_id else "",
        },
    }
    try:
        if hasattr(sender, "put_nowait"):
            sender.put_nowait(msg)
        elif hasattr(sender, "publish"):
            sender.publish(msg)
        else:
            return False
        _episode_record_last_emit[key] = now
        return True
    except Exception as e:
        swallow_warn("[emit_episode_record] failed", e,
                     key="bus.emit_episode_record")
        return False


WORD_LEARNED = "WORD_LEARNED"
WORD_LEARNED_MIN_INTERVAL_S = 2.0
_word_learned_last_emit: dict = {}

TURN_CONTEXT = "TURN_CONTEXT"
TURN_CONTEXT_MIN_INTERVAL_S = 1.0
_turn_context_last_emit: dict = {}


def emit_turn_context(
    sender, src: str, user_id: str, goal_class: str = "",
    is_maker: bool = False, min_interval_s: Optional[float] = None,
) -> bool:
    """Emit a targeted TURN_CONTEXT frame (conversation_context WM leg). TARGETED dst="cognitive_worker", non-
    blocking, per-interlocutor min-interval coalescing (keyed by user_id), drop-safe. Returns True if emitted,
    False if coalesced/dropped. Empty user_id ⇒ no-op (anonymous turns carry no interlocutor).
    """
    uid = str(user_id or "").strip()
    if not uid or uid == "anonymous":
        return False
    now = time.time()
    iv = (TURN_CONTEXT_MIN_INTERVAL_S
          if min_interval_s is None else min_interval_s)
    if now - _turn_context_last_emit.get(uid, 0.0) < iv:
        return False  # coalesced — bus hygiene
    msg = {
        "type": TURN_CONTEXT,
        "src": src,
        "dst": "cognitive_worker",
        "ts": now,
        "rid": None,
        "payload": {
            "user_id": uid,
            "goal_class": str(goal_class or ""),
            "is_maker": bool(is_maker),
            "ts": now,
        },
    }
    try:
        if hasattr(sender, "put_nowait"):
            sender.put_nowait(msg)
        elif hasattr(sender, "publish"):
            sender.publish(msg)
        else:
            return False
        _turn_context_last_emit[uid] = now
        return True
    except Exception as e:
        swallow_warn("[emit_turn_context] failed", e, key="bus.emit_turn_context")
        return False


def emit_word_learned(
    sender, src: str, word: str, confidence: float,
    min_interval_s: Optional[float] = None,
) -> bool:
    """Emit a targeted WORD_LEARNED frame ( Tier 2). Coalesced per-word (a re-grounding of the same word inside the
    interval is dropped — bus hygiene), TARGETED dst="cognitive_worker", non-blocking, drop-safe. Returns True if
    emitted, False if coalesced/dropped. cognitive_worker fills the epoch from its own consciousness on receipt.
    """
    now = time.time()
    iv = (WORD_LEARNED_MIN_INTERVAL_S
          if min_interval_s is None else min_interval_s)
    if not str(word):
        return False
    if now - _word_learned_last_emit.get(str(word), 0.0) < iv:
        return False
    msg = {
        "type": WORD_LEARNED,
        "src": src,
        "dst": "cognitive_worker",
        "ts": now,
        "rid": None,
        "payload": {
            "word": str(word)[:80],
            "confidence": float(confidence),
            "ts": now,
        },
    }
    try:
        if hasattr(sender, "put_nowait"):
            sender.put_nowait(msg)
        elif hasattr(sender, "publish"):
            sender.publish(msg)
        else:
            return False
        _word_learned_last_emit[str(word)] = now
        return True
    except Exception as e:
        swallow_warn("[emit_word_learned] failed", e,
                     key="bus.emit_word_learned")
        return False



# Per-(module_name, error_code) rate-gate state.
_module_error_rate_lock = _threading.Lock()
_module_error_last_window_ts: dict[tuple, float] = {}  # (module_name, error_code) → window start
_module_error_window_count: dict[tuple, int] = {}      # (module_name, error_code) → count in window
_module_error_flood_last_emit: dict[tuple, float] = {} # (module_name, error_code) → last MODULE_ERROR_FLOOD ts
MODULE_ERROR_RATE_WINDOW_S: float = 1.0
MODULE_ERROR_RATE_LIMIT_PER_WINDOW: int = 100  # 100/s sustained; excess dropped
MODULE_ERROR_FLOOD_NOTIFY_MIN_INTERVAL_S: float = 5.0  # don't spam flood notifications


def publish_module_error(sender, error) -> bool:
    """Publish a ModuleError envelope on the MODULE_ERROR topic."""
    # Import here to avoid a hard import cycle (errors.py is leaf; bus.py is core).
    from .errors import ModuleError as _ME

    if not isinstance(error, _ME):
        # Defensive: refuse to publish anything that isn't a ModuleError.
        # This guards against the common "I called publish_module_error
        # with a raw dict" mistake.
        return False

    now = time.time()
    key = (error.module_name, error.error_code)

    # 1. Rate gate (per-(module, error_code) sliding 1s window).
    with _module_error_rate_lock:
        window_start = _module_error_last_window_ts.get(key, 0.0)
        if now - window_start >= MODULE_ERROR_RATE_WINDOW_S:
            # Window rolled — reset.
            _module_error_last_window_ts[key] = now
            _module_error_window_count[key] = 0
            window_start = now
        _module_error_window_count[key] = _module_error_window_count.get(key, 0) + 1
        over_limit = _module_error_window_count[key] > MODULE_ERROR_RATE_LIMIT_PER_WINDOW
        last_flood_ts = _module_error_flood_last_emit.get(key, 0.0)
        should_notify_flood = (
            over_limit
            and (now - last_flood_ts) >= MODULE_ERROR_FLOOD_NOTIFY_MIN_INTERVAL_S
        )
        if should_notify_flood:
            _module_error_flood_last_emit[key] = now

    # 2. Optional flood notification (one per debounce window).
    if should_notify_flood:
        flood_msg = {
            "type": MODULE_ERROR_FLOOD,
            "src": error.module_name,
            "dst": "all",
            "ts": now,
            "rid": None,
            "payload": {
                "module_name": error.module_name,
                "error_code": error.error_code,
                "count_in_window": int(_module_error_window_count[key]),
                "window_s": float(MODULE_ERROR_RATE_WINDOW_S),
                "limit_per_window": int(MODULE_ERROR_RATE_LIMIT_PER_WINDOW),
            },
        }
        try:
            if hasattr(sender, "put_nowait"):
                sender.put_nowait(flood_msg)
            elif hasattr(sender, "publish"):
                sender.publish(flood_msg)
        except Exception as e:
            swallow_warn("[publish_module_error] flood-notify drop", e,
                         key="bus.publish_module_error_flood")

    # 3. Drop the envelope if over limit.
    if over_limit:
        return False

    # 4. Publish the envelope on MODULE_ERROR (P1, dst="all", non-blocking).
    msg = {
        "type": MODULE_ERROR,
        "src": error.module_name,
        "dst": "all",
        "ts": error.ts,
        "rid": error.correlation_id,
        "payload": error.as_wire_dict(),
    }
    try:
        if hasattr(sender, "put_nowait"):
            sender.put_nowait(msg)
        elif hasattr(sender, "publish"):
            sender.publish(msg)
        else:
            return False
        return True
    except Exception as e:
        swallow_warn("[publish_module_error] send failed", e,
                     key="bus.publish_module_error")
        return False



_drop_window_start: float = 0.0
_drop_counts: dict[tuple, int] = {}  # (src, dst, msg_type) -> count
_drop_total_since_boot: int = 0
_drop_lock = _threading.Lock()
_DROP_WINDOW_SECONDS = 60.0


def record_send_drop(src: str, dst: str, msg_type: str) -> None:
    """Record a dropped send_queue.put failure. Logs aggregated summary once per minute, not per-drop. Thread-safe
    (lock held briefly).
    """
    global _drop_window_start, _drop_total_since_boot
    now = time.time()
    with _drop_lock:
        if _drop_window_start == 0.0:
            _drop_window_start = now

        key = (src, dst, msg_type)
        _drop_counts[key] = _drop_counts.get(key, 0) + 1
        _drop_total_since_boot += 1

        if now - _drop_window_start >= _DROP_WINDOW_SECONDS:
            # Flush + reset
            total = sum(_drop_counts.values())
            n_pairs = len(_drop_counts)
            top5 = sorted(_drop_counts.items(), key=lambda kv: -kv[1])[:5]
            pairs_str = ", ".join(
                f"{k[0]}→{k[1]}:{k[2]}={v}" for k, v in top5
            )
            logger.info(
                "[DropAggregator] %ds window: %d drops across %d pairs. "
                "Top: %s | total since boot: %d",
                int(_DROP_WINDOW_SECONDS), total, n_pairs,
                pairs_str, _drop_total_since_boot,
            )
            _drop_counts.clear()
            _drop_window_start = now


def get_drop_stats() -> dict:
    """Return current drop aggregator state for diagnostics / /v4/bus-health."""
    with _drop_lock:
        return {
            "total_since_boot": _drop_total_since_boot,
            "current_window_drops": sum(_drop_counts.values()),
            "current_window_pairs": len(_drop_counts),
            "window_started_at": _drop_window_start,
        }


# Backup / save lifecycle
BACKUP_TRIGGER_MANUAL = "BACKUP_TRIGGER_MANUAL"
# Operator clear of the backup HALT via /v6/admin/backup/clear-halt
# — lifts the halt + (re)arms the force-baseline token so the next ship rebases to a
# clean baseline. Payload: {"force_baseline": bool, "trigger_now": bool}.
BACKUP_CLEAR_HALT = "BACKUP_CLEAR_HALT"

# Bus protocol — supervision transfer
BUS_HANDOFF_ACK = "BUS_HANDOFF_ACK"

ENGRAM_FELT_CANDIDATE = "ENGRAM_FELT_CANDIDATE"

# CGN protocol
CGN_CONCEPT_GROUNDED  = "CGN_CONCEPT_GROUNDED"
CGN_CROSS_INSIGHT     = "CGN_CROSS_INSIGHT"
CGN_DREAM_CONSOLIDATE = "CGN_DREAM_CONSOLIDATE"
CGN_HAOV_VERIFY_REQ   = "CGN_HAOV_VERIFY_REQ"
CGN_HAOV_VERIFY_RSP   = "CGN_HAOV_VERIFY_RSP"
CGN_HAOV_RULE_APPLIED = "CGN_HAOV_RULE_APPLIED"  # consumer → cgn_worker: a verified haov rule was APPLIED to an action (C2/C3); increments source tracker's used_for_action (closes learning→behaviour)
CGN_INFERENCE_REQ     = "CGN_INFERENCE_REQ"
CGN_KNOWLEDGE_REQ     = "CGN_KNOWLEDGE_REQ"
CGN_KNOWLEDGE_RESP    = "CGN_KNOWLEDGE_RESP"
CGN_KNOWLEDGE_USAGE   = "CGN_KNOWLEDGE_USAGE"
CGN_SOCIAL_TRANSITION = "CGN_SOCIAL_TRANSITION"
CGN_WEIGHTS_MAJOR     = "CGN_WEIGHTS_MAJOR"

# Experience playground
EXPERIENCE_STIMULUS = "EXPERIENCE_STIMULUS"

# GREAT pulse / kin
GREAT_KIN_PULSE = "GREAT_KIN_PULSE"

# Knowledge graph queries
KNOWLEDGE_CONCEPTS_FOR_PERSON = "KNOWLEDGE_CONCEPTS_FOR_PERSON"
KNOWLEDGE_QUERY_CONCEPT       = "KNOWLEDGE_QUERY_CONCEPT"
KNOWLEDGE_SEARCH              = "KNOWLEDGE_SEARCH"

# LLM teacher request/response
LLM_TEACHER_REQUEST  = "LLM_TEACHER_REQUEST"
LLM_TEACHER_RESPONSE = "LLM_TEACHER_RESPONSE"

LLM_DISTILL_REQUEST  = "LLM_DISTILL_REQUEST"
LLM_DISTILL_RESPONSE = "LLM_DISTILL_RESPONSE"
LLM_SCORE_REQUEST    = "LLM_SCORE_REQUEST"
LLM_SCORE_RESPONSE   = "LLM_SCORE_RESPONSE"

# Maker dialogue + narration + proposals
MAKER_DIALOGUE_COMPLETE = "MAKER_DIALOGUE_COMPLETE"
MAKER_NARRATION_REQUEST = "MAKER_NARRATION_REQUEST"
MAKER_NARRATION_RESULT  = "MAKER_NARRATION_RESULT"
MAKER_PROPOSAL_CREATED  = "MAKER_PROPOSAL_CREATED"
MAKER_RESPONSE_RECEIVED = "MAKER_RESPONSE_RECEIVED"

# Meditation lifecycle
MEDITATION_COMPLETE        = "MEDITATION_COMPLETE"
MEDITATION_FORCE_END       = "MEDITATION_FORCE_END"      # NEW — dashboard → meditation worker, Maker manual abort
MEDITATION_HEALTH_ALERT    = "MEDITATION_HEALTH_ALERT"
MEDITATION_INTERRUPTED     = "MEDITATION_INTERRUPTED"    # NEW — meditation worker → all, abnormal termination
MEDITATION_PHASE_CHANGED   = "MEDITATION_PHASE_CHANGED"  # NEW — meditation worker → all, phase state-machine transition
MEDITATION_RECOVERY_TIER_1 = "MEDITATION_RECOVERY_TIER_1"
MEDITATION_RECOVERY_TIER_2 = "MEDITATION_RECOVERY_TIER_2"
MEDITATION_REQUEST         = "MEDITATION_REQUEST"

# Memory ops
MEMORY_ADD                 = "MEMORY_ADD"
MEMORY_INGEST_COMPLETED    = "MEMORY_INGEST_COMPLETED"           # memory worker → all (broadcast, completion ack for INGEST_REQUEST; carries node_id + weight + effective_weight, filtered by request_id)
MEMORY_INGEST_REQUEST      = "MEMORY_INGEST_REQUEST"             # producers → memory worker (one-way, no RPC; replaces work-RPC `add` action)
MEMORY_MEMPOOL_ADD         = "MEMORY_MEMPOOL_ADD"                # chat → memory worker (one-way, no RPC)
MEMORY_REINFORCE_NODE      = "MEMORY_REINFORCE_NODE"            # EEL-A2 confirm/dispute → reinforce mempool node (one-way)
MEMORY_TICK_CONFIRMATION   = "MEMORY_TICK_CONFIRMATION"         # EEL-A2 neutral → tick a pending node's confirmation window (one-way)
MEMORY_RECALL_PERTURBATION = "MEMORY_RECALL_PERTURBATION"

# Meta-reasoning rewards + signals
META_DIVERSITY_PRESSURE = "META_DIVERSITY_PRESSURE"
META_EUREKA             = "META_EUREKA"
META_EVENT_REWARD       = "META_EVENT_REWARD"
META_INTROSPECT_REQUEST = "META_INTROSPECT_REQUEST"
META_LANGUAGE_REQUEST   = "META_LANGUAGE_REQUEST"
META_LANGUAGE_RESULT    = "META_LANGUAGE_RESULT"
META_LANGUAGE_REWARD    = "META_LANGUAGE_REWARD"
META_OUTER_REWARD       = "META_OUTER_REWARD"
META_PATTERN_EMERGED    = "META_PATTERN_EMERGED"
META_PERSONA_REWARD     = "META_PERSONA_REWARD"
META_STRATEGY_DRIFT     = "META_STRATEGY_DRIFT"

# Outer trinity ready
OUTER_TRINITY_READY = "OUTER_TRINITY_READY"

# Output verifier
OUTPUT_VERIFIER_READY = "OUTPUT_VERIFIER_READY"
OUTPUT_VERIFIER_STATS = "OUTPUT_VERIFIER_STATS"

# Query / response infra
QUERY_RESPONSE = "QUERY_RESPONSE"

# Reflex worker ready
REFLEX_READY = "REFLEX_READY"

# Python L2 worker boot signals — peers know the slot writers are
# live (sibling triad with REFLEX_READY pattern).
HORMONAL_READY = "HORMONAL_READY"
NEUROMOD_READY = "NEUROMOD_READY"
NS_READY = "NS_READY"

# Save lifecycle
SAVE_DONE = "SAVE_DONE"
SAVE_NOW  = "SAVE_NOW"

# Search pipeline
SEARCH_PIPELINE_BUDGET_RESET = "SEARCH_PIPELINE_BUDGET_RESET"

# Self-exploration / self-prediction
SELF_EXPLORE_TRIGGER     = "SELF_EXPLORE_TRIGGER"
SELF_PREDICTION_VERIFIED = "SELF_PREDICTION_VERIFIED"

# Silent-swallow report
SILENT_SWALLOW_REPORT = "SILENT_SWALLOW_REPORT"

# Social perception
SOCIAL_PERCEPTION = "SOCIAL_PERCEPTION"

# System upgrade thoughts
SYSTEM_UPGRADE_THOUGHT = "SYSTEM_UPGRADE_THOUGHT"

# TimeChain contracts
CONTRACT_APPROVE   = "CONTRACT_APPROVE"
CONTRACT_DEPLOY    = "CONTRACT_DEPLOY"
CONTRACT_LIST      = "CONTRACT_LIST"
CONTRACT_LIST_RESP = "CONTRACT_LIST_RESP"
CONTRACT_PROPOSE   = "CONTRACT_PROPOSE"
CONTRACT_REJECTED  = "CONTRACT_REJECTED"
CONTRACT_STATUS    = "CONTRACT_STATUS"
CONTRACT_VETO      = "CONTRACT_VETO"

# TimeChain operations
TIMECHAIN_AGGREGATE  = "TIMECHAIN_AGGREGATE"
TIMECHAIN_CHECK      = "TIMECHAIN_CHECK"
TIMECHAIN_CHECKPOINT = "TIMECHAIN_CHECKPOINT"
TIMECHAIN_COMMIT     = "TIMECHAIN_COMMIT"
TIMECHAIN_COMMITTED  = "TIMECHAIN_COMMITTED"
TIMECHAIN_SEALED     = "TIMECHAIN_SEALED"
TIMECHAIN_COMPARE    = "TIMECHAIN_COMPARE"
TIMECHAIN_QUERY      = "TIMECHAIN_QUERY"
TIMECHAIN_QUERY_RESP = "TIMECHAIN_QUERY_RESP"
TIMECHAIN_RECALL     = "TIMECHAIN_RECALL"
TIMECHAIN_REJECTED   = "TIMECHAIN_REJECTED"
TIMECHAIN_STATUS     = "TIMECHAIN_STATUS"

# Warning monitor pulses
WARNING_PULSE = "WARNING_PULSE"

# X / social_x dispatch
X_FORCE_POST    = "X_FORCE_POST"
X_POST_DISPATCH = "X_POST_DISPATCH"

KIN_SIGNAL                       = "KIN_SIGNAL"                        # spirit/cognitive → social
SOCIAL_RECEIVED                  = "SOCIAL_RECEIVED"                   # social → all (DM/mention)
SOCIAL_CATALYST                  = "SOCIAL_CATALYST"                   # producers → social
# Publishers (post-success notification + community state changes):
X_POST_PUBLISHED                 = "X_POST_PUBLISHED"                  # social → all (engagement reaper, KIN_RESONANCE coord, Observatory)
SOCIAL_GRAPH_UPDATE              = "SOCIAL_GRAPH_UPDATE"               # social → all (community_registry change)
SOCIAL_GRAPH_READY               = "SOCIAL_GRAPH_READY"                # social_graph → all (boot signal)
SOCIAL_GRAPH_STATS_UPDATED       = "SOCIAL_GRAPH_STATS_UPDATED"        # social_graph → all (5s coalesced; bulk via SHM)
SOCIAL_INTERACTION_RECORDED      = "SOCIAL_INTERACTION_RECORDED"       # social_graph → all (per record_interaction write)
SOCIAL_DONATION_RECORDED         = "SOCIAL_DONATION_RECORDED"          # social_graph → all (per record_donation write)
SOCIAL_INSPIRATION_RECORDED      = "SOCIAL_INSPIRATION_RECORDED"       # social_graph → all (per record_inspiration write)

METABOLIC_TIER_CHANGED           = "METABOLIC_TIER_CHANGED"            # metabolism → all (on tier transition)
GATE_DECISION_RECORDED           = "GATE_DECISION_RECORDED"            # metabolism → all (per evaluate_gate)
METABOLIC_STATS_UPDATED          = "METABOLIC_STATS_UPDATED"           # metabolism → all (1Hz; bulk via SHM)

LIFE_FORCE_UPDATED               = "LIFE_FORCE_UPDATED"                # life_force_worker → all (1Hz; bulk via life_force_state.bin SHM slot)
FATIGUE_LEVEL_CRITICAL           = "FATIGUE_LEVEL_CRITICAL"            # life_force_worker → all (single-shot on drain≥0.7 upward, edge-debounced)

# Per-Titan polling broadcasts (canonical poller → fleet consumers, chunks 9N-9O):
MENTION_RECEIVED                 = "MENTION_RECEIVED"                  # canonical poller → other social_workers
FELT_EXPERIENCE_CAPTURED         = "FELT_EXPERIENCE_CAPTURED"          # canonical poller → other social_workers
ENGAGEMENT_SNAPSHOT_TAKEN        = "ENGAGEMENT_SNAPSHOT_TAKEN"         # canonical poller → other social_workers
KNOWLEDGE_REUSE_HIT              = "KNOWLEDGE_REUSE_HIT"               # agno knowledge-cache reuse → synthesis chain_reuse (Affective)

HEALTH_CHECK_RESULT              = "HEALTH_CHECK_RESULT"               # health_monitor → all (per (plugin, layer) per pass; P2 coalesce-by-(plugin,layer))
HEAL_REQUEST                     = "HEAL_REQUEST"                      # health_monitor → <owning_worker> (P2 targeted; correlation_id; 60s reply timeout)
HEAL_RESULT                      = "HEAL_RESULT"                       # <owning_worker> → health_monitor (P2 targeted; reply with success/reason)
HEALTH_HEAL_ATTEMPT              = "HEALTH_HEAL_ATTEMPT"               # health_monitor → all (P2 broadcast; emitted AFTER HEAL_RESULT or timeout)
HEALTH_HEAL_FAILED               = "HEALTH_HEAL_FAILED"                # health_monitor → all (P1 broadcast; daily-cap exhaustion or 3 consecutive failures; triggers Maker alert)

