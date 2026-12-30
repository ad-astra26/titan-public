"""_phase_c_constants.py — AUTO-GENERATED"""
from __future__ import annotations
from typing import Final

SPEC_VERSION: Final[str] = "1.12.3"
SPEC_SOURCE_SHA256: Final[str] = "0be1e7403375b2216996b5057ef599f2c714a23ec56a18b257db44000c936909"


# ── KERNEL ────────────────────────────────────────────────────────────────
# titan-kernel-rs internals (boot, snapshot, signal handling, persistence)

# Total budget for kernel boot to steady state
KERNEL_BOOT_TIMEOUT_S: Final[float] = 30.0
# Kernel SIGTERM→SIGKILL grace window
KERNEL_SHUTDOWN_GRACE_S: Final[float] = 10.0
# Window the kernel keeps the bus broker ALIVE while the Python L2/L3 peers (titan_hcl orchestrator + titan_hcl_api) drain their 40-module save sequence on shutdown. Longer than KERNEL_SHUTDOWN_GRACE_S (which bounds the fast L0/L1 children) because the orchestrated drain is sequential; bounded BELOW the systemd TimeoutStopSec SIGKILL backstop. Ordering: TimeoutStopSec > KERNEL_PYTHON_DRAIN_GRACE_S > KERNEL_SHUTDOWN_GRACE_S.
KERNEL_PYTHON_DRAIN_GRACE_S: Final[float] = 60.0
# L0 persistence atomic-snapshot cadence
KERNEL_SNAPSHOT_INTERVAL_S: Final[float] = 1.0
# Circadian clock tick cadence (1 Hz logical)
KERNEL_CIRCADIAN_TICK_INTERVAL_S: Final[float] = 1.0
# Circadian clock full-cycle period (24h)
KERNEL_CIRCADIAN_PERIOD_S: Final[float] = 86400.0
# Pi-heartbeat tick cadence (~3 Hz target) — drives KERNEL_EPOCH_TICK publish
KERNEL_PI_HEARTBEAT_INTERVAL_S: Final[float] = 0.333333333


# ── TRINITY_SUBSTRATE ─────────────────────────────────────────────────────
# titan-trinity-rs internals (Schumann generators, fast bus, topology)

# Single-linkage clustering distance threshold for body-part observable vectors
TOPOLOGY_CLUSTER_THRESHOLD: Final[float] = 0.3
# Rolling window length for topology curvature computation (delta-volume across history)
TOPOLOGY_VOLUME_HISTORY_SIZE: Final[int] = 20
# topology_30d.bin payload size: 30 × float32 LE = 120 bytes (header excluded)
TOPOLOGY_30D_PAYLOAD_BYTES: Final[int] = 120
# Conservative grounding force magnitude — daemons multiply nudge by this per body cycle (invariants)
GROUND_UP_DEFAULT_STRENGTH: Final[float] = 0.1
# Damping factor preventing nudge oscillation overshoot (smoothing of prev_nudge with raw signal)
GROUND_UP_DEFAULT_DAMPING: Final[float] = 0.95
# Per-tick safety clamp on absolute nudge magnitude per dimension — prevents runaway grounding
GROUND_UP_MAX_NUDGE: Final[float] = 0.05
# Number of spirit Schumann ticks per substrate body cycle (= SCHUMANN_SPIRIT_HZ / SCHUMANN_BODY_HZ ratio)
SUBSTRATE_BODY_CYCLE_SCHUMANN_TICKS: Final[int] = 9
# Substrate body cycle period (1.0 / SCHUMANN_BODY_HZ × 9 / 9 = 1/7.83 × 9 ≈ 1.149425287 s; exposes derived value for telemetry)
SUBSTRATE_BODY_CYCLE_S: Final[float] = 1.149425287
# chi_state.bin field count (total, spirit, mind, body, coherence, urgency)
CHI_STATE_FIELD_COUNT: Final[int] = 6
# chi_state.bin payload size: 6 × float32 LE = 24 bytes (header excluded)
CHI_STATE_PAYLOAD_BYTES: Final[int] = 24


# ── UNIFIED_SPIRIT ────────────────────────────────────────────────────────
# titan-unified-spirit-rs internals (162D SELF assembly, filter_down origination)

# Lower clamp for FILTER_DOWN V5 multipliers applied by daemons (Preamble LOCKED)
FILTER_DOWN_MULTIPLIER_FLOOR: Final[float] = 0.3
# Upper clamp for FILTER_DOWN V5 multipliers (Preamble LOCKED)
FILTER_DOWN_MULTIPLIER_CEIL: Final[float] = 3.0
# Gentle-filter multiplier applied to spirit content multipliers — 'Spirit modulates slowly' (Preamble)
FILTER_DOWN_SPIRIT_STRENGTH_MULT: Final[float] = 0.3
# Until reached, V5 publishes all-1.0 multipliers (no modulation); network needs ~2000 epochs of TD(0) training before producing meaningful gradients
FILTER_DOWN_COLD_START_FLOOR_EPOCHS: Final[int] = 2000
# Lower clamp for filter_down multipliers (UNIFIED_SPIRIT_FILTER_DOWN + INNER_SPIRIT_FILTER_DOWN + OUTER_SPIRIT_FILTER_DOWN payloads); applied at consume site per + filter_down.py:464-498
UNIFIED_SPIRIT_MULTIPLIER_FLOOR: Final[float] = 0.3
# Upper clamp for filter_down multipliers
UNIFIED_SPIRIT_MULTIPLIER_CEIL: Final[float] = 3.0
# TrinityValueNet input dim — 130D felt + 30D topology + 2D journey
FILTER_DOWN_INPUT_DIM: Final[int] = 162
# TrinityValueNet hidden layer 1 width
FILTER_DOWN_HIDDEN_1: Final[int] = 128
# TrinityValueNet hidden layer 2 width
FILTER_DOWN_HIDDEN_2: Final[int] = 64
# Multiplier output dim — 5+15+40+5+15+40 (observer 10 dims masked)
FILTER_DOWN_OUTPUT_DIM: Final[int] = 120
# TD(0) learning rate
FILTER_DOWN_LR: Final[float] = 0.001
# TD(0) discount factor — target = r + GAMMA × V(s')
FILTER_DOWN_GAMMA: Final[float] = 0.95
# TD(0) mini-batch size
FILTER_DOWN_BATCH_SIZE: Final[int] = 16
# TransitionBuffer ring capacity
FILTER_DOWN_BUFFER_MAX: Final[int] = 2000
# Minimum transitions buffered before training begins
FILTER_DOWN_MIN_TRANSITIONS: Final[int] = 32
# Train every N new transitions
FILTER_DOWN_TRAIN_EVERY_N: Final[int] = 5
# Rolling-window size (epochs) for SPIRIT velocity computation
UNIFIED_SPIRIT_VELOCITY_WINDOW: Final[int] = 10
# Velocity below this = SPIRIT IS_STALE (not growing enough)
UNIFIED_SPIRIT_STALE_THRESHOLD: Final[float] = 0.8
# Base FOCUS cascade multiplier when SPIRIT IS_STALE; escalates by 0.2 × consecutive_stale, capped at 3.0
UNIFIED_SPIRIT_STALE_FOCUS_MULTIPLIER: Final[float] = 1.5
# Max GreatEpoch records held in-memory before rotation to archive file (Rust port — Python had no cap)
UNIFIED_SPIRIT_EPOCHS_HISTORY_CAP: Final[int] = 4096
# Max phase difference for resonance (π/6 = 30°) — Proof of Harmony
RESONANCE_PHASE_THRESHOLD_RAD: Final[float] = 0.5235987755982988
# Consecutive resonant cycles required for BIG PULSE per pair
RESONANCE_CYCLES_REQUIRED: Final[int] = 3
# Max time between counterpart sphere pulses for resonance candidacy
RESONANCE_PULSE_WINDOW_S: Final[float] = 120.0
# Body publish rate ≈ Schumann/9 — unified-spirit body_cycle_loop tick interval
BODY_CYCLE_INTERVAL_MS: Final[int] = 1150
# Min interval between consecutive body_cycle_loop ticks (debounce TRINITY_SUBSTRATE_TOPOLOGY_UPDATED early-wakes)
BODY_CYCLE_DEBOUNCE_MS: Final[int] = 200


# ── DAEMON ────────────────────────────────────────────────────────────────
# Shared trinity-daemon library + per-daemon overrides

# Trinity daemon SIGTERM→SIGKILL grace
DAEMON_SHUTDOWN_GRACE_S: Final[float] = 3.0


# ── SUPERVISION ───────────────────────────────────────────────────────────
# OTP-style supervision contract: max_restarts, intensity_window, backoff, dependency-aware respawn, escalation handshake

STOP_ALL_DRAIN_BUDGET_S: Final[float] = 45.0
# Single shared window after SAVE_NOW is broadcast to every module, before SIGTERM goes out. One window for the whole fleet, not one per module — a module that does not implement the SAVE_NOW handshake can no longer consume the entire drain budget by timing out.
STOP_ALL_SAVE_WINDOW_S: Final[float] = 8.0
# Max restarts per intensity window before escalation handshake fires
SUPERVISION_MAX_RESTARTS: Final[int] = 5
# Rolling window for restart counting (OTP standard 60s, NOT today's Python 600s)
SUPERVISION_INTENSITY_WINDOW_S: Final[float] = 60.0
# Initial backoff before first restart attempt (OTP ladder 100→200→400→800ms)
SUPERVISION_RESTART_BACKOFF_INITIAL_MS: Final[int] = 100
# Backoff ceiling
SUPERVISION_RESTART_BACKOFF_MAX_S: Final[float] = 2.0
# ± jitter on restart backoff to prevent thundering herd
SUPERVISION_RESTART_JITTER_PCT: Final[int] = 25
# Stable uptime threshold to reset restart counter
SUPERVISION_SUSTAINED_UPTIME_RESET_S: Final[float] = 300.0
# Max wait for kernel ESCALATION_RESPONSE before defaulting to terminate
SUPERVISION_ESCALATION_TIMEOUT_S: Final[float] = 10.0
# Max wait for the NEW api to reach state=RUNNING (SHM) before rollback during a kernel zero-downtime api reload
API_RELOAD_HEALTH_TIMEOUT_S: Final[float] = 30.0
# Max graceful-drain for the OLD api uvicorn after SIGTERM before SIGKILL during a kernel zero-downtime api reload
API_RELOAD_DRAIN_TIMEOUT_S: Final[float] = 10.0
# How often to recheck blocked dependencies in respawn_blocked state
SUPERVISION_DEPENDENCY_RECHECK_INTERVAL_S: Final[float] = 10.0
# Time blocked-respawn waits before escalating to kernel for halt decision
SUPERVISION_DEPENDENCY_BLOCKED_TIMEOUT_S: Final[float] = 300.0
# HTTP/RPC probe timeout for external_service dependency check
SUPERVISION_DEPENDENCY_PROBE_TIMEOUT_S: Final[float] = 5.0
SUPERVISION_DEPENDENCY_ACTIVATION_TIMEOUT_S: Final[float] = 90.0
# Single supervision log file (kernel writes; arch_map reads)
SUPERVISION_LOG_PATH: Final[str] = "data/supervision.jsonl"
# Max size before rotation (100 MB)
SUPERVISION_LOG_MAX_BYTES: Final[int] = 104857600
# Archive files to keep (.1 ... .10)
SUPERVISION_LOG_ARCHIVE_COUNT: Final[int] = 10
# Grace period before EMPTY classification fires (module alive but unpopulated)
SUPERVISION_EMPTY_GRACE_S: Final[float] = 60.0


# ── SYNTHESIS ─────────────────────────────────────────────────────────────
# Synthesis engine writer-queue discipline: op classes (READ/WRITE/BULK), queue bound, admission watermark, per-class deadlines, anti-starvation promotion

SYNTHESIS_WRITER_QUEUE_MAX: Final[int] = 256
# Depth above which BULK-class ops (periodic, deferrable: export snapshot, batch recompute) are refused admission. Bulk work is periodic by nature, so dropping one cycle is safe and self-correcting; letting it queue behind itself is what starves interactive work. Must stay well below SYNTHESIS_WRITER_QUEUE_MAX so bulk never consumes the headroom that READ/WRITE ops need.
SYNTHESIS_WRITER_BULK_WATERMARK: Final[int] = 32
# Deadline for a READ-class submit_sync. On expiry the op is ABANDONED: the writer skips it when dequeued, so the caller's retry performs the work exactly once. Safe only because a READ mutates no handle - see SYNTHESIS_WRITER_WRITE_DEADLINE_S for why WRITE may never be treated this way.
SYNTHESIS_WRITER_READ_DEADLINE_S: Final[float] = 30.0
SYNTHESIS_WRITER_WRITE_DEADLINE_S: Final[float] = 30.0
SYNTHESIS_WRITER_BATCH_SLICE: Final[int] = 256
# Deadline a caller waits on a submit_batch future. Deliberately far longer than the per-op WRITE deadline: a batch legitimately runs minutes, so a timeout here means the writer is genuinely WEDGED, not 'still working'. Awaiting this future is the happens-before edge that requires (judge writes durably visible before the miner reads) - the same guarantee db_writer.flush() gives today.
SYNTHESIS_WRITER_BATCH_DEADLINE_S: Final[float] = 600.0
# Anti-starvation promotion window. BULK ops drain only when no interactive (READ/WRITE) op is pending; if that condition has not been met for this long, the next BULK op is promoted so strict priority cannot starve periodic maintenance indefinitely. Without it, a permanently busy interactive lane would silently disable export and batch recompute - the same class of invisible-stall defect as the fork GC that never once ran.
SYNTHESIS_WRITER_BULK_STARVATION_S: Final[float] = 60.0


# ── BUS ───────────────────────────────────────────────────────────────────
# Main bus broker behavior (rings, ping, slow-consumer, accept rate, reconnect backoff)

# Bus broker ping interval
BUS_PING_INTERVAL_S: Final[float] = 5.0
# Bus broker drops connection after this much silence (3 missed pings)
BUS_PING_TIMEOUT_S: Final[float] = 15.0
# Per-subscriber bounded ring buffer size
BUS_RING_CAPACITY_SLOTS: Final[int] = 1024
# P0 priority lane reserve (never dropped)
BUS_P0_RESERVE_SLOTS: Final[int] = 64
# Token-bucket accept() rate limit
BUS_ACCEPT_RATE_LIMIT_PER_S: Final[int] = 50
# Drop-rate threshold to fire BUS_SLOW_CONSUMER (5%)
BUS_SLOW_CONSUMER_DROP_RATE_RATIO: Final[float] = 0.05
# Throttle slow-consumer warnings
BUS_SLOW_CONSUMER_WARN_INTERVAL_S: Final[float] = 60.0
# Per-client outbound buffer depth at which a rate-limited WARN fires. NOT a cap — per P0 never-drop, frames stay queued; this is operator-visible backpressure signal surfaced via /v4/warning-monitor under key bus_client.<name>.
OUTBOUND_BUFFER_HIGH_WATER: Final[int] = 1000
# Per-client rate-limit on the high-water WARN — one log line per client per minute. Prevents sustained-backpressure log flood.
OUTBOUND_BUFFER_HIGH_WATER_WARN_INTERVAL_S: Final[float] = 60.0
# BusSocketClient writer thread defensive idle-poll interval. Writer wakes on _outbound_event signal OR every N seconds. Idle polling lets the writer recover if the event was somehow missed (defense-in-depth; signal is set on every enqueue + on every (re)connect).
OUTBOUND_WRITER_IDLE_POLL_S: Final[float] = 1.0
# Batch-send flush timeout (50ms)
BUS_SEND_FLUSH_TIMEOUT_S: Final[float] = 0.05
# Client reconnect initial backoff
BUS_RECONNECT_BACKOFF_INITIAL_MS: Final[int] = 100
# Client reconnect backoff ceiling
BUS_RECONNECT_BACKOFF_MAX_S: Final[float] = 2.0
# Default FastAPI subprocess listen port
BUS_API_HTTP_PORT_DEFAULT: Final[int] = 7777


# ── FASTBUS ───────────────────────────────────────────────────────────────
# Kernel↔Substrate lock-free shm ring buffer

# Lock-free SPSC shm ring buffer slot count
FASTBUS_RING_CAPACITY_SLOTS: Final[int] = 1024
# Per-slot byte size in fastbus ring
FASTBUS_SLOT_BYTES: Final[int] = 256
# Fast bus ring header layout: magic[8] + read_idx[8] + write_idx[8] + version[4] + mask[4] + reserved[32] = 64 bytes. AtomicU64 fields at 8-byte aligned offsets (read_idx@8, write_idx@16) for portable lock-free atomics.
FASTBUS_HEADER_BYTES: Final[int] = 64
# Ring header version field — bumped on layout changes; substrate refuses to attach if version > current
FASTBUS_RING_VERSION: Final[int] = 1
# 8-byte magic identifier at offset 0 of fastbus ring header — substrate verifies on attach (8 ASCII bytes; UTF-8 byte length must equal 8)
FASTBUS_MAGIC_BYTES: Final[bytes] = b"TITANFB1"


# ── FRAME ─────────────────────────────────────────────────────────────────
# Wire-format primitives (length-prefix, msgpack, HMAC challenge)

# uint32 little-endian frame length prefix
FRAME_LENGTH_PREFIX_BYTES: Final[int] = 4
# Max frame size (16 MB hard ceiling)
FRAME_MAX_FRAME_BYTES: Final[int] = 16777216
# Server's random nonce per connection (handshake)
FRAME_CHALLENGE_BYTES: Final[int] = 32
# HMAC-SHA256 output size
FRAME_AUTH_TAG_BYTES: Final[int] = 32


# ── AUTHKEY ───────────────────────────────────────────────────────────────
# HKDF-derived bus + RPC authkey (one per Titan, env-passed)

# 256-bit HMAC key size (HKDF-derived from Ed25519 identity)
AUTHKEY_BYTES: Final[int] = 32
# Version-bumpable HKDF salt (interpreted as UTF-8 bytes)
AUTHKEY_HKDF_SALT: Final[bytes] = b"titan-bus-v1"
AUTHKEY_HKDF_INFO: Final[bytes] = b"titan-bus"


# ── SHM ───────────────────────────────────────────────────────────────────
# Shared-memory triple-buffer slot wire format (universal header)

# Fixed slot header size: header_seq(8 atomic) + schema_version(4 constant) + payload_capacity(4 constant). Schema + capacity are set at Slot::create and never updated by writer.
SHM_HEADER_BYTES: Final[int] = 16
# Per-buffer metadata size: wall_ns(8) + payload_bytes(4) + buffer_crc32(4). One block per buffer — co-located with payload so the entire buffer state (metadata + payload + CRC) is published atomically by the header_seq Release-store.
SHM_BUFFER_META_BYTES: Final[int] = 16
# Triple-buffer count per slot — writer rotates 0→1→2, reader picks ready_idx; race-elimination requires N+1 buffers where N=max writer publishes during reader memcpy = 2
SHM_BUFFER_COUNT: Final[int] = 3
# Python struct format for fixed header (LE: u64 header_seq, u32 schema_version, u32 payload_capacity)
SHM_HEADER_STRUCT: Final[str] = "<QII"
# Python struct format for per-buffer metadata (LE: u64 wall_ns, u32 payload_bytes, u32 buffer_crc32)
SHM_BUFFER_META_STRUCT: Final[str] = "<QII"


# ── REGISTRY ──────────────────────────────────────────────────────────────
# Per-slot schema versions + registry lifecycle primitives

# unified_spirit_132d.bin slot schema version (Trinity 130D + Journey 2D intermediate before SELF assembly)
UNIFIED_SPIRIT_132D_SCHEMA_VERSION: Final[int] = 1
# Schema version for self_162d.bin slot (162D TITAN_SELF tensor)
SELF_162D_SCHEMA_VERSION: Final[int] = 1
# Schema version for inner_body_5d.bin slot
INNER_BODY_5D_SCHEMA_VERSION: Final[int] = 1
# Schema version for inner_mind_15d.bin slot
INNER_MIND_15D_SCHEMA_VERSION: Final[int] = 1
# Schema version for inner_spirit_45d.bin slot (Schumann × 9 = 70.47 Hz)
INNER_SPIRIT_45D_SCHEMA_VERSION: Final[int] = 1
# Schema version for outer_body_5d.bin slot
OUTER_BODY_5D_SCHEMA_VERSION: Final[int] = 1
# Schema version for outer_mind_15d.bin slot
OUTER_MIND_15D_SCHEMA_VERSION: Final[int] = 1
# Schema version for outer_spirit_45d.bin slot
OUTER_SPIRIT_45D_SCHEMA_VERSION: Final[int] = 1
# Schema version for topology_30d.bin slot ([0:10] outer_lower + [10:20] inner_lower + [20:30] whole)
TOPOLOGY_30D_SCHEMA_VERSION: Final[int] = 1
NEUROMOD_SCHEMA_VERSION: Final[int] = 2
# Number of neuromodulators in neuromod_state.bin (DA, 5HT, NE, ACh, Endorphin, GABA)
NEUROMOD_FIELD_COUNT: Final[int] = 6
# Per-modulator fields in neuromod_state.bin v2 layout (level, gain, phasic, tonic) — required by cognitive_worker for cross-process modulation reconstruction via compute_modulation_from_state().
NEUROMOD_FIELDS_PER_MOD: Final[int] = 4
# Total payload bytes for neuromod_state.bin v2 = NEUROMOD_FIELD_COUNT × NEUROMOD_FIELDS_PER_MOD × 4 (f32 LE) = 6 × 4 × 4 = 96 bytes
NEUROMOD_PAYLOAD_BYTES: Final[int] = 96
NEUROMOD_INPUTS_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload size for neuromod_inputs.bin. Typical payload ≈400-700 bytes (11 emergent inputs × ~20 bytes each + small DNA section).
NEUROMOD_INPUTS_MAX_BYTES: Final[int] = 4096
# Schema version for epoch_counter.bin slot
EPOCH_COUNTER_SCHEMA_VERSION: Final[int] = 1
# Schema version for sphere_clocks.bin slot (6 × 7 fields)
SPHERE_CLOCKS_SCHEMA_VERSION: Final[int] = 1
# Schema version for chi_state.bin slot
CHI_STATE_SCHEMA_VERSION: Final[int] = 1
# Schema version for titanvm_registers.bin slot (11 NS programs × 4 fields)
TITANVM_REGISTERS_SCHEMA_VERSION: Final[int] = 1
# Schema version for ns_program_urgencies_input.bin slot (11 × float32 = 44 bytes payload — cross-process bridge from cognitive_worker canonical NS evaluator to ns_worker titanvm_registers.bin urgency-column writer + NS_URGENCIES_UPDATE → emot_cgn ns_urgencies substrate cache). NS_PROGRAMS row order from emot_bundle_protocol.py. Closes the load-bearing wire-up gap from ns_worker L2 carve-out. Pattern mirrors NEUROMOD_INPUTS + LIFE_FORCE_INPUTS.
NS_PROGRAM_URGENCIES_INPUT_SCHEMA_VERSION: Final[int] = 1
# Schema version for trajectory_state.bin slot (2 × float32 = 8 bytes payload — curvature + density global meta-scalars from state_132d[130:132] per consciousness.py:46). cognitive_worker writes from coordinator's freshly-computed values per _run_consciousness_epoch (bypassing the broken consciousness.latest_epoch.state_vector snapshot pipe). Reader: emot_cgn_worker (substrate trajectory_2d key in bundle). Retires TRAJECTORY_UPDATE bus event (PART B).
TRAJECTORY_STATE_SCHEMA_VERSION: Final[int] = 1
# Schema version for cgn_beta_state.bin slot (8 × float32 = 32 bytes payload — per-consumer reward_ema in CGN_CONSUMERS order: language, social, knowledge, reasoning, coding, self_model, reasoning_strategy, meta from emot_bundle_protocol.py:172-175). cgn_worker writes from live cgn_consumer._reward_ema attribute (NOT the snapshot that defaults to 0.5). Reader: emot_cgn_worker (substrate cgn_beta_states key in bundle). Retires CGN_BETA_SNAPSHOT bus event.
CGN_BETA_STATE_SCHEMA_VERSION: Final[int] = 1
# Schema version for hormonal_state.bin slot (11 hormones × 4 fields × float32 = 176 bytes payload). Canonical hormone order matches NS_PROGRAMS in emot_bundle_protocol.py (REFLEX, FOCUS, INTUITION, IMPULSE, METABOLISM, CREATIVITY, CURIOSITY, EMPATHY, REFLECTION, INSPIRATION, VIGILANCE). Per-hormone fields: level, threshold, refractory, peak_level (read-mostly state surfaced from HormonalPressure class in titan_hcl/logic/hormonal_pressure.py).
HORMONAL_STATE_SCHEMA_VERSION: Final[int] = 1
# Schema version for identity.bin slot (kernel identity + per-boot nonce)
IDENTITY_SCHEMA_VERSION: Final[int] = 1
# Schema version for cgn_live_weights.bin slot (variable-size, ≤256 KB)
CGN_LIVE_WEIGHTS_SCHEMA_VERSION: Final[int] = 1
# Schema version for circadian.bin slot
CIRCADIAN_SCHEMA_VERSION: Final[int] = 1
# Schema version for pi_heartbeat.bin slot
PI_HEARTBEAT_SCHEMA_VERSION: Final[int] = 1
# Schema version for fastbus.bin lock-free shm ring
FASTBUS_SCHEMA_VERSION: Final[int] = 1
# Schema version for hormone_fires.bin slot — variable msgpack {hormone_name → fire_count} for 8 canonical hormones + ts. Owned by spirit_worker (titan_HCL). Closes spirit_proxy.get_trinity sync-RPC deadlock.
HORMONE_FIRES_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for hormone_fires.bin (8 hormones × small int + ts → ~150B typical, 1024B cap).
HORMONE_FIRES_MAX_BYTES: Final[int] = 1024
# Schema version for impulse_engine_state.bin slot — variable msgpack {hormones: {name → {impulse_value, last_fire_ts, threshold}}, total_fires, last_observe_ts, ts}. Owned by spirit_worker (ImpulseEngine.get_stats output).
IMPULSE_ENGINE_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for impulse_engine_state.bin (~600B typical, 2048B cap).
IMPULSE_ENGINE_STATE_MAX_BYTES: Final[int] = 2048
# Schema version for consciousness_state.bin slot — variable msgpack {epoch_id, density, curvature, dream_quality, fatigue, trajectory_magnitude, latest_epoch, ts}. Extracts from consciousness['latest_epoch'] per _run_consciousness_epoch output. Owned by spirit_worker.
CONSCIOUSNESS_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for consciousness_state.bin (latest_epoch dict can include nested state vector ~2KB, 4096B cap).
CONSCIOUSNESS_STATE_MAX_BYTES: Final[int] = 4096
ASSESSMENT_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for assessment_state.bin.
ASSESSMENT_STATE_MAX_BYTES: Final[int] = 4096
AGENCY_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for agency_state.bin (helper_statuses dict can be large).
AGENCY_STATE_MAX_BYTES: Final[int] = 8192
SOCIAL_PERCEPTION_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for social_perception_state.bin.
SOCIAL_PERCEPTION_STATE_MAX_BYTES: Final[int] = 2048
RL_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for recorder_state.bin.
RL_STATE_MAX_BYTES: Final[int] = 4096
INTERFACE_ADVISOR_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for interface_advisor_state.bin. NEW.
INTERFACE_ADVISOR_STATE_MAX_BYTES: Final[int] = 512
# Minimum cadence between SHM republishes from interface_advisor_worker after IMPULSE_RECEIVED activity. Caps publish rate to 10Hz to avoid SHM thrash under burst. NEW.
INTERFACE_ADVISOR_RATE_REFRESH_CADENCE_S: Final[float] = 0.1
MEMORY_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for memory_state.bin (topology_clusters_summary can include cluster digests).
MEMORY_STATE_MAX_BYTES: Final[int] = 8192
TIMECHAIN_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for timechain_state.bin.
TIMECHAIN_STATE_MAX_BYTES: Final[int] = 4096
REFLEX_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for reflex_state.bin.
REFLEX_STATE_MAX_BYTES: Final[int] = 2048
OUTPUT_VERIFIER_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for output_verifier_state.bin.
OUTPUT_VERIFIER_STATE_MAX_BYTES: Final[int] = 4096
RESONANCE_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for resonance_state.bin (3 pairs × per-pair stats + counters + config — typical ~1KB, 4096B cap).
RESONANCE_STATE_MAX_BYTES: Final[int] = 4096
UNIFIED_SPIRIT_METADATA_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for unified_spirit_metadata.bin (full_130dt 130 floats + latest_epoch with 130D state vector + scalars — typical ~4-6KB, 8192B cap).
UNIFIED_SPIRIT_METADATA_MAX_BYTES: Final[int] = 8192
RESONANCE_METADATA_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for resonance_metadata.bin (3 pairs × per-pair stats + counters + config — typical ~1.5KB, 4096B cap).
RESONANCE_METADATA_MAX_BYTES: Final[int] = 4096
FILTER_DOWN_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for filter_down_state.bin (120 multipliers + 6 means + scalars — typical ~4KB, 8192B cap).
FILTER_DOWN_STATE_MAX_BYTES: Final[int] = 8192
# Schema version for mind_state.bin slot — variable msgpack {mood_label, mood_valence, mood_intensity, current_reward, info_gain_ema, mood_history_digest, ts}. Owned by mind_worker (MoodEngine + reward telemetry). Supplements Rust-owned inner_mind_15d.bin tensor slot. Closes mind_proxy.get_mood_label/get_mood_valence/get_current_reward sync-RPC.
MIND_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for mind_state.bin (mood scalars + small history digest, typical ~500B, 4096B cap).
MIND_STATE_MAX_BYTES: Final[int] = 4096
EXPRESSION_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for expression_state.bin (sovereignty stats + ~15 top_mappings + composites dict, typical ~2-3KB, 8192B cap).
EXPRESSION_STATE_MAX_BYTES: Final[int] = 8192
INNER_PERCEPTION_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for inner_perception_state.bin (audio_state + visual_state dicts + 2 scalars, typical <1KB, 4096B cap).
INNER_PERCEPTION_STATE_MAX_BYTES: Final[int] = 4096
# Schema version for body_state.bin slot — variable msgpack {interoception, proprioception, somatosensation, entropy, thermal, sol_balance, sol_norm, block_delta_norm, anchor_fresh, body_health, body_details, ts}. Owned by body_worker. Supplements Rust-owned inner_body_5d.bin tensor slot with queryable body-detail metadata. Closes body_proxy.get_body_details sync-RPC.
BODY_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for body_state.bin (body_details dict + scalars, typical ~1KB, 4096B cap).
BODY_STATE_MAX_BYTES: Final[int] = 4096
SOCIAL_X_STATE_SCHEMA_VERSION: Final[int] = 1
SOCIAL_X_STATE_MAX_BYTES: Final[int] = 32768
# Schema version for language_state.bin slot — variable msgpack {vocab_total, vocab_producible, vocab_contextual, avg_confidence, max_confidence, recent_words, teacher_sessions_last_hour, composition_level, growth_share, teacher_compositions_since, teacher_last_fire_time, ts}. Mirrors language_pipeline.update_language_stats() output (the same payload as LANGUAGE_STATS_UPDATE bus event). Owned by language_worker. Closes LANGUAGE_STATS_UPDATE RPC path (row 10).
LANGUAGE_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for language_state.bin (small scalar set, 4096B cap).
LANGUAGE_STATE_MAX_BYTES: Final[int] = 4096
# Schema version for events_teacher_state.bin slot — variable msgpack {fingerprints_count, last_run_time, window_count, perception_buffer_size, follower_rotation_idx, mode_stats, felt_experiences, followers_tracked, windows_completed, ts}. Owned by language_worker (1Hz polling thread reads EventsTeacher JSON state + DB.get_stats — EventsTeacher itself is cron-based). Separate slot from cgn_live_weights.bin. Closes events_teacher RPC path (row 9).
EVENTS_TEACHER_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for events_teacher_state.bin (curated-signal scalar telemetry, 4096B cap).
EVENTS_TEACHER_STATE_MAX_BYTES: Final[int] = 4096
SPIRIT_SUPPLEMENTAL_STATE_SCHEMA_VERSION: Final[int] = 2
SPIRIT_SUPPLEMENTAL_STATE_MAX_BYTES: Final[int] = 65536
SOCIAL_GRAPH_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for social_graph_state.bin. Small fixed payload (~200 bytes nominal: 6 ints + 1 float + ts; cap at 8KB for headroom on future small extensions). 1Hz publisher cadence; single-writer (social_graph_worker).
SOCIAL_GRAPH_STATE_MAX_BYTES: Final[int] = 8192
METABOLISM_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for metabolism_state.bin. Small fixed payload (~400 bytes nominal: 1 str tier + 2 floats + 1 bool + 1 str reason + tier_info dict (~6 keys × small values) + 2 floats + 1 int schema + 1 float ts; cap at 2KB for headroom on future small extensions). 1Hz publisher cadence; single-writer (metabolism_worker).
METABOLISM_STATE_MAX_BYTES: Final[int] = 2048
DREAM_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for dream_state.bin. Base payload (~180 bytes: is_dreaming + state ∈ 4-set + recovery_pct + remaining_epochs + 2 bools + 3 floats + schema_version + ts) PLUS circadian telemetry (cycle_count + fatigue + developmental_age + epochs_since_dream) consumed by the Observatory DreamingTab/DreamingIndicator/CircadianClock — those pushed the payload to ~268B, overflowing the prior 256B cap (oversize guard rejected every write → dream_state.bin never created → /v4/dreaming lost cycle_count/epochs_since_dream/state). Bumped 256 → 512 for the new fields + headroom. Slot total = 64 + 3·512 = 1600 bytes. 1Hz dual-trigger publisher cadence; single-writer (dream_state_worker).
DREAM_STATE_MAX_BYTES: Final[int] = 512
LIFE_FORCE_STATE_SCHEMA_VERSION: Final[int] = 1
LIFE_FORCE_STATE_MAX_BYTES: Final[int] = 4096
# Schema version for life_force_inputs.bin slot — variable msgpack {pi_heartbeat_ratio, developmental_age: int, sovereignty_index: int, spirit_coherence, vocabulary_size: int, learning_rate_gain, emotional_coherence, neuromodulator_homeostasis, mind_coherence, expression_fire_rate, sol_balance, anchor_freshness, hormonal_vitality, body_coherence, topology_grounding, infrastructure_health: float (each input × float), schema_version: int, ts: float}. Cross-process bridge feeding life_force_worker.evaluate per KERNEL_EPOCH_TICK — cognitive_worker aggregates the 16 emergent inputs from its in-process state via compute_life_force_inputs(...) and writes the result here. Mirrors neuromod_inputs.bin pattern (same writer/reader roles, same cadence). single-writer = cognitive_worker.
LIFE_FORCE_INPUTS_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for life_force_inputs.bin. Typical 300-450 bytes (16 floats + 3 ints + schema + ts; cap at 1024B for headroom). 1Hz cadence matching KERNEL_EPOCH_TICK (adaptive 1-30s); single-writer (cognitive_worker).
LIFE_FORCE_INPUTS_MAX_BYTES: Final[int] = 1024
MEDITATION_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for meditation_state.bin. Fixed small payload (~400 bytes nominal: tracker section ~60B + watchdog section ~80B + last_alert ~80B + last_completion ~100B + framing ~80B; cap at 1024B for headroom on long failure_mode/detail strings). 1Hz + on-transition publisher cadence; single-writer (meditation_worker).
MEDITATION_STATE_MAX_BYTES: Final[int] = 1024
STUDIO_STATE_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for studio_state.bin. Fixed small payload (~180 bytes nominal: ~11 keys, all primitives + 2 short strings); cap at 512B for headroom. 1Hz dual-trigger publisher cadence; single-writer (studio_worker).
STUDIO_STATE_MAX_BYTES: Final[int] = 512
AGNO_STATE_SCHEMA_VERSION: Final[int] = 2
# Max msgpack payload bytes for agno_state.bin. Fixed small payload (~250 bytes nominal: 5 primitive fields + provider_stats dict per active provider ~50B each + 3 LRU counters @v2); cap at 512B for headroom. 1Hz + on-completion publisher cadence; single-writer (agno_worker).
AGNO_STATE_MAX_BYTES: Final[int] = 512
# Default capacity for agno_worker's (user_id, session_id) LRU pre-warm cache. Overridable via [agno_worker].session_cache_capacity in titan_hcl/config.toml. Hits/misses/size surfaced in agno_state.bin schema v2 for Observatory + health monitor.
AGNO_SESSION_CACHE_DEFAULT_CAPACITY: Final[int] = 32
# Maximum age of a safety_verdict_token (HMAC issued by OutputVerifier.verify_safety) consumable by OutputVerifier.sign_and_commit. Matches the 90s phase_c_rpc_exemptions.yaml allowlist for agno_proxy → agno_worker work-RPC ceiling — no signing of in-flight requests that would have already returned 504 to the user. Defense-in-depth: prevents replay of stale safety verdicts; combined with HMAC binding to (prompt, response, channel, ts), forging signing without a paired in-window safety check is cryptographically prevented.
OVG_SAFETY_VERDICT_TOKEN_TTL_S: Final[float] = 90.0
# Schema version for inner_body_firing.bin dim-firing diagnostic slot. Producer: body_worker via DimFiringTracker.record_block. Reader: api_subprocess /v4/debug/dim-sources endpoint.
INNER_BODY_FIRING_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for inner_body_firing.bin (5 dims × per-dim {v, ts} + block metadata + inputs_state).
INNER_BODY_FIRING_MAX_BYTES: Final[int] = 1024
# Schema version for inner_mind_firing.bin dim-firing diagnostic slot. Producer: mind_worker via DimFiringTracker.record_block.
INNER_MIND_FIRING_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for inner_mind_firing.bin (15 dims × per-dim {v, ts} + block metadata + 6 inputs_state).
INNER_MIND_FIRING_MAX_BYTES: Final[int] = 2048
# Schema version for inner_spirit_firing.bin dim-firing diagnostic slot. Producer: spirit_worker via DimFiringTracker.record_block.
INNER_SPIRIT_FIRING_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for inner_spirit_firing.bin (45 dims × per-dim {v, ts} + block metadata + 10 inputs_state).
INNER_SPIRIT_FIRING_MAX_BYTES: Final[int] = 4096
# Schema version for outer_body_firing.bin dim-firing diagnostic slot. Producer: outer_body_worker via DimFiringTracker.record_block.
OUTER_BODY_FIRING_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for outer_body_firing.bin (5 dims × per-dim {v, ts} + block metadata + 7 inputs_state).
OUTER_BODY_FIRING_MAX_BYTES: Final[int] = 1024
# Schema version for outer_mind_firing.bin dim-firing diagnostic slot. Producer: outer_mind_worker via DimFiringTracker.record_block.
OUTER_MIND_FIRING_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for outer_mind_firing.bin (15 dims × per-dim {v, ts} + block metadata + 12 inputs_state).
OUTER_MIND_FIRING_MAX_BYTES: Final[int] = 2048
# Schema version for outer_spirit_firing.bin dim-firing diagnostic slot. Producer: outer_spirit_worker via DimFiringTracker.record_block.
OUTER_SPIRIT_FIRING_SCHEMA_VERSION: Final[int] = 1
# Max msgpack payload bytes for outer_spirit_firing.bin (45 dims × per-dim {v, ts} + block metadata + 25 inputs_state).
OUTER_SPIRIT_FIRING_MAX_BYTES: Final[int] = 4096
SOUL_STATE_SCHEMA_VERSION: Final[int] = 1
# Max bytes for soul_state.bin payload. Typical ≈ 600-1200 bytes (depends on active_directives count). Bounded 2KB cap.
SOUL_STATE_MAX_BYTES: Final[int] = 2048
CGN_ENGINE_STATE_SCHEMA_VERSION: Final[int] = 1
# Max bytes for cgn_engine_state.bin payload. CGN has 9 consumers × ~10 fields each plus aggregates → typically 3-5KB. Bounded 8KB cap.
CGN_ENGINE_STATE_MAX_BYTES: Final[int] = 8192
# Schema version for reasoning_state.bin slot — variable msgpack {total_chains: int, total_commits: int, commit_rate: float, avg_chain_length: float, buffer_size: int, current_active: bool, last_action: str, last_outcome: str, action_distribution: dict[str→int], schema_version: int, ts: float}. Owned by cognitive_worker (engine lives there per glossary). Reader: api_subprocess StateAccessor.reasoning + memory.get_reasoning_state.
REASONING_STATE_SCHEMA_VERSION: Final[int] = 1
# Max bytes for reasoning_state.bin payload. Typical ≈ 800-1500 bytes. Bounded 4KB cap.
REASONING_STATE_MAX_BYTES: Final[int] = 4096
META_REASONING_STATE_SCHEMA_VERSION: Final[int] = 3
# Max bytes for meta_reasoning_state.bin payload. Typical ≈ 1-2KB (subsystem signals + primitive distribution). Bounded 4KB cap.
META_REASONING_STATE_MAX_BYTES: Final[int] = 4096
# Schema version for consciousness_age.bin slot — variable msgpack {age_epochs: int, schema_version: int, ts: float}. Owned by cognitive_worker (Consciousness lives in spirit_loop under cognitive_worker per glossary). single-writer. Reader: api_subprocess + post_dispatch footer (canonical source for Titan's 'main age' — the fast cognitive self-observation tick counter, distinct from unified_spirit_metadata.epoch_count GreatEpoch counter)..
CONSCIOUSNESS_AGE_SCHEMA_VERSION: Final[int] = 1
# Max bytes for consciousness_age.bin payload. Tiny dict (~30-50 bytes). Bounded 256B cap; fits trivially with msgpack overhead.
CONSCIOUSNESS_AGE_MAX_BYTES: Final[int] = 256
# Schema version for meta_teacher_state.bin slot — variable msgpack {total_critiques: int, voice_tuning_enabled: bool, peer_exchange_enabled: bool, last_critique_ts: float, per_domain_critiques: dict[str→int], adoption_rate: float, schema_version: int, ts: float}. Owned by cognitive_worker (MetaTeacherEngine instance). Reader: api_subprocess StateAccessor.meta_teacher.
META_TEACHER_STATE_SCHEMA_VERSION: Final[int] = 1
# Max bytes for meta_teacher_state.bin payload. Typical ≈ 600-1500 bytes. Bounded 4KB cap.
META_TEACHER_STATE_MAX_BYTES: Final[int] = 4096
# Schema version for experience_stats.bin slot — variable msgpack {total_records: int, undistilled: int, total_wisdom: int, by_domain: dict[str→{count: int, avg_score: float, success_rate: float}], schema_version: int, ts: float}. Owned by cognitive_worker (ExperienceOrchestrator instance; single-writer). Aggregated from the INCREMENTAL action_stats table (running avg/success maintained O(1) in _update_action_stats) + experience_records counts — NEVER a per-read GROUP. Reader: api_subprocess StateAccessor.experience + in-proc coord-snapshot build + neuromod_inputs_builder. chunk 15.1 / D--PHASE15: retires the frozen ExperienceMemory recompute-on-read path (spirit_worker write loop dropped in -3/72f95a6b).
EXPERIENCE_STATS_SCHEMA_VERSION: Final[int] = 1
# Max bytes for experience_stats.bin payload. by_domain has ~7-12 domains × ~80 bytes → typically 600-1000 bytes. Bounded 4KB cap.
EXPERIENCE_STATS_MAX_BYTES: Final[int] = 4096
# Schema version for guardian_state.bin slot — variable msgpack {modules: dict[str→{state: str, pid: int, rss_mb: float, cpu_delta_s: float, uptime: float, restart_count: int, restarts_in_window: int, last_heartbeat_age: float, layer: str, start_method: str, adopted: bool, adopt_ts: float}], total_modules: int, modules_by_layer: dict[str→list[str]], escalation_count: int, schema_version: int, ts: float}. Owned by guardian_hcl (Python L1 supervisor). Reader: api_subprocess StateAccessor.guardian.get_status + get_modules_by_layer. v2: + cpu_delta_s per (heartbeat-sourced); pid populated from MODULE_HEARTBEAT self-report.
GUARDIAN_STATE_SCHEMA_VERSION: Final[int] = 2
# Max bytes for guardian_state.bin payload. ~30-40 modules × ~200 bytes each → typically 8-10KB. Bounded 16KB cap accommodates fleet growth.
GUARDIAN_STATE_MAX_BYTES: Final[int] = 16384
LLM_STATE_SCHEMA_VERSION: Final[int] = 1
# Max bytes for llm_state.bin payload. Typical ≈ 600-900 bytes. Bounded 4KB cap.
LLM_STATE_MAX_BYTES: Final[int] = 4096
MEDIA_STATE_SCHEMA_VERSION: Final[int] = 1
# Max bytes for media_state.bin payload. Typical ≈ 400-700 bytes. Bounded 2KB cap.
MEDIA_STATE_MAX_BYTES: Final[int] = 2048
# Schema version for msl_state.bin slot — variable msgpack {synthesis_count: int, novel_associations: int, cross_modal_bindings: int, decay_rate: float, current_capacity: int, schema_version: int, ts: float}. Owned by cognitive_worker (MSL — Multisensory Synthesis Layer engine — lives there per glossary preamble_extensions_pending). Reader: api_subprocess StateAccessor.spirit.get_coordinator overlay (msl key).
MSL_STATE_SCHEMA_VERSION: Final[int] = 1
# Max bytes for msl_state.bin payload. Typical ≈ 300-600 bytes. Bounded 2KB cap.
MSL_STATE_MAX_BYTES: Final[int] = 2048
NETWORK_STATE_SCHEMA_VERSION: Final[int] = 1
# Max bytes for network_state.bin payload. Typical ≈ 600-1200 bytes (depends on cached account_data entries). Bounded 4KB cap.
NETWORK_STATE_MAX_BYTES: Final[int] = 4096


# ── SCHUMANN ──────────────────────────────────────────────────────────────
# 7.83 / 23.49 / 70.47 Hz frequencies (locked by biology, NOT tunable)

# Schumann fundamental — body tick frequency (period 128 ms). LOCKED BY BIOLOGY.
SCHUMANN_BODY_HZ: Final[float] = 7.83
# Schumann × 3 — mind tick frequency (period 43 ms). LOCKED BY BIOLOGY.
SCHUMANN_MIND_HZ: Final[float] = 23.49
# Schumann × 9 — spirit tick frequency (period 14 ms). LOCKED BY BIOLOGY.
SCHUMANN_SPIRIT_HZ: Final[float] = 70.47
# Substrate Schumann generator drift target over 24h — pass criteria (drift < 0.1%)
SCHUMANN_DRIFT_TARGET_PCT: Final[float] = 0.1
# Substrate Schumann generator per-tick jitter p99 target — pass criteria
SCHUMANN_JITTER_P99_MS: Final[float] = 1.0


# ── CLOCK ─────────────────────────────────────────────────────────────────
# Circadian + π-heartbeat + sphere clocks

# Per-clock field count: radius, scalar_position, phase, contraction_velocity, pulse_count, consecutive_balanced, last_pulse_age_s
SPHERE_CLOCK_FIELD_COUNT: Final[int] = 7
# Sphere clock count (3 inner + 3 outer = 6 trinity components)
SPHERE_CLOCK_COUNT: Final[int] = 6
# sphere_clocks.bin payload size: 6 clocks × 7 fields × float32 LE = 168 bytes (header excluded)
SPHERE_CLOCKS_PAYLOAD_BYTES: Final[int] = 168



# Pre-swap data checkpoint coordination timeout
SWAP_CHECKPOINT_TIMEOUT_S: Final[float] = 10.0
# Pre-swap backup creation verification timeout
SWAP_BACKUP_VERIFY_TIMEOUT_S: Final[float] = 5.0
# Post-swap integrity verification timeout (across all critical-data files)
SWAP_INTEGRITY_VERIFY_TIMEOUT_S: Final[float] = 10.0


# ── ADOPTION ──────────────────────────────────────────────────────────────
# ADOPTION_REQUEST/ACK protocol

# Per-module budget for full adoption protocol
ADOPTION_TIMEOUT_S: Final[float] = 30.0
# Worker self-SIGTERM timeout if bus unreachable during swap_pending state
ADOPTION_SUPERVISION_TIMEOUT_S: Final[float] = 30.0


# ── MODULE ────────────────────────────────────────────────────────────────
# guardian_HCL ↔ Python module liveness (heartbeat, RSS, restart)

# Python L2/L3 module heartbeat publish interval (NOT bus-level keepalive)
MODULE_HEARTBEAT_INTERVAL_S: Final[float] = 10.0
# guardian_HCL marks module dead after this much heartbeat silence
MODULE_HEARTBEAT_TIMEOUT_S: Final[float] = 90.0
# Default per-module RSS limit (overridable via ModuleSpec.rss_limit_mb)
MODULE_DEFAULT_RSS_LIMIT_MB: Final[int] = 1500
# Maximum end-to-end elapsed time for Guardian.reload_module() to reach MODULE_RELOAD_ACK status=ready. Acceptance gate #1. Sized to exceed L2 worker boot (2-8s) + adoption (~1-3s) + margin.
MODULE_RELOAD_HAPPY_PATH_S: Final[float] = 10.0
# Default caller-side timeout on Guardian.reload_module(). Larger than MODULE_RELOAD_HAPPY_PATH_S to allow rollback path to complete cleanly. Also bounds the supervision-suppression window.
MODULE_RELOAD_DEFAULT_TIMEOUT_S: Final[float] = 30.0


# ── GUARDIAN_HCL ──────────────────────────────────────────────────────────
# guardian_HCL Python supervisor internals (Python-only — Rust supervision uses shm slot freshness, not heartbeat)

# Min CPU growth per heartbeat to count as alive (Python-only; Rust uses shm freshness)
GUARDIAN_HCL_MIN_CPU_DELTA_S: Final[float] = 1.0
# Consecutive starved heartbeats before force-restart
GUARDIAN_HCL_MAX_STARVED_CYCLES: Final[int] = 5
# Stable uptime resets module's restart counter (Python-only mirror of SUPERVISION_*)
GUARDIAN_HCL_SUSTAINED_UPTIME_RESET_S: Final[float] = 300.0
# Cooldown before auto-re-enable of disabled module
GUARDIAN_HCL_REENABLE_COOLDOWN_S: Final[float] = 600.0


# ── KERNEL_RPC ────────────────────────────────────────────────────────────
# Kernel↔Python RPC over /tmp/titan_kernel_<id>.sock (msgpack+HMAC, 525µs/call)

# Default RPC call timeout (kernel ↔ Python via Unix socket, msgpack+HMAC)
KERNEL_RPC_CALL_TIMEOUT_S: Final[float] = 5.0


# ── SOLANA_RPC ────────────────────────────────────────────────────────────
# Solana network RPC client (mainnet/devnet) — Python-only, named distinctly from KERNEL_RPC

# SOL balance polling cadence (mainnet/devnet)
SOLANA_RPC_BALANCE_POLL_INTERVAL_S: Final[float] = 60.0


# ── DATA ──────────────────────────────────────────────────────────────────
# Data integrity primitives — atomic-write helpers, DB checkpoint, backup retention, integrity check

# Periodic auto-checkpoint for DuckDB/SQLite connections
DATA_CHECKPOINT_INTERVAL_S: Final[float] = 60.0
# Wait for in-flight DB queries during graceful shutdown
DATA_QUERY_DRAIN_TIMEOUT_S: Final[float] = 2.0
# Backup file retention (.bak + .bak.prev — 2 generations)
DATA_BACKUP_RETENTION_GENERATIONS: Final[int] = 2
DATA_INTEGRITY_CHECK_TIMEOUT_S: Final[float] = 5.0
# Monthly baseline rebase cadence — full snapshot on 1st of UTC month OR when chain depth cap hit (first-wins)
BACKUP_BASELINE_CADENCE_DAYS: Final[int] = 30
# Max incrementals before forcing baseline rebase (chain-depth cap; pairs with monthly date-trigger first-wins)
BACKUP_INCREMENTAL_MAX_CHAIN_DEPTH: Final[int] = 30
BACKUP_RESTORE_TEST_CADENCE_DAYS: Final[int] = 7
# Per-tarball Arweave fetch + Merkle verification timeout during restore (mismatch emits BACKUP_MERKLE_MISMATCH P0)
BACKUP_VERIFY_MERKLE_TIMEOUT_S: Final[float] = 30.0
# Daily-incremental FAISS index ships full only when content_hash changes by >5% (signal of major retrain); otherwise FAISS ships only at weekly cadence
BACKUP_FAISS_FULL_SHIP_DELTA_THRESHOLD_PCT: Final[float] = 5.0


# ── WORKER ────────────────────────────────────────────────────────────────
# Generic Python worker shutdown grace (used by all L2/L3 modules under guardian_HCL)

# Python L2/L3 module SIGTERM→SIGKILL grace
WORKER_SHUTDOWN_GRACE_S: Final[float] = 5.0


# ── OUTER ─────────────────────────────────────────────────────────────────
# Outer trinity daemon cadences (NOT Schumann-locked)

# Outer-body Python sensor sidecar source-refresh period; stale-threshold = 3× this (135s). Post-A.S8 the Rust daemon ticks at SCHUMANN_BODY_HZ (7.83 Hz) — this constant defines sidecar cadence + sensor staleness, NOT daemon tick rate. body-slowest: 45s = strict 1:3:9 with mind 15s / spirit 5s; mirrors OUTER_BODY_BUS_PUBLISH_INTERVAL_S (45s) and the 5/15/45 dim counts (body 5D reads slowest). Was 10s (1:2:6 inverted) pre-.
OUTER_BODY_TICK_BASE_S: Final[float] = 45.0
# Outer-body sensor sidecar jitter (±). DEPRECATED for daemon tick — daemon now uses SchumannGenerator (no jitter).
OUTER_BODY_TICK_JITTER_PCT: Final[int] = 20
# Outer-body daemon bus publish throttle interval. Daemon ticks at Schumann body (7.83 Hz) but throttles MIND_STATE/SPIRIT_STATE bus publishes to this cadence. Body-slowest invariant: this > OUTER_MIND_BUS_PUBLISH_INTERVAL_S > OUTER_SPIRIT_BUS_PUBLISH_INTERVAL_S.
OUTER_BODY_BUS_PUBLISH_INTERVAL_S: Final[float] = 45.0
# Outer-mind Python sensor sidecar source-refresh period; stale-threshold = 3× this (45s). Post-A.S8 the Rust daemon ticks at SCHUMANN_MIND_HZ (23.49 Hz) — this constant defines sidecar cadence + sensor staleness, NOT daemon tick rate.: 15s = strict 1:3:9 (spirit 5s / mind 15s / body 45s); mirrors OUTER_MIND_BUS_PUBLISH_INTERVAL_S (15s) and the 15D dim count. Was 5s pre-.
OUTER_MIND_TICK_BASE_S: Final[float] = 15.0
# Outer-mind sensor sidecar jitter (±). DEPRECATED for daemon tick.
OUTER_MIND_TICK_JITTER_PCT: Final[int] = 20
# Outer-mind daemon bus publish throttle interval. Daemon ticks at Schumann mind (23.49 Hz) but throttles MIND_STATE bus publishes to this cadence.
OUTER_MIND_BUS_PUBLISH_INTERVAL_S: Final[float] = 15.0
# Outer-spirit daemon bus publish throttle interval. Daemon ticks at Schumann spirit (70.47 Hz) but throttles SPIRIT_STATE / OUTER_SPIRIT_FILTER_DOWN bus publishes to this cadence. Spirit-fastest at bus layer (mirrors inner spirit publish rate).
OUTER_SPIRIT_BUS_PUBLISH_INTERVAL_S: Final[float] = 5.0
# Outer-spirit Python sensor sidecar source-refresh period; stale-threshold = 3× this (15s). Post-A.S8 the Rust daemon ticks at SCHUMANN_SPIRIT_HZ (70.47 Hz) — this constant defines sidecar cadence + sensor staleness, NOT daemon tick rate. spirit-fastest: 5s = strict 1:3:9 (spirit 5s / mind 15s / body 45s); mirrors OUTER_SPIRIT_BUS_PUBLISH_INTERVAL_S (5s) and the 45D dim count (spirit carries the most dims and reads fastest). Was 30s (slowest — inverted) pre-. Load-safe: _gather_outer_sources reads in-process + bus-cached stats only; separate _heavy_stats_refresher owns DB/RPC cadence.
OUTER_SPIRIT_TICK_BASE_S: Final[float] = 5.0
# Outer-spirit sensor sidecar jitter (±). DEPRECATED for daemon tick.
OUTER_SPIRIT_TICK_JITTER_PCT: Final[int] = 10
# Start dim of outer_mind willing range (ground_up applies here per ground_up_mind_range=10:15)
OUTER_MIND_WILLING_DIM_START: Final[int] = 10
# End dim (exclusive) of outer_mind willing range
OUTER_MIND_WILLING_DIM_END: Final[int] = 15
# Sensor cache staleness threshold = N × daemon's natural cadence (wall_ns < now − N×cadence → cache stale, daemon writes last-known with confidence=0.0 log)
OUTER_CACHE_STALE_CADENCE_MULTIPLIER: Final[int] = 3
# Max payload bytes for sensor_cache_outer_body.bin (msgpack source dict per O4 lock — agency_stats/helper_statuses/bus_stats/system_sensor_stats/network_monitor_stats/tx_latency_stats/block_delta_stats/anchor_state/sol_balance). Bumped 8192→65536: restores commit dd7e1d91's intent, which edited only the generated _phase_c_constants.py + constants.rs and was reverted by the next regen — Step 3 P3 SOURCE_KEYS extension produces payloads up to ~33KB.
OUTER_SENSOR_CACHE_BODY_MAX_BYTES: Final[int] = 65536
# Max payload bytes for sensor_cache_outer_mind.bin (msgpack source dict — persona narrative + social context + creative_stats + memory_stats + agency_stats). Bumped 8192→65536: restores commit dd7e1d91's intent (lost on regen — generated-files-only edit).
OUTER_SENSOR_CACHE_MIND_MAX_BYTES: Final[int] = 65536
OUTER_SENSOR_CACHE_SPIRIT_MAX_BYTES: Final[int] = 65536



# Start dim of outer_spirit_45d local-frame observer range (= TITAN_SELF absolute [85:90] per outer_spirit_observer_dims_masked=85:90); MASKED from filter_down output only — slot itself contains all 45D
OUTER_SPIRIT_OBSERVER_DIM_START: Final[int] = 0
# End dim (exclusive) of outer_spirit_45d local-frame observer range
OUTER_SPIRIT_OBSERVER_DIM_END: Final[int] = 5
# Start dim of outer_spirit_45d local-frame content range (= TITAN_SELF absolute [90:130] per outer_spirit_content_range=90:130); 40 dims [5:45] = SAT[5:15]+CHIT[15:30]+ANANDA[30:45] minus observer; this is the slice published in OUTER_SPIRIT_FILTER_DOWN.outer_spirit_content[40]
OUTER_SPIRIT_CONTENT_DIM_START: Final[int] = 5
# End dim (exclusive) of outer_spirit_45d local-frame content range
OUTER_SPIRIT_CONTENT_DIM_END: Final[int] = 45



# Cognitive epoch tick floor — never tick faster than 1× Schumann body period (1.15s). Prevents over-driving reasoning_engine + meta_engine in pathological resonance cascades.
COGNITIVE_EPOCH_MIN_INTERVAL_S: Final[float] = 1.15
# Cognitive epoch tick default cadence — 9× Schumann body (10.35s). Matches legacy spirit_loop._run_consciousness_epoch cadence so chain commit / dream insert / π-heartbeat observation rates stay constant across the 4A→4B cutover.
COGNITIVE_EPOCH_DEFAULT_INTERVAL_S: Final[float] = 10.35
# Cognitive epoch tick ceiling — 27× Schumann body (31.05s). Force epoch fire if no resonance transition / hormonal urgency / max-interval trigger arrived. Bounds the worst-case staleness of /v4/reasoning + /v4/dreaming + /v4/pi-heartbeat under low-arousal idle.
COGNITIVE_EPOCH_MAX_INTERVAL_S: Final[float] = 31.05
# Engine state persistence cadence — every 100 epochs (≈10–30 min wall time at default 10.35s, max 51 min at 31.05s ceiling). Persists reasoning_totals.json + dreaming_state.json + pi_heartbeat_state.json + neural_ns/* + msl/* atomically per invariants. Intermediate crash recovers from last checkpoint without losing chain history.
COGNITIVE_PERSIST_EVERY_N_EPOCHS: Final[int] = 100
# Maximum entries in dream_state_worker's _dream_inbox chat-during-dream buffer (deque maxlen). Matches the existing plugin.py:2270 429-error threshold ('Titan is dreaming and message queue is full (50)') preserved verbatim through the carve. Chat handlers (plugin + api_subprocess) check this cap before emitting DREAM_INBOX_ENQUEUE; queue-full → return standard 429 to client. Queue is volatile by design (worker crash forfeits messages, same as today's plugin._dream_inbox in-memory behavior).
DREAM_INBOX_MAX_ENTRIES: Final[int] = 50
LIFE_FORCE_FATIGUE_THRESHOLD: Final[float] = 0.7
# Hysteresis reset threshold for FATIGUE_LEVEL_CRITICAL — once emitted at drain≥0.7, the single-shot edge re-arms only after drain falls back ≤0.6. Prevents oscillation when drain hovers near the threshold.
LIFE_FORCE_FATIGUE_RESET: Final[float] = 0.6
LIFE_FORCE_MEDITATION_RECOVERY_FACTOR: Final[float] = 0.85
# Max chat message length buffered into dream_state_worker's _dream_inbox during dream. Matches the existing plugin.py:2280 truncation (`message[:500]`) preserved verbatim through the carve. Chat handlers truncate before emitting DREAM_INBOX_ENQUEUE.
DREAM_INBOX_MAX_MESSAGE_CHARS: Final[int] = 500
DREAM_STATE_REPUBLISH_CADENCE_S: Final[float] = 1.0



POST_DISPATCH_TICK_INTERVAL_SECONDS: Final[float] = 30.0
