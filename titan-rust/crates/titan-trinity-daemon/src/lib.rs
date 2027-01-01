//! titan-trinity-daemon — Shared library for the 6 trinity daemons ( inner-{body,mind,spirit} +
//! outer-{body,mind,spirit}).
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod adoption;
pub mod checkpoint;
pub mod content_hash;
pub mod drift_warn;
pub mod error;
pub mod felt_push;
pub mod filter_apply;
pub mod firing_payload;
pub mod ground_up;
pub mod slot_io;
pub mod subscriptions;


pub mod chi_read;
pub mod corrective_events;
pub mod focus_input;
pub mod gift_events;
pub mod homeostasis;
pub mod journey;
pub mod neuromod_read;
pub mod observer_mask;
pub mod polarity_homeostat;
pub mod publish_throttle;
pub mod pulse_watch;
pub mod restoring_cfg;
pub mod sensor_cache_read;
pub mod up_leg_masks;

pub use crate::adoption::{
    decode_adoption_ack_payload, decode_adoption_request_payload, encode_adoption_ack_payload,
    encode_adoption_request_payload, AdoptionAck, AdoptionRequest, StartMethod,
    CANONICAL_ADOPTION_ACK_PAYLOAD_BYTES, CANONICAL_ADOPTION_REQUEST_PAYLOAD_BYTES,
};
pub use crate::checkpoint::{
    checkpoint_filename, checkpoint_path, load_for_part as load_checkpoint_for_part,
    payload_bytes as checkpoint_payload_bytes, write_for_part as write_checkpoint_for_part,
    CheckpointSnapshot, CHECKPOINT_SCHEMA_VERSION_F32,
};
pub use crate::content_hash::ContentGate;
pub use crate::drift_warn::{DriftAggregator, DRIFT_WARN_MIN_INTERVAL};
pub use crate::error::{DaemonError, DaemonResult};
pub use crate::felt_push::{HeldPush, FELT_PUSH_TOPIC};
pub use crate::filter_apply::{
    apply_multipliers, apply_spirit_strength, compose_multipliers, compose_multipliers_default,
    EmaSmoother, FILTER_DOWN_EMA_SMOOTHING, MULTIPLIER_CEIL, MULTIPLIER_FLOOR,
    SPIRIT_FILTER_STRENGTH_MULT, TENSOR_MAX, TENSOR_MIN,
};
pub use crate::firing_payload::{encode_firing_payload, now_secs, FiringSlotWriter};
pub use crate::focus_input::{
    compose_into as compose_focus_into_enrichment, open_if_present as open_focus_input_if_present,
    read_nudge as read_focus_nudge, FocusNudge, FocusPart, FOCUS_INPUT_PAYLOAD_BYTES,
    FOCUS_INPUT_SIDECAR,
};
pub use crate::ground_up::{
    GroundUpEnricher, GroundUpNudge, Side, GROUND_UP_DEFAULT_DAMPING, GROUND_UP_DEFAULT_STRENGTH,
    GROUND_UP_MAX_NUDGE,
};
pub use crate::homeostasis::{
    gradient, observe, stateful_update, Layer, LayerObs, RestoringCfg, CENTRE, DEFAULT_A_DMAG,
    DEFAULT_A_DRIFT, DEFAULT_A_MAG, DEFAULT_K_DAMP, DEFAULT_K_DIRECTION, DEFAULT_K_DRIVE,
    DEFAULT_K_MOMENTUM, DEFAULT_K_RESTORE,
};
pub use crate::neuromod_read::{
    open_if_present as open_neuromod_slot_if_present, read_gain as read_neuromod_gain,
    NEUROMOD_GAIN_MAX, NEUROMOD_GAIN_MIN, NEUROMOD_GAIN_NEUTRAL,
};
pub use crate::restoring_cfg::{
    load_for_layer as load_restoring_cfg, TRINITY_RESTORING_PAYLOAD_BYTES,
    TRINITY_RESTORING_SIDECAR,
};
pub use crate::slot_io::{
    decode_floats, encode_floats, open_slot, read_dim_slice, read_topology_inner_lower,
    read_topology_outer_lower, read_topology_whole, write_dim_slice,
};
pub use crate::subscriptions::{
    connect_daemon, decode_filter_down_payload, decode_local_filter_down_payload,
    encode_filter_down_payload, InnerFilterDownPayload, LocalFilterDownPayload, INNER_BODY_TOPICS,
    INNER_MIND_TOPICS, INNER_SPIRIT_TOPICS, OUTER_BODY_TOPICS, OUTER_MIND_TOPICS,
    OUTER_SPIRIT_TOPICS,
};

// ── re-exports (observer mask + sensor cache) ──
pub use crate::chi_read::{
    open_if_present as open_chi_slot_if_present, read_chi_health,
    retry_open as retry_open_chi_slot, CHI_HEALTH_DEFAULT,
};
pub use crate::corrective_events::{
    compute_nudge_amplitude, decode_corrective_nudge, decode_extreme_imbalance,
    encode_corrective_nudge, encode_extreme_imbalance, CorrectiveNudgeIn, ExtremeImbalanceIn,
    CORRECTIVE_NUDGE_TOPIC, EXTREME_IMBALANCE_DETECTED_TOPIC,
};
pub use crate::gift_events::{
    decode_gift_at_spirit, decode_snapshots, encode_body_balance_gift, encode_mind_balance_gift,
    GiftAtSpiritIn, BODY_BALANCE_GIFT_TOPIC, MIND_BALANCE_GIFT_TOPIC,
};
pub use crate::journey::{
    BodyJourneyDigest, JourneyAccumulator, JourneyTickInputs, MindJourneyDigest, TrinitySide,
    BODY_GIFT_WEIGHTS, JOURNEY_SAMPLE_STRIDE_TICKS, JOURNEY_SNAPSHOT_RING_LEN, MIND_GIFT_WEIGHTS,
};
pub use crate::observer_mask::{
    extract_outer_spirit_content, mask_observer_dims_in_place, observer_dims_are_zero,
    CONTENT_DIM_COUNT, OBSERVER_BYTE_END, OBSERVER_BYTE_START, OBSERVER_DIM_COUNT,
};
pub use crate::polarity_homeostat::{
    ExtremeImbalanceEvent, PolarityHomeostat, PolarityHomeostatCfg, PolarityHomeostatTelemetry,
};
pub use crate::publish_throttle::PublishThrottle;
pub use crate::pulse_watch::{BalancedPulseEdges, PulseClockRole, PulseEdges, PulseWatcher};
pub use crate::sensor_cache_read::{
    age_seconds, current_wall_ns, read_sensor_cache, SensorCacheRead,
};
pub use crate::up_leg_masks::{BODY_FLAG_INNER, BODY_FLAG_OUTER, MIND_FLAG_INNER, MIND_FLAG_OUTER};
