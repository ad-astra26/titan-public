//! supervisor — Erlang/OTP-style one_for_one supervisor primitives.

pub mod backoff;
pub mod child;
pub mod dependency;
pub mod escalation;
pub mod event;
pub mod prctl_unix;
pub mod restart;
pub mod types;

// ── Public API (preserved from C2-1 skeleton) ────────────────────────────

pub use crate::constants::{
    SUPERVISION_DEPENDENCY_BLOCKED_TIMEOUT_S, SUPERVISION_DEPENDENCY_PROBE_TIMEOUT_S,
    SUPERVISION_DEPENDENCY_RECHECK_INTERVAL_S, SUPERVISION_EMPTY_GRACE_S,
    SUPERVISION_ESCALATION_TIMEOUT_S, SUPERVISION_INTENSITY_WINDOW_S,
    SUPERVISION_LOG_ARCHIVE_COUNT, SUPERVISION_LOG_MAX_BYTES, SUPERVISION_LOG_PATH,
    SUPERVISION_MAX_RESTARTS, SUPERVISION_RESTART_BACKOFF_INITIAL_MS,
    SUPERVISION_RESTART_BACKOFF_MAX_S, SUPERVISION_RESTART_JITTER_PCT,
    SUPERVISION_SUSTAINED_UPTIME_RESET_S,
};

pub use crate::supervisor::backoff::{backoff_base_unjittered, compute_backoff};
pub use crate::supervisor::child::{ChildLifecycle, ChildSpec, ChildState};
pub use crate::supervisor::dependency::{
    check_dag, DagCheckError, DepProbe, Dependency, DependencyCheckOutcome, MockDepProbe,
};
pub use crate::supervisor::escalation::{
    kernel_default_decision, EscalationOutcome, EscalationState,
};
pub use crate::supervisor::event::{
    NoopPublisher, RecordingPublisher, SupervisionEvent, SupervisionPublisher,
};
pub use crate::supervisor::restart::{
    classify_exit, Supervisor, SupervisorConfig, SupervisorError,
};
pub use crate::supervisor::types::{
    DependencyKind, DependencySeverity, EscalationDecision, ReasonRecord, SupervisionReason,
};
