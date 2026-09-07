//! titan-schumann — Schumann frequency timer-wheel generators.
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod generator;

pub use crate::generator::{
    period_ns_for_role, BodySchumann, MindSchumann, SchumannError, SchumannGenerator, SchumannRole,
    SpiritSchumann, TickEvent,
};

// Re-export the LOCKED Schumann constants for caller convenience
pub use titan_core::constants::{
    SCHUMANN_BODY_HZ, SCHUMANN_DRIFT_TARGET_PCT, SCHUMANN_JITTER_P99_MS, SCHUMANN_MIND_HZ,
    SCHUMANN_SPIRIT_HZ,
};
