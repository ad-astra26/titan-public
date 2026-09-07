//! titan-clocks — Circadian + π-heartbeat clocks for Titan microkernel v2.
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod circadian;
pub mod pi_heartbeat;

pub use crate::circadian::{run_circadian_loop, CircadianClock, CircadianState};
pub use crate::pi_heartbeat::{
    run_pi_heartbeat_loop, EpochTickPublisher, PiHeartbeat, PiTickEvent,
};
