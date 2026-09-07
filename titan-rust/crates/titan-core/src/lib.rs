//! titan-core — Shared primitives for Titan microkernel.
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod atomic_write;
pub mod authkey;
pub mod bus_specs;
#[allow(missing_docs)]
// Auto-generated from TOML; constants are self-describing per `/ `-comment.
pub mod constants;
pub mod frame;
pub mod identity;
pub mod log_throttle;
pub mod middle_path;
pub mod shm;
pub mod small_filter_down;
pub mod supervisor;
pub mod transition_buffer;
pub mod trinity_value_net;

// Convenience re-exports for the most-used types
pub use crate::authkey::{derive_bus_authkey, AUTHKEY_BYTES, AUTHKEY_HKDF_INFO, AUTHKEY_HKDF_SALT};
pub use crate::frame::{
    compute_hmac, constant_time_eq, FRAME_AUTH_TAG_BYTES, FRAME_CHALLENGE_BYTES,
    FRAME_LENGTH_PREFIX_BYTES, FRAME_MAX_FRAME_BYTES,
};
pub use crate::identity::{Identity, TitanId};
pub use crate::supervisor::SupervisionReason;
