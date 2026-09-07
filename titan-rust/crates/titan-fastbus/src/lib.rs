//! titan-fastbus — Lock-free SPSC shm ring for kernel ↔ trinity-substrate IPC.
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod handle;
pub mod payload;
pub mod ring;

pub use crate::handle::{Consumer, Producer};
pub use crate::payload::{Message, MsgType, PayloadError};
pub use crate::ring::{FastbusError, Ring, RingHeader};

// Re-export the canonical slot byte size for caller convenience.
pub use titan_core::constants::{
    FASTBUS_HEADER_BYTES, FASTBUS_MAGIC_BYTES, FASTBUS_RING_CAPACITY_SLOTS, FASTBUS_RING_VERSION,
    FASTBUS_SLOT_BYTES,
};

/// Total file size for the fastbus.bin layout: 24 (universal SeqLock header) + 64 (ring header) + 1024 × 256
/// (slot array) = **262232 bytes**.
pub const FASTBUS_FILE_TOTAL_BYTES: usize = 24
    + FASTBUS_HEADER_BYTES as usize
    + (FASTBUS_RING_CAPACITY_SLOTS as usize) * (FASTBUS_SLOT_BYTES as usize);

/// Universal SeqLock header byte size, mirrored from `titan-core::constants` for caller convenience.
pub const UNIVERSAL_SEQLOCK_HEADER_BYTES: usize = 24;

const _: () = assert!(FASTBUS_FILE_TOTAL_BYTES == 262232);
