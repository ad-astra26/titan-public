//! titan-state — Shm slot registry for Titan microkernel.
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod registry;
pub mod slot;
pub mod spec;

pub use crate::registry::{RegistryError, SlotRegistry};
pub use crate::slot::{ShmStart, Slot, SlotIoError};
pub use crate::spec::{SlotCreator, SlotSpec, SLOT_SPECS};
