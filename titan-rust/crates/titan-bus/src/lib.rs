//! titan-bus — Main bus broker for Titan microkernel.
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod boot_buffer;
pub mod broker;
pub mod client;
pub mod drift_bridge;
pub mod heartbeat;
pub mod message;
pub mod ring;
pub mod server;
pub mod slow_consumer;
pub mod subscriber;

// Convenience re-exports
pub use crate::broker::BusBroker;
pub use crate::client::{BusClient, BusClientError, InboundEvent};
pub use crate::ring::{BoundedRing, RingError};
pub use crate::subscriber::{AwaitedClient, BrokerSubscriber, CoalesceKey};
