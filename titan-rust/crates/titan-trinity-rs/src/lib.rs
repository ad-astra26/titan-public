//! titan-trinity-rs — Trinity substrate library + binary.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod anchor;
pub mod body_cycle;
pub mod boot;
pub mod chi_state;
pub mod cli;
pub mod exit;
pub mod fastbus_consumer;
pub mod filter_down;
pub mod ground_up;
pub mod main_bus_publisher;
pub mod sphere_clocks;
pub mod supervise;
pub mod tick_loop;
pub mod topology;
pub mod version;
