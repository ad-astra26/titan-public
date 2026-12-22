//! stop_signals — SIGTERM and SIGINT, also in the middle of a renewal.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};

use nix::sys::signal::{raise, SigSet, Signal};
use tokio::signal::unix::{signal, SignalKind};
use tracing::warn;

const STOP: [Signal; 2] = [Signal::SIGTERM, Signal::SIGINT];

/// A stop signal has reached this program.
static SEEN: AtomicBool = AtomicBool::new(false);

/// Resolves when Titan is asked to stop.
pub struct StopSignals {
    term: tokio::signal::unix::Signal,
    int: tokio::signal::unix::Signal,
}

impl StopSignals {
    /// Listen from now on. Called on the main thread, within the runtime.
    pub fn listen() -> io::Result<Self> {
        let listening = Self {
            term: signal(SignalKind::terminate())?,
            int: signal(SignalKind::interrupt())?,
        };
        for s in STOP {
            // SAFETY: the action only stores into an atomic, which is allowed in a signal handler.
            unsafe {
                signal_hook_registry::register(s as i32, || SEEN.store(true, Ordering::Relaxed))
            }?;
        }
        STOP.into_iter().collect::<SigSet>().thread_unblock()?;
        Ok(listening)
    }

    /// Which signal it was.
    pub async fn recv(&mut self) -> &'static str {
        tokio::select! {
            _ = self.term.recv() => "SIGTERM",
            _ = self.int.recv() => "SIGINT",
        }
    }
}

/// Hold stop signals back on this thread. They stay pending over an `execve`.
pub fn hold_back() {
    if let Err(e) = STOP.into_iter().collect::<SigSet>().thread_block() {
        warn!(err = ?e, "stop signals could not be held back over the renewal");
    }
}

/// Give a stop signal this program has caught to the next one. After [`hold_back`], same thread.
pub fn pass_on() {
    if SEEN.load(Ordering::Relaxed) {
        let _ = raise(Signal::SIGTERM);
    }
}
