//! persistence — L0 atomic-snapshot writer per + B11.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use titan_clocks::{CircadianClock, PiHeartbeat};
use titan_core::atomic_write::atomic_write;
use titan_core::constants::{
    DATA_BACKUP_RETENTION_GENERATIONS, KERNEL_SNAPSHOT_INTERVAL_S, SPEC_VERSION,
};

/// Errors during persistence operations.
#[derive(Debug, thiserror::Error)]
pub enum PersistenceError {
    /// I/O failure during snapshot read/write.
    #[error("persistence I/O at {path}: {source}")]
    Io {
        /// File path.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// Atomic-write failure.
    #[error("atomic_write: {0}")]
    AtomicWrite(String),
    /// msgpack codec failure.
    #[error("codec: {0}")]
    Codec(String),
}

/// L0 snapshot wire format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L0Snapshot {
    /// version this snapshot was written under (for forward-compat).
    pub spec_version: String,
    /// Monotonic boot counter (incremented on every kernel start).
    pub boot_generation: u64,
    /// Wall-clock timestamp of the snapshot.
    pub snapshot_ts: f64,
    /// Last circadian phase (0..1).
    pub circadian_phase: f32,
    /// Last π-heartbeat phase (0..1).
    pub pi_heartbeat_phase: f32,
    /// KERNEL_EPOCH_TICK epoch_id to continue from: the last one after a normal stop, ahead of it while running
    /// ([`SNAPSHOT_BEAT_LEAD`]).
    pub last_epoch_id: u64,
    /// π-heartbeat pulse_count.
    pub pulse_count: u64,
    /// Number of supervised children currently registered.
    pub supervised_child_count: u32,
}

impl L0Snapshot {
    /// New default snapshot (boot_generation=0, all phases=0).
    pub fn new(spec_version: impl Into<String>) -> Self {
        Self {
            spec_version: spec_version.into(),
            boot_generation: 0,
            snapshot_ts: 0.0,
            circadian_phase: 0.0,
            pi_heartbeat_phase: 0.0,
            last_epoch_id: 0,
            pulse_count: 0,
            supervised_child_count: 0,
        }
    }

    /// Encode to msgpack bytes.
    pub fn encode(&self) -> Result<Vec<u8>, PersistenceError> {
        rmp_serde::to_vec(self).map_err(|e| PersistenceError::Codec(e.to_string()))
    }

    /// Decode from msgpack bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, PersistenceError> {
        rmp_serde::from_slice(bytes).map_err(|e| PersistenceError::Codec(e.to_string()))
    }
}

/// Try to load the L0 snapshot from disk. Falls back to `.bak` then `.bak.prev` on integrity failure.
pub fn load_or_default(path: &Path) -> Result<Option<L0Snapshot>, PersistenceError> {
    for candidate in [
        path.to_path_buf(),
        path.with_extension(format!(
            "{}.bak",
            path.extension().and_then(|s| s.to_str()).unwrap_or("bin")
        )),
    ] {
        if !candidate.exists() {
            continue;
        }
        match std::fs::read(&candidate) {
            Ok(bytes) => match L0Snapshot::decode(&bytes) {
                Ok(snap) => {
                    debug!(path = ?candidate, "L0 snapshot loaded");
                    return Ok(Some(snap));
                }
                Err(e) => {
                    warn!(err = %e, path = ?candidate, "L0 snapshot corrupt; trying next");
                }
            },
            Err(e) => {
                warn!(err = %e, path = ?candidate, "L0 snapshot read failed; trying next");
            }
        }
    }
    Ok(None)
}

/// Atomic-write a snapshot with N-generation backups.
pub fn write_snapshot(path: &Path, snapshot: &L0Snapshot) -> Result<(), PersistenceError> {
    let bytes = snapshot.encode()?;
    atomic_write(path, &bytes, DATA_BACKUP_RETENTION_GENERATIONS as usize)
        .map_err(|e| PersistenceError::AtomicWrite(format!("{e:?}")))
}

/// How far ahead of the clock the beat is saved while the kernel runs: ~3 s at 3 beats a second, over a save
/// every second. A kernel that dies between two saves then continues past every beat it used. A normal stop saves
/// the exact beat.
pub const SNAPSHOT_BEAT_LEAD: u64 = 10;

/// The kernel's clocks: started from the last snapshot, ticked by their loops, saved from here.
#[derive(Clone)]
pub struct KernelClocks {
    /// π-heartbeat (`pi_heartbeat.bin`, `epoch_counter.bin`).
    pub pi: Arc<Mutex<PiHeartbeat>>,
    /// Circadian (`circadian.bin`).
    pub circadian: Arc<Mutex<CircadianClock>>,
    boot_generation: u64,
}

impl KernelClocks {
    /// Continue from `prev`; a first boot starts at zero.
    pub fn continue_from(prev: Option<&L0Snapshot>) -> Self {
        let first = L0Snapshot::new("");
        let p = prev.unwrap_or(&first);
        Self {
            pi: Arc::new(Mutex::new(PiHeartbeat::with_state(
                p.pulse_count,
                p.last_epoch_id,
                p.pi_heartbeat_phase,
            ))),
            circadian: Arc::new(Mutex::new(CircadianClock::with_phase(p.circadian_phase))),
            boot_generation: p.boot_generation + 1,
        }
    }

    /// Go on from exactly `state` in the same boot (a renewal, not a start).
    pub fn renewed(state: &L0Snapshot) -> Self {
        Self {
            boot_generation: state.boot_generation,
            ..Self::continue_from(Some(state))
        }
    }

    /// This boot's number.
    pub fn boot_generation(&self) -> u64 {
        self.boot_generation
    }

    /// The state to continue from, `lead` beats ahead of the clock.
    pub fn snapshot(&self, lead: u64) -> L0Snapshot {
        let pi = self.pi.lock();
        L0Snapshot {
            boot_generation: self.boot_generation,
            snapshot_ts: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0.0, |d| d.as_secs_f64()),
            circadian_phase: self.circadian.lock().state().phase,
            pi_heartbeat_phase: pi.phase(),
            last_epoch_id: pi.epoch_id() + lead,
            pulse_count: pi.pulse_count() + lead,
            ..L0Snapshot::new(SPEC_VERSION)
        }
    }
}

/// Save the clocks every `KERNEL_SNAPSHOT_INTERVAL_S` (1 Hz, + B11), beats [`SNAPSHOT_BEAT_LEAD`] ahead, until
/// shutdown. The exact last state is saved by the kernel once the clocks have stopped.
pub async fn run_snapshot_loop(path: PathBuf, clocks: KernelClocks, shutdown: CancellationToken) {
    let mut interval = tokio::time::interval(std::time::Duration::from_secs_f64(
        KERNEL_SNAPSHOT_INTERVAL_S,
    ));

    loop {
        tokio::select! {
            _ = interval.tick() => {
                if let Err(e) = write_snapshot(&path, &clocks.snapshot(SNAPSHOT_BEAT_LEAD)) {
                    warn!(err = ?e, path = ?path, "L0 snapshot write failed");
                }
            }
            _ = shutdown.cancelled() => {
                debug!("L0 snapshot loop: shutdown received");
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_round_trip() {
        let s1 = L0Snapshot {
            spec_version: "0.1.2".into(),
            boot_generation: 42,
            snapshot_ts: 1714408800.0,
            circadian_phase: 0.5,
            pi_heartbeat_phase: 0.25,
            last_epoch_id: 1000,
            pulse_count: 1500,
            supervised_child_count: 3,
        };
        let bytes = s1.encode().unwrap();
        let s2 = L0Snapshot::decode(&bytes).unwrap();
        assert_eq!(s2.boot_generation, 42);
        assert_eq!(s2.last_epoch_id, 1000);
        assert_eq!(s2.spec_version, "0.1.2");
    }

    #[test]
    fn write_snapshot_creates_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("l0_snapshot.bin");
        let s = L0Snapshot::new("0.1.2");
        write_snapshot(&path, &s).unwrap();
        assert!(path.exists());
    }

    #[test]
    fn load_or_default_reads_back_what_we_wrote() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("l0_snapshot.bin");
        let mut s = L0Snapshot::new("0.1.2");
        s.boot_generation = 7;
        s.last_epoch_id = 999;
        write_snapshot(&path, &s).unwrap();

        let loaded = load_or_default(&path).unwrap().unwrap();
        assert_eq!(loaded.boot_generation, 7);
        assert_eq!(loaded.last_epoch_id, 999);
    }

    #[test]
    fn load_or_default_returns_none_if_missing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("does_not_exist.bin");
        let result = load_or_default(&path).unwrap();
        assert!(result.is_none());
    }
}
