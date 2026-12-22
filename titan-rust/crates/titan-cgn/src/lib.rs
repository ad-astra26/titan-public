//! titan-cgn — CGN slot lifecycle for Titan microkernel.
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

use std::path::{Path, PathBuf};

use tracing::info;

use titan_core::constants::CGN_LIVE_WEIGHTS_SCHEMA_VERSION;
use titan_state::{ShmStart, Slot, SlotIoError};

/// Maximum payload bytes for `cgn_live_weights.bin` per (variable, ≤ 256 KB; typical 40–50 KB).
pub const CGN_LIVE_WEIGHTS_MAX_BYTES: u32 = 262144;

/// Filename of the lone CGN slot kernel creates.
pub const CGN_LIVE_WEIGHTS_FILENAME: &str = "cgn_live_weights.bin";

/// Errors during CGN slot creation.
#[derive(Debug, thiserror::Error)]
pub enum CgnError {
    /// Slot creation failed.
    #[error("cgn_live_weights.bin creation failed at {path}: {source}")]
    SlotCreate {
        /// Slot path.
        path: PathBuf,
        /// Underlying slot error.
        source: SlotIoError,
    },
}

/// The `cgn_live_weights.bin` slot in `shm_dir`: an empty one at an ordinary boot, the existing one (with its
/// weights) when the kernel renewed itself.
pub fn start_cgn_live_weights(shm_dir: impl AsRef<Path>, how: ShmStart) -> Result<Slot, CgnError> {
    let path = shm_dir.as_ref().join(CGN_LIVE_WEIGHTS_FILENAME);

    let slot = Slot::start(
        &path,
        CGN_LIVE_WEIGHTS_SCHEMA_VERSION as u32,
        CGN_LIVE_WEIGHTS_MAX_BYTES,
        how,
    )
    .map_err(|source| CgnError::SlotCreate {
        path: path.clone(),
        source,
    })?;

    info!(
        path = ?path,
        capacity_bytes = CGN_LIVE_WEIGHTS_MAX_BYTES,
        "cgn_live_weights slot initialized"
    );

    Ok(slot)
}

/// Could this program continue the weights slot in `shm_dir`? Writes nothing.
pub fn cgn_live_weights_fit(shm_dir: impl AsRef<Path>) -> Result<(), SlotIoError> {
    Slot::fits(
        shm_dir.as_ref().join(CGN_LIVE_WEIGHTS_FILENAME),
        CGN_LIVE_WEIGHTS_SCHEMA_VERSION as u32,
        CGN_LIVE_WEIGHTS_MAX_BYTES,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tempdir() -> tempfile::TempDir {
        tempfile::tempdir().expect("tempdir")
    }

    #[test]
    fn creates_cgn_live_weights_slot() {
        let dir = tempdir();
        std::fs::create_dir_all(dir.path()).unwrap();
        let slot = start_cgn_live_weights(dir.path(), ShmStart::Fresh).unwrap();
        let path = dir.path().join(CGN_LIVE_WEIGHTS_FILENAME);
        assert!(path.exists());
        let meta = std::fs::metadata(&path).unwrap();
        // 16-byte fixed header + 3 × (16-byte buffer meta + 256 KB max payload)
        assert_eq!(
            meta.len(),
            16 + 3 * (16 + CGN_LIVE_WEIGHTS_MAX_BYTES as u64)
        );
        let _ = slot;
    }

    #[test]
    fn cgn_slot_schema_version_matches_constant() {
        let dir = tempdir();
        let slot = start_cgn_live_weights(dir.path(), ShmStart::Fresh).unwrap();
        let h = slot.header();
        assert_eq!(h.schema_version, CGN_LIVE_WEIGHTS_SCHEMA_VERSION as u32);
    }

    #[test]
    fn idempotent_unlinks_stale() {
        let dir = tempdir();
        // Create a stale file at the path
        let path = dir.path().join(CGN_LIVE_WEIGHTS_FILENAME);
        std::fs::write(&path, b"stale").unwrap();
        // Re-create — should unlink + recreate clean
        let slot = start_cgn_live_weights(dir.path(), ShmStart::Fresh).unwrap();
        let meta = std::fs::metadata(&path).unwrap();
        assert_eq!(
            meta.len(),
            16 + 3 * (16 + CGN_LIVE_WEIGHTS_MAX_BYTES as u64)
        );
        let _ = slot;
    }

    #[test]
    fn cgn_slot_writable_within_capacity() {
        let dir = tempdir();
        let mut slot = start_cgn_live_weights(dir.path(), ShmStart::Fresh).unwrap();
        let payload = vec![0xAB; 50 * 1024]; // 50 KB typical
        slot.write(&payload).unwrap();
        let read = slot.read().unwrap();
        assert_eq!(read, payload);
    }

    #[test]
    fn cgn_slot_rejects_oversized_payload() {
        let dir = tempdir();
        let mut slot = start_cgn_live_weights(dir.path(), ShmStart::Fresh).unwrap();
        let too_big = vec![0u8; (CGN_LIVE_WEIGHTS_MAX_BYTES + 1) as usize];
        let result = slot.write(&too_big);
        assert!(matches!(result, Err(SlotIoError::PayloadTooLarge { .. })));
    }
}
