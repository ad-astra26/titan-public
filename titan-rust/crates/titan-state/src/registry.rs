//! registry — Boot-time creation of all kernel-owned shm slots.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use tracing::{debug, info, warn};

use crate::slot::{ShmStart, Slot, SlotIoError};
use crate::spec::{kernel_slots, SlotSpec};

/// Errors during registry boot.
#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    /// Failed to create or set permissions on the shm root directory.
    #[error("shm dir setup failed at {path}: {source}")]
    DirSetup {
        /// Directory path attempted.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },

    /// Failed to create one of the spec'd slots.
    #[error("slot creation failed for {slot_name}: {source}")]
    SlotCreate {
        /// Slot filename.
        slot_name: &'static str,
        /// Underlying slot error.
        source: SlotIoError,
    },

    /// Failed to create the symlink.
    #[error("symlink trinity_state.bin → self_162d.bin failed: {0}")]
    SymlinkFailed(std::io::Error),
}

/// Top-level registry handle. Holds the open `Slot` handles for kernel- created slots so the kernel boot path can
/// write initial values without re-opening.
pub struct SlotRegistry {
    /// Root shm directory (e.g. `/dev/shm/titan_T1/`).
    pub shm_dir: PathBuf,
    /// Open slot handles, one per kernel-created slot.
    pub slots: Vec<(SlotSpec, Slot)>,
}

impl SlotRegistry {
    /// The shm directory + every kernel-owned slot per `SLOT_SPECS`: replaced by empty ones at an ordinary boot, kept
    /// and continued when the kernel renewed itself.
    pub fn start(shm_dir: impl AsRef<Path>, how: ShmStart) -> Result<Self, RegistryError> {
        let shm_dir = shm_dir.as_ref().to_path_buf();

        // 1. Ensure shm_dir exists with mode 0700
        std::fs::create_dir_all(&shm_dir).map_err(|e| RegistryError::DirSetup {
            path: shm_dir.clone(),
            source: e,
        })?;
        std::fs::set_permissions(&shm_dir, std::fs::Permissions::from_mode(0o700)).map_err(
            |e| RegistryError::DirSetup {
                path: shm_dir.clone(),
                source: e,
            },
        )?;

        // 2. Create each kernel slot
        let mut slots = Vec::with_capacity(kernel_slots().count());
        for spec in kernel_slots() {
            let slot_path = shm_dir.join(spec.name);

            if spec.name == "fastbus.bin" {
                if how == ShmStart::Continue && slot_path.exists() {
                    continue; // the ring checks its own layout when it is attached
                }
                let _ = std::fs::remove_file(&slot_path);
                Self::create_raw_file(&slot_path, spec.fastbus_total_bytes())?;
                debug!(
                    slot = "fastbus.bin",
                    "created raw SPSC fastbus file"
                );
                continue;
            }

            let slot = Slot::start(&slot_path, spec.schema_version, spec.payload_bytes, how)
                .map_err(|source| RegistryError::SlotCreate {
                    slot_name: spec.name,
                    source,
                })?;
            slots.push((*spec, slot));
            debug!(slot = %spec.name, ?how, "shm slot ready");
        }

        // 3. Create symlink trinity_state.bin → self_162d.bin
        Self::create_d04_symlink(&shm_dir)?;

        info!(
            dir = ?shm_dir,
            kernel_slot_count = slots.len(),
            "shm slot registry initialized"
        );
        Ok(Self { shm_dir, slots })
    }

    /// Every slot in `shm_dir` that this program could not continue ([`Slot::fits`]). Writes nothing.
    pub fn misfits(shm_dir: impl AsRef<Path>) -> Vec<SlotIoError> {
        kernel_slots()
            .filter(|spec| spec.name != "fastbus.bin")
            .filter_map(|spec| {
                let path = shm_dir.as_ref().join(spec.name);
                Slot::fits(path, spec.schema_version, spec.payload_bytes).err()
            })
            .collect()
    }

    /// Allocate a flat zero-filled file of exact size, with mode 0600. Used for slots that do NOT use the universal
    /// triple-buffer header (currently only `fastbus.bin` — self-contained SPSC ring). Atomic via tmp + rename.
    fn create_raw_file(path: &Path, total_bytes: u64) -> Result<(), RegistryError> {
        use std::os::unix::fs::OpenOptionsExt as _;
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp_path = std::path::PathBuf::from(tmp);
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)
            .map_err(|e| RegistryError::SlotCreate {
                slot_name: "fastbus.bin",
                source: SlotIoError::Io {
                    path: tmp_path.clone(),
                    source: e,
                },
            })?;
        file.set_len(total_bytes)
            .map_err(|e| RegistryError::SlotCreate {
                slot_name: "fastbus.bin",
                source: SlotIoError::Io {
                    path: tmp_path.clone(),
                    source: e,
                },
            })?;
        drop(file);
        std::fs::rename(&tmp_path, path).map_err(|e| RegistryError::SlotCreate {
            slot_name: "fastbus.bin",
            source: SlotIoError::Io {
                path: path.to_path_buf(),
                source: e,
            },
        })?;
        Ok(())
    }

    /// Create the symlink. Per — transition only; deletes the symlink once consumers migrate to canonical name.
    pub fn create_d04_symlink(shm_dir: &Path) -> Result<(), RegistryError> {
        let canonical = shm_dir.join("self_162d.bin");
        let legacy = shm_dir.join("trinity_state.bin");

        // Sanity: canonical must exist (we create it before the symlink)
        if !canonical.exists() {
            return Err(RegistryError::SymlinkFailed(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "self_162d.bin missing — symlink target invalid",
            )));
        }

        // Remove stale symlink/file if present
        if legacy.exists() || legacy.is_symlink() {
            let _ = std::fs::remove_file(&legacy);
        }

        // Create relative symlink (self_162d.bin in same dir)
        std::os::unix::fs::symlink("self_162d.bin", &legacy)
            .map_err(RegistryError::SymlinkFailed)?;

        debug!(
            canonical = ?canonical,
            legacy = ?legacy,
            "D04 symlink created"
        );
        Ok(())
    }

    /// Returns a mutable handle to a kernel-created slot by its filename. Used by the kernel boot path to write
    /// initial values (e.g. circadian phase=0, π-heartbeat phase=0).
    pub fn slot_mut(&mut self, name: &str) -> Option<&mut Slot> {
        self.slots
            .iter_mut()
            .find(|(spec, _)| spec.name == name)
            .map(|(_, slot)| slot)
    }

    /// Number of kernel-created slots in the registry.
    pub fn count(&self) -> usize {
        self.slots.len()
    }

    /// Try to clean up: flush all slots + remove the shm directory. Used during graceful shutdown OR test teardown.
    /// Errors are logged but not returned (best-effort).
    pub fn cleanup(&self) {
        for (spec, slot) in &self.slots {
            if let Err(e) = slot.flush() {
                warn!(slot = %spec.name, err = ?e, "flush failed during cleanup");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tempdir() -> tempfile::TempDir {
        tempfile::tempdir().expect("tempdir")
    }

    #[test]
    fn create_all_creates_shm_dir() {
        let dir = tempdir();
        let shm_dir = dir.path().join("titan_T1");
        let _ = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        assert!(shm_dir.exists());
    }

    #[test]
    fn create_all_creates_16_kernel_slots() {
        let dir = tempdir();
        let shm_dir = dir.path().join("titan_T1");
        let registry = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        // fastbus.bin is excluded from the universal-slot count (raw SPSC ring,
        // no Slot handle held in registry.slots). All other kernel-created
        // slots count = KERNEL_CREATED_COUNT - 1.
        assert_eq!(registry.count(), crate::spec::KERNEL_CREATED_COUNT - 1);
    }

    #[test]
    fn create_all_creates_self_162d_with_correct_size() {
        let dir = tempdir();
        let shm_dir = dir.path().join("titan_T1");
        let _ = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        let path = shm_dir.join("self_162d.bin");
        let meta = std::fs::metadata(&path).unwrap();
        assert_eq!(meta.len(), 16 + 3 * (16 + 648)); // 16-byte fixed header + 3 × (16 buffer meta + 162 × float32)
    }

    #[test]
    fn create_all_creates_d04_symlink() {
        let dir = tempdir();
        let shm_dir = dir.path().join("titan_T1");
        let _ = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        let symlink = shm_dir.join("trinity_state.bin");
        let canonical = shm_dir.join("self_162d.bin");
        assert!(symlink.is_symlink());
        // Both paths should refer to the same file content
        let canonical_meta = std::fs::metadata(&canonical).unwrap();
        let symlink_meta = std::fs::metadata(&symlink).unwrap();
        assert_eq!(canonical_meta.len(), symlink_meta.len());
    }

    #[test]
    fn create_all_idempotent_unlinks_stale() {
        let dir = tempdir();
        let shm_dir = dir.path().join("titan_T1");
        // Create once
        let _ = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        // Tamper with one slot — write garbage
        let path = shm_dir.join("circadian.bin");
        std::fs::write(&path, b"garbage").unwrap();
        // Re-create — should unlink + recreate clean
        let registry = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        // fastbus.bin is excluded from the universal-slot count (raw SPSC ring,
        // no Slot handle held in registry.slots). All other kernel-created
        // slots count = KERNEL_CREATED_COUNT - 1.
        assert_eq!(registry.count(), crate::spec::KERNEL_CREATED_COUNT - 1);
        let meta = std::fs::metadata(&path).unwrap();
        assert_eq!(meta.len(), 16 + 3 * (16 + 12)); // 16-byte fixed header + 3 × (16 buffer meta + 12 circadian payload)
    }

    #[test]
    fn shm_dir_mode_0700() {
        let dir = tempdir();
        let shm_dir = dir.path().join("titan_T1");
        let _ = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        let mode = std::fs::metadata(&shm_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
    }

    #[test]
    fn slot_mut_finds_kernel_slot_by_name() {
        let dir = tempdir();
        let shm_dir = dir.path().join("titan_T1");
        let mut registry = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        let slot = registry.slot_mut("epoch_counter.bin");
        assert!(slot.is_some());
    }

    #[test]
    fn slot_mut_returns_none_for_python_managed() {
        let dir = tempdir();
        let shm_dir = dir.path().join("titan_T1");
        let mut registry = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        // neuromod_state is Python-managed; not in registry
        let slot = registry.slot_mut("neuromod_state.bin");
        assert!(slot.is_none());
    }

    #[test]
    fn write_to_kernel_slot_via_registry() {
        let dir = tempdir();
        let shm_dir = dir.path().join("titan_T1");
        let mut registry = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        let slot = registry.slot_mut("epoch_counter.bin").unwrap();
        let payload = 42u64.to_le_bytes();
        slot.write(&payload).unwrap();
        let read = slot.read().unwrap();
        assert_eq!(read, payload);
    }

    #[test]
    fn a_reader_opened_before_a_renewal_sees_what_is_written_after_it() {
        use std::os::unix::fs::MetadataExt;
        let dir = tempdir();
        let shm_dir = dir.path().join("titan_T1");
        let mut before = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        for (_, slot) in &mut before.slots {
            slot.write(&[1]).unwrap();
        }
        let readers: Vec<Slot> = before
            .slots
            .iter()
            .map(|(spec, _)| Slot::open(shm_dir.join(spec.name)).unwrap())
            .collect();
        let inode = |name: &str| std::fs::metadata(shm_dir.join(name)).unwrap().ino();
        let ring = inode("fastbus.bin");
        drop(before);

        let mut after = SlotRegistry::start(&shm_dir, ShmStart::Continue).unwrap();
        for (_, slot) in &mut after.slots {
            slot.write(&[2]).unwrap();
        }
        assert_eq!(readers.len(), crate::spec::KERNEL_CREATED_COUNT - 1);
        for reader in &readers {
            assert_eq!(reader.read().unwrap(), vec![2], "{:?}", reader.path());
        }
        assert_eq!(inode("fastbus.bin"), ring);
    }

    #[test]
    fn a_slot_of_another_layout_is_named_and_not_touched() {
        let dir = tempdir();
        let shm_dir = dir.path().join("titan_T1");
        let _ = SlotRegistry::start(&shm_dir, ShmStart::Fresh).unwrap();
        assert!(SlotRegistry::misfits(&shm_dir).is_empty());

        let path = shm_dir.join("circadian.bin");
        std::fs::remove_file(&path).unwrap();
        assert!(
            SlotRegistry::misfits(&shm_dir).is_empty(),
            "a new slot fits"
        );
        Slot::create(&path, 1, 999).unwrap().write(&[7]).unwrap();
        let misfits = SlotRegistry::misfits(&shm_dir);
        assert!(
            matches!(
                &misfits[..],
                [SlotIoError::CapacityMismatch { stored: 999, .. }]
            ),
            "{misfits:?}"
        );
        assert!(SlotRegistry::start(&shm_dir, ShmStart::Continue).is_err());
        assert_eq!(Slot::open(&path).unwrap().read().unwrap(), vec![7]);
    }
}
