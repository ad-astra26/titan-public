//! sensor_cache_read — outer-daemon sensor cache reader.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use titan_state::Slot;

use crate::error::DaemonError;

/// Outcome of a sensor cache read.
#[derive(Debug, Clone)]
pub enum SensorCacheRead {
    /// Cache is fresh (`now - wall_ns < stale_threshold_s`). Payload is msgpack-encoded raw bytes — caller decodes
    /// per its own schema (e.g. [`OuterBodySources`] / [`OuterMindSources`] / [`OuterSpiritSources`]).
    Fresh {
        /// msgpack-encoded source dict (length ≤ slot's max payload).
        payload: Vec<u8>,
        /// Age of the cache when read, in seconds.
        age_s: f64,
        /// Cache's last-write wall clock (nanoseconds since UNIX epoch).
        wall_ns: u64,
    },
    /// Cache is past the stale threshold (Python sidecar likely crashed or is far behind). Daemon falls back to last-
    /// known.
    Stale {
        /// Age of the cache when read, in seconds (greater than threshold).
        age_s: f64,
        /// Cache's last-write wall clock.
        wall_ns: u64,
    },
    /// Slot file does not exist yet (cold boot before sidecar's first write).
    Missing,
}

/// Read a variable-size msgpack-encoded sensor cache slot, applying the staleness threshold.
pub fn read_sensor_cache(
    slot_path: impl AsRef<Path>,
    stale_threshold_s: f64,
) -> Result<SensorCacheRead, DaemonError> {
    let path = slot_path.as_ref();
    if !path.exists() {
        return Ok(SensorCacheRead::Missing);
    }
    let slot = Slot::open(path).map_err(|source| DaemonError::ShmOpen { source })?;
    // wall_ns lives in per-buffer metadata, not the fixed header.
    // read_with_meta returns (payload, wall_ns) atomically with the publish.
    let (payload, wall_ns) = slot
        .read_with_meta()
        .map_err(|source| DaemonError::ShmRead { source })?;
    let now_ns = current_wall_ns();
    let age_s = age_seconds(now_ns, wall_ns);
    if age_s > stale_threshold_s {
        Ok(SensorCacheRead::Stale { age_s, wall_ns })
    } else {
        Ok(SensorCacheRead::Fresh {
            payload,
            age_s,
            wall_ns,
        })
    }
}

/// Return the current wall clock as nanoseconds since UNIX epoch. Mirrors Python's `time.time_ns()` so wall_ns is
/// comparable across the language boundary.
pub fn current_wall_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// Compute age in seconds, returning 0.0 when `now < wall_ns` (clock skew across writer/reader processes —
/// extremely rare on a single host, but be defensive).
pub fn age_seconds(now_ns: u64, wall_ns: u64) -> f64 {
    if now_ns <= wall_ns {
        return 0.0;
    }
    (now_ns - wall_ns) as f64 / 1.0e9
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a tmp slot file with the given payload. Returns the slot's path (in a tempdir kept alive by the caller).
    /// Uses `Slot::create(path, schema_version, max_payload_bytes)` per the titan-state API; the actual write payload
    /// may be ≤ max_payload_bytes.
    fn make_slot_with(
        dir: &tempfile::TempDir,
        name: &str,
        max_payload: u32,
        payload: &[u8],
    ) -> std::path::PathBuf {
        let path = dir.path().join(format!("{}.bin", name));
        let mut slot = Slot::create(&path, 1u32, max_payload).unwrap();
        slot.write(payload).unwrap();
        path
    }

    #[test]
    fn missing_slot_returns_missing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("does_not_exist.bin");
        let result = read_sensor_cache(&path, 30.0).unwrap();
        assert!(matches!(result, SensorCacheRead::Missing));
    }

    #[test]
    fn fresh_slot_returns_payload() {
        let dir = tempfile::tempdir().unwrap();
        let payload = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x42];
        let path = make_slot_with(&dir, "sensor_cache_outer_body", 8192, &payload);

        let result = read_sensor_cache(&path, 30.0).unwrap();
        match result {
            SensorCacheRead::Fresh {
                payload: got,
                age_s,
                wall_ns,
            } => {
                assert_eq!(got, payload);
                assert!(age_s >= 0.0);
                assert!(age_s < 1.0, "fresh slot age {}s should be < 1s", age_s);
                assert!(wall_ns > 0);
            }
            other => panic!("expected Fresh, got {:?}", other),
        }
    }

    #[test]
    fn empty_payload_is_fresh() {
        let dir = tempfile::tempdir().unwrap();
        let path = make_slot_with(&dir, "sensor_cache_outer_body", 8192, &[]);
        let result = read_sensor_cache(&path, 30.0).unwrap();
        assert!(matches!(result, SensorCacheRead::Fresh { .. }));
    }

    #[test]
    fn stale_threshold_zero_always_stale() {
        let dir = tempfile::tempdir().unwrap();
        let path = make_slot_with(&dir, "sensor_cache_outer_mind", 8192, &[0x01, 0x02]);
        // threshold of 0 ⇒ ANY positive age is stale (microsecond-scale)
        // Some test hosts may report exactly 0 for sub-microsecond ages;
        // sleep briefly to ensure age > 0.
        std::thread::sleep(std::time::Duration::from_millis(2));
        let result = read_sensor_cache(&path, 0.0).unwrap();
        assert!(
            matches!(result, SensorCacheRead::Stale { .. }),
            "expected Stale with threshold=0 + 2ms age, got {:?}",
            result,
        );
    }

    #[test]
    fn age_seconds_zero_when_now_le_wall() {
        assert_eq!(age_seconds(0, 100), 0.0);
        assert_eq!(age_seconds(100, 100), 0.0);
        assert_eq!(age_seconds(99, 100), 0.0); // clock skew defensive
    }

    #[test]
    fn age_seconds_positive_difference() {
        // 1 second = 1_000_000_000 ns
        assert!((age_seconds(2_000_000_000, 1_000_000_000) - 1.0).abs() < 1e-9);
        // 0.5 s
        assert!((age_seconds(1_500_000_000, 1_000_000_000) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn current_wall_ns_is_positive_and_recent() {
        let ns = current_wall_ns();
        let early_2026_ns: u64 = 1_767_225_600 * 1_000_000_000;
        assert!(ns > early_2026_ns, "wall_ns {} too early", ns);
    }
}
