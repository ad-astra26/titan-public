//! spec — Declarative slot specifications mirroring

use titan_core::constants::*;

/// Who creates the slot file at boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotCreator {
    /// `titan-kernel-rs` creates this slot at boot per B3 step.
    Kernel,
    /// `titan-trinity-rs` substrate creates this slot ( onward).
    Substrate,
    /// `titan-unified-spirit-rs` creates this slot ( onward).
    UnifiedSpirit,
    /// Created lazily by a Python sensor refresh task in `titan_HCL`.
    PythonSensorRefresh,
    /// Created lazily by a named Python L2/L3 module.
    PythonModule(&'static str),
}

/// One slot specification.
#[derive(Debug, Clone, Copy)]
pub struct SlotSpec {
    /// Filename within `/dev/shm/titan_<id>/` (e.g. `"self_162d.bin"`).
    pub name: &'static str,
    /// Per-slot schema version constant.
    pub schema_version: u32,
    /// Payload size in bytes (`0` = variable; `max_payload_bytes` is the cap).
    pub payload_bytes: u32,
    /// Maximum payload size (for variable-size slots like `cgn_live_weights`).
    pub max_payload_bytes: u32,
    /// Who creates the file at boot.
    pub creator: SlotCreator,
    /// Documentation: who is the canonical writer (single-writer per slot).
    pub writer: &'static str,
}

impl SlotSpec {
    /// Total bytes for the `fastbus.bin` self-contained SPSC ring file. Per: fastbus.bin is EXCLUDED from the
    /// universal triple-buffer header — it is a flat file with the titan-fastbus crate's own ring header at offset 24
    /// + ring slots, sized by `FASTBUS_FILE_TOTAL_BYTES` (currently 262232 = 24 legacy prefix + 64 ring header + 1024
    /// × 256-byte slots).
    pub fn fastbus_total_bytes(&self) -> u64 {
        24 + self.payload_bytes as u64
    }
}

/// All shm slots per + sensor caches.
pub const SLOT_SPECS: &[SlotSpec] = &[
    // ── Tensor slots (kernel creates; daemons + L2 read+write) ──────────
    SlotSpec {
        name: "self_162d.bin",
        schema_version: SELF_162D_SCHEMA_VERSION as u32,
        payload_bytes: 162 * 4, // 162 × float32 LE = 648
        max_payload_bytes: 162 * 4,
        creator: SlotCreator::Kernel,
        writer: "titan-unified-spirit-rs",
    },
    SlotSpec {
        name: "inner_body_5d.bin",
        schema_version: INNER_BODY_5D_SCHEMA_VERSION as u32,
        payload_bytes: 5 * 4,
        max_payload_bytes: 5 * 4,
        creator: SlotCreator::Kernel,
        writer: "titan-inner-body-rs",
    },
    SlotSpec {
        name: "inner_mind_15d.bin",
        schema_version: INNER_MIND_15D_SCHEMA_VERSION as u32,
        payload_bytes: 15 * 4,
        max_payload_bytes: 15 * 4,
        creator: SlotCreator::Kernel,
        writer: "titan-inner-mind-rs",
    },
    SlotSpec {
        name: "inner_spirit_45d.bin",
        schema_version: INNER_SPIRIT_45D_SCHEMA_VERSION as u32,
        payload_bytes: 45 * 4,
        max_payload_bytes: 45 * 4,
        creator: SlotCreator::Kernel,
        writer: "titan-inner-spirit-rs",
    },
    SlotSpec {
        name: "outer_body_5d.bin",
        schema_version: OUTER_BODY_5D_SCHEMA_VERSION as u32,
        payload_bytes: 5 * 4,
        max_payload_bytes: 5 * 4,
        creator: SlotCreator::Kernel,
        writer: "titan-outer-body-rs",
    },
    SlotSpec {
        name: "outer_mind_15d.bin",
        schema_version: OUTER_MIND_15D_SCHEMA_VERSION as u32,
        payload_bytes: 15 * 4,
        max_payload_bytes: 15 * 4,
        creator: SlotCreator::Kernel,
        writer: "titan-outer-mind-rs",
    },
    SlotSpec {
        name: "outer_spirit_45d.bin",
        schema_version: OUTER_SPIRIT_45D_SCHEMA_VERSION as u32,
        payload_bytes: 45 * 4,
        max_payload_bytes: 45 * 4,
        creator: SlotCreator::Kernel,
        writer: "titan-outer-spirit-rs",
    },
    SlotSpec {
        name: "topology_30d.bin",
        schema_version: TOPOLOGY_30D_SCHEMA_VERSION as u32,
        payload_bytes: 30 * 4,
        max_payload_bytes: 30 * 4,
        creator: SlotCreator::Kernel,
        writer: "titan-trinity-rs",
    },
    SlotSpec {
        name: "unified_spirit_132d.bin",
        schema_version: UNIFIED_SPIRIT_132D_SCHEMA_VERSION as u32,
        payload_bytes: 132 * 4,
        max_payload_bytes: 132 * 4,
        creator: SlotCreator::Kernel,
        writer: "titan-unified-spirit-rs",
    },
    SlotSpec {
        name: "resonance_metadata.bin",
        schema_version: RESONANCE_METADATA_SCHEMA_VERSION as u32,
        payload_bytes: RESONANCE_METADATA_MAX_BYTES as u32,
        max_payload_bytes: RESONANCE_METADATA_MAX_BYTES as u32,
        creator: SlotCreator::Kernel,
        writer: "titan-unified-spirit-rs",
    },
    SlotSpec {
        name: "unified_spirit_metadata.bin",
        schema_version: UNIFIED_SPIRIT_METADATA_SCHEMA_VERSION as u32,
        payload_bytes: UNIFIED_SPIRIT_METADATA_MAX_BYTES as u32,
        max_payload_bytes: UNIFIED_SPIRIT_METADATA_MAX_BYTES as u32,
        creator: SlotCreator::Kernel,
        writer: "titan-unified-spirit-rs",
    },
    SlotSpec {
        name: "filter_down_state.bin",
        schema_version: FILTER_DOWN_STATE_SCHEMA_VERSION as u32,
        payload_bytes: FILTER_DOWN_STATE_MAX_BYTES as u32,
        max_payload_bytes: FILTER_DOWN_STATE_MAX_BYTES as u32,
        creator: SlotCreator::Kernel,
        writer: "titan-unified-spirit-rs",
    },
    // ── Control + state slots (kernel writes) ─────────────────────────────
    SlotSpec {
        name: "epoch_counter.bin",
        schema_version: EPOCH_COUNTER_SCHEMA_VERSION as u32,
        payload_bytes: 8, // 1 × uint64 LE
        max_payload_bytes: 8,
        creator: SlotCreator::Kernel,
        writer: "titan-kernel-rs",
    },
    SlotSpec {
        name: "circadian.bin",
        schema_version: CIRCADIAN_SCHEMA_VERSION as u32,
        payload_bytes: 12, // f32 phase + f32 day_progress + f32 reserved
        max_payload_bytes: 12,
        creator: SlotCreator::Kernel,
        writer: "titan-kernel-rs",
    },
    SlotSpec {
        name: "pi_heartbeat.bin",
        schema_version: PI_HEARTBEAT_SCHEMA_VERSION as u32,
        payload_bytes: 12, // f32 phase + uint64 pulse_count
        max_payload_bytes: 12,
        creator: SlotCreator::Kernel,
        writer: "titan-kernel-rs",
    },
    SlotSpec {
        name: "sphere_clocks.bin",
        schema_version: SPHERE_CLOCKS_SCHEMA_VERSION as u32,
        payload_bytes: 6 * 7 * 4, // 6 clocks × 7 fields × float32 = 168
        max_payload_bytes: 6 * 7 * 4,
        creator: SlotCreator::Kernel,
        writer: "titan-trinity-rs",
    },
    SlotSpec {
        name: "chi_state.bin",
        schema_version: CHI_STATE_SCHEMA_VERSION as u32,
        payload_bytes: 6 * 4, // 6 × float32
        max_payload_bytes: 6 * 4,
        creator: SlotCreator::Kernel,
        writer: "titan-trinity-rs",
    },
    SlotSpec {
        name: "identity.bin",
        schema_version: IDENTITY_SCHEMA_VERSION as u32,
        payload_bytes: 96, // 32 + 32 + 32
        max_payload_bytes: 96,
        creator: SlotCreator::Kernel,
        writer: "titan-kernel-rs",
    },
    SlotSpec {
        name: "fastbus.bin",
        schema_version: FASTBUS_SCHEMA_VERSION as u32,
        // 64-byte ring header + 1024 × 256-byte slots = 262208 bytes
        payload_bytes: FASTBUS_HEADER_BYTES as u32
            + (FASTBUS_RING_CAPACITY_SLOTS as u32 * FASTBUS_SLOT_BYTES as u32),
        max_payload_bytes: FASTBUS_HEADER_BYTES as u32
            + (FASTBUS_RING_CAPACITY_SLOTS as u32 * FASTBUS_SLOT_BYTES as u32),
        creator: SlotCreator::Kernel,
        writer: "titan-trinity-rs",
    },
    // ── Domain registry (created lazily by Python modules; documented here for arch_map) ──
    SlotSpec {
        name: "neuromod_state.bin",
        schema_version: NEUROMOD_SCHEMA_VERSION as u32,
        payload_bytes: 6 * 4, // 6 neuromods × float32
        max_payload_bytes: 6 * 4,
        creator: SlotCreator::PythonModule("neuromod_module"),
        writer: "neuromod_module",
    },
    SlotSpec {
        name: "titanvm_registers.bin",
        schema_version: TITANVM_REGISTERS_SCHEMA_VERSION as u32,
        payload_bytes: 11 * 4 * 4, // 11 NS programs × 4 fields × float32 = 176
        max_payload_bytes: 11 * 4 * 4,
        creator: SlotCreator::PythonModule("ns_module"),
        writer: "ns_module",
    },
    SlotSpec {
        name: "hormonal_state.bin",
        schema_version: HORMONAL_STATE_SCHEMA_VERSION as u32,
        payload_bytes: 11 * 4 * 4, // 11 hormones × 4 fields × float32 = 176
        max_payload_bytes: 11 * 4 * 4,
        creator: SlotCreator::PythonModule("hormonal_module"),
        writer: "hormonal_module",
    },
    // ── Sensor cache slots (Python sensor refresh tasks write; Rust daemons read) ──
    SlotSpec {
        name: "sensor_cache_inner_body.bin",
        schema_version: 1,
        payload_bytes: 0, // variable
        max_payload_bytes: 4096,
        creator: SlotCreator::PythonSensorRefresh,
        writer: "python_inner_body_sensor_refresh",
    },
    SlotSpec {
        name: "sensor_cache_inner_mind.bin",
        schema_version: 1,
        payload_bytes: 0,
        max_payload_bytes: 4096,
        creator: SlotCreator::PythonSensorRefresh,
        writer: "python_inner_mind_sensor_refresh",
    },
    SlotSpec {
        name: "sensor_cache_outer_body.bin",
        schema_version: 1,
        payload_bytes: 0,
        max_payload_bytes: OUTER_SENSOR_CACHE_BODY_MAX_BYTES as u32,
        creator: SlotCreator::PythonSensorRefresh,
        writer: "python_outer_body_sensor_refresh",
    },
    SlotSpec {
        name: "sensor_cache_outer_mind.bin",
        schema_version: 1,
        payload_bytes: 0,
        max_payload_bytes: OUTER_SENSOR_CACHE_MIND_MAX_BYTES as u32,
        creator: SlotCreator::PythonSensorRefresh,
        writer: "python_outer_mind_sensor_refresh",
    },
    SlotSpec {
        name: "sensor_cache_outer_spirit.bin",
        schema_version: 1,
        payload_bytes: 0,
        max_payload_bytes: OUTER_SENSOR_CACHE_SPIRIT_MAX_BYTES as u32,
        creator: SlotCreator::PythonSensorRefresh,
        writer: "python_outer_spirit_sensor_refresh",
    },
];

/// Number of slots that the kernel creates at boot (per B3).
pub const KERNEL_CREATED_COUNT: usize = 19;

/// Total slot count across all creators.
pub const TOTAL_SLOT_COUNT: usize = 27;

/// Iterate over slots whose creator is `Kernel` — used by `SlotRegistry::create_all`.
pub fn kernel_slots() -> impl Iterator<Item = &'static SlotSpec> {
    SLOT_SPECS
        .iter()
        .filter(|s| matches!(s.creator, SlotCreator::Kernel))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_count_matches_constant() {
        assert_eq!(SLOT_SPECS.len(), TOTAL_SLOT_COUNT);
    }

    #[test]
    fn kernel_slot_count_matches_constant() {
        assert_eq!(kernel_slots().count(), KERNEL_CREATED_COUNT);
    }

    #[test]
    fn self_162d_byte_layout_matches_spec_7_1() {
        // 162 × float32 LE = 648 payload bytes
        let spec = SLOT_SPECS
            .iter()
            .find(|s| s.name == "self_162d.bin")
            .unwrap();
        assert_eq!(spec.payload_bytes, 648);
    }

    #[test]
    fn fastbus_size_matches_spec_9_2() {
        // 64B header + 1024 × 256B = 262208 bytes total payload
        let spec = SLOT_SPECS.iter().find(|s| s.name == "fastbus.bin").unwrap();
        assert_eq!(spec.payload_bytes, 262208);
    }

    #[test]
    fn identity_slot_is_sacred_size() {
        // identity.bin = 96 bytes (32 titan_id + 32 maker + 32 nonce)
        let spec = SLOT_SPECS
            .iter()
            .find(|s| s.name == "identity.bin")
            .unwrap();
        assert_eq!(spec.payload_bytes, 96);
        assert_eq!(spec.creator, SlotCreator::Kernel);
    }

    #[test]
    fn cgn_slot_not_in_titan_state_specs() {
        // Per + PLAN chunk C2-3: cgn_live_weights lives
        // titan-cgn, NOT here. Verifies architectural separation.
        assert!(!SLOT_SPECS.iter().any(|s| s.name.contains("cgn")));
    }

    #[test]
    fn no_kernel_slot_has_zero_payload() {
        // Variable-size (payload_bytes=0) slots must NOT be kernel-created
        // — the kernel allocates exact byte counts at boot. Variable slots
        // are Python-managed (sensor caches, cgn_live_weights).
        for spec in kernel_slots() {
            assert_ne!(
                spec.payload_bytes, 0,
                "kernel-created slot {} has zero payload_bytes",
                spec.name
            );
        }
    }

    #[test]
    fn schema_versions_started_at_v1_and_only_bump_intentionally() {
        const KNOWN_BUMPED: &[(&str, u32)] = &[("neuromod_state.bin", 2)];
        for spec in SLOT_SPECS.iter() {
            let expected = KNOWN_BUMPED
                .iter()
                .find(|(n, _)| *n == spec.name)
                .map(|(_, v)| *v)
                .unwrap_or(1);
            assert_eq!(
                spec.schema_version, expected,
                "{} schema_version should be {} (check Changelog)",
                spec.name, expected
            );
        }
    }
}
