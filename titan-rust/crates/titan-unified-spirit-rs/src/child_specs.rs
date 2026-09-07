//! child_specs — 6 trinity daemon `ChildSpec` definitions for unified-spirit's supervisor (C4-4).

use titan_core::supervisor::{ChildSpec, Dependency};

/// Default max-age (seconds) for sensor_cache slot freshness checks per shm slot dep — generous to allow Python
/// sidecar warm-up.
const SENSOR_CACHE_MAX_AGE_S: f32 = 30.0;
/// Default max-age (seconds) for topology slot freshness — body cycle is ~1.15s, so 5s allows substantial
/// cushion.
const TOPOLOGY_MAX_AGE_S: f32 = 5.0;

/// Canonical 6-daemon name set Order is `(inner|outer) × (body|mind|spirit)`.
pub const DAEMON_NAMES: [&str; 6] = [
    "titan-inner-body-rs",
    "titan-inner-mind-rs",
    "titan-inner-spirit-rs",
    "titan-outer-body-rs",
    "titan-outer-mind-rs",
    "titan-outer-spirit-rs",
];

/// Build the 6 trinity daemon `ChildSpec` instances. Each carries the canonical dependency set per daemon rows.
pub fn build_daemon_specs() -> Vec<ChildSpec> {
    DAEMON_NAMES.iter().map(|&n| build_daemon_spec(n)).collect()
}

/// Build one ChildSpec by canonical daemon name.
pub fn build_daemon_spec(name: &str) -> ChildSpec {
    let is_body_or_mind = matches!(
        name,
        "titan-inner-body-rs"
            | "titan-inner-mind-rs"
            | "titan-outer-body-rs"
            | "titan-outer-mind-rs"
    );
    let cache_file = sensor_cache_filename(name);

    let mut spec = ChildSpec::new(name)
        .with_dependency(
            Dependency::critical_shm_slot(cache_file.clone(), SENSOR_CACHE_MAX_AGE_S).soft(),
        );

    if is_body_or_mind {
        spec = spec.with_dependency(
            Dependency::critical_shm_slot("topology_30d.bin", TOPOLOGY_MAX_AGE_S).soft(),
        );
    }

    spec
}

/// Map daemon name to its `sensor_cache_*.bin` slot
pub fn sensor_cache_filename(daemon_name: &str) -> String {
    let suffix = match daemon_name {
        "titan-inner-body-rs" => "inner_body",
        "titan-inner-mind-rs" => "inner_mind",
        "titan-inner-spirit-rs" => "inner_spirit",
        "titan-outer-body-rs" => "outer_body",
        "titan-outer-mind-rs" => "outer_mind",
        "titan-outer-spirit-rs" => "outer_spirit",
        _ => "unknown",
    };
    format!("sensor_cache_{suffix}.bin")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_daemon_names_canonical() {
        // C4-4 test 1: name set matches
        assert_eq!(DAEMON_NAMES.len(), 6);
        for n in [
            "titan-inner-body-rs",
            "titan-inner-mind-rs",
            "titan-inner-spirit-rs",
            "titan-outer-body-rs",
            "titan-outer-mind-rs",
            "titan-outer-spirit-rs",
        ] {
            assert!(DAEMON_NAMES.contains(&n));
        }
    }

    #[test]
    fn build_daemon_specs_returns_six() {
        // C4-4 test 2: 6 specs built
        let specs = build_daemon_specs();
        assert_eq!(specs.len(), 6);
        for spec in &specs {
            assert!(spec.restart_on_crash, "default restart_on_crash=true");
        }
    }

    #[test]
    fn body_and_mind_daemons_depend_on_topology() {
        // C4-4 test 3: body + mind daemons declare topology_30d.bin dep
        for name in [
            "titan-inner-body-rs",
            "titan-inner-mind-rs",
            "titan-outer-body-rs",
            "titan-outer-mind-rs",
        ] {
            let spec = build_daemon_spec(name);
            assert!(
                spec.dependencies
                    .iter()
                    .any(|d| d.name == "topology_30d.bin"),
                "{name} should declare topology_30d.bin dep"
            );
        }
    }

    #[test]
    fn spirit_daemons_do_not_depend_on_topology() {
        // C4-4 test 4: spirit daemons skip topology dep (don't ground_up)
        for name in ["titan-inner-spirit-rs", "titan-outer-spirit-rs"] {
            let spec = build_daemon_spec(name);
            assert!(
                !spec
                    .dependencies
                    .iter()
                    .any(|d| d.name == "topology_30d.bin"),
                "{name} should NOT declare topology_30d.bin dep"
            );
        }
    }

    #[test]
    fn each_daemon_declares_own_sensor_cache_dep() {
        // C4-4 test 5: per-daemon sensor_cache file present in deps
        for &name in DAEMON_NAMES.iter() {
            let spec = build_daemon_spec(name);
            let cache = sensor_cache_filename(name);
            assert!(
                spec.dependencies.iter().any(|d| d.name == cache),
                "{name} must depend on {cache}"
            );
        }
    }

    #[test]
    fn sensor_cache_filename_canonical() {
        // C4-4 test 6: name → filename mapping
        assert_eq!(
            sensor_cache_filename("titan-inner-body-rs"),
            "sensor_cache_inner_body.bin"
        );
        assert_eq!(
            sensor_cache_filename("titan-outer-spirit-rs"),
            "sensor_cache_outer_spirit.bin"
        );
        assert_eq!(
            sensor_cache_filename("unknown-binary"),
            "sensor_cache_unknown.bin"
        );
    }
}
