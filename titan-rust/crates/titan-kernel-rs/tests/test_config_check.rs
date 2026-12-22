//! The kernel refuses a configuration that is not canonical — at boot, and in a check-only run that starts
//! nothing — and the two answers come from one function.

use std::fs;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use ed25519_dalek::SigningKey;
use rand::rngs::OsRng;
use rand::RngCore;
use serde_json::json;

const KERNEL_BINARY: &str = env!("CARGO_BIN_EXE_titan-kernel-rs");
const ID: &str = "cfgcheck_test";

const SCHEMA: &str = r#"
[config]
"api.port" = {type="int", constraint="1..65535", reload="restart_required", owner=["api"], sensitive=false}
"api.internal_key" = {type="str", constraint="", reload="hot", owner=["api"], sensitive=true}
[params]
"syn.threshold" = {type="float", constraint="0..1", reload="hot", owner=["synthesis"], sensitive=false}
"#;

/// A canonical install in a temp dir: returns (config path, home dir).
fn install(dir: &Path) -> (PathBuf, PathBuf) {
    let cfg_dir = dir.join("titan_hcl");
    let home = dir.join("home");
    fs::create_dir_all(&cfg_dir).unwrap();
    fs::create_dir_all(home.join(".titan")).unwrap();
    fs::write(cfg_dir.join("config_schema.toml"), SCHEMA).unwrap();
    fs::write(
        cfg_dir.join("titan_params.toml"),
        "[syn]\nthreshold = 0.7\n",
    )
    .unwrap();
    fs::write(cfg_dir.join("config.toml"), "[api]\nport = 7777\n").unwrap();
    fs::write(
        home.join(".titan/secrets.toml"),
        "[api]\ninternal_key = \"k\"\n",
    )
    .unwrap();
    (cfg_dir.join("config.toml"), home)
}

fn check(dir: &Path, config: &Path, home: &Path) -> (Output, PathBuf) {
    let shm = dir.join("shm");
    let out = Command::new(KERNEL_BINARY)
        .args(["--titan-id", ID, "--check-config"])
        .args(["--config", config.to_str().unwrap()])
        .args(["--shm-dir", shm.to_str().unwrap()])
        .args(["--data-dir", dir.join("data").to_str().unwrap()])
        .env("HOME", home)
        .output()
        .expect("kernel spawn");
    (out, shm)
}

fn text(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

#[test]
fn check_passes_a_canonical_configuration_and_creates_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let (config, home) = install(dir.path());
    let (out, shm) = check(dir.path(), &config, &home);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out));
    assert!(
        text(&out).contains("CONFIG_CHECK_OK sections=2"),
        "{}",
        text(&out)
    );
    assert!(!shm.exists(), "a check-only run created shared memory");
    assert!(
        !dir.path().join("data").exists(),
        "a check-only run created a data dir"
    );
}

#[test]
fn check_names_a_key_the_schema_does_not_declare_and_exits_2() {
    let dir = tempfile::tempdir().unwrap();
    let (config, home) = install(dir.path());
    fs::write(&config, "[api]\nport = 7777\nnot_in_schema = true\n").unwrap();
    let (out, shm) = check(dir.path(), &config, &home);
    assert_eq!(out.status.code(), Some(2), "{}", text(&out));
    assert!(
        text(&out).contains("CONFIG_INVALID api.not_in_schema="),
        "{}",
        text(&out)
    );
    assert!(
        text(&out).contains("CONFIG_CHECK_FAILED invalid=1"),
        "{}",
        text(&out)
    );
    assert!(!shm.exists());
}

/// Internal.
#[test]
fn check_sees_a_key_that_only_the_secrets_file_holds() {
    let dir = tempfile::tempdir().unwrap();
    let (config, home) = install(dir.path());
    fs::write(
        home.join(".titan/secrets.toml"),
        "[console]\nbot_token = \"x\"\n",
    )
    .unwrap();
    let (out, _) = check(dir.path(), &config, &home);
    assert_eq!(out.status.code(), Some(2), "{}", text(&out));
    assert!(
        text(&out).contains("CONFIG_INVALID console.bot_token="),
        "{}",
        text(&out)
    );
    assert!(
        !text(&out).contains("\"x\""),
        "a secret's value was printed"
    );
}

#[test]
fn check_refuses_a_value_outside_its_range_and_an_unreadable_schema() {
    let dir = tempfile::tempdir().unwrap();
    let (config, home) = install(dir.path());
    fs::write(&config, "[api]\nport = 70000\n").unwrap();
    let (out, _) = check(dir.path(), &config, &home);
    assert_eq!(out.status.code(), Some(2), "{}", text(&out));
    assert!(
        text(&out).contains("CONFIG_INVALID api.port="),
        "{}",
        text(&out)
    );

    fs::remove_file(config.parent().unwrap().join("config_schema.toml")).unwrap();
    let (out, _) = check(dir.path(), &config, &home);
    assert_eq!(out.status.code(), Some(2), "{}", text(&out));
    assert!(
        text(&out).contains("CONFIG_CHECK_FAILED unreadable"),
        "{}",
        text(&out)
    );
}

fn write_identity(path: &Path) {
    let mut seed = [0u8; 32];
    OsRng.fill_bytes(&mut seed);
    let pk = SigningKey::from_bytes(&seed).verifying_key();
    let body = json!({"titan_id": ID, "secret_seed_hex": hex::encode(seed),
                      "public_key_hex": hex::encode(pk.as_bytes())});
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .unwrap();
    f.write_all(serde_json::to_string_pretty(&body).unwrap().as_bytes())
        .unwrap();
}

/// BOOT: the same configuration the check refuses, the kernel refuses to boot on — exit 2, the key named, no
/// config slot published, nothing spawned.
#[test]
fn the_kernel_does_not_boot_on_a_configuration_the_check_refuses() {
    let dir = tempfile::tempdir().unwrap();
    let (config, home) = install(dir.path());
    fs::write(&config, "[api]\nport = 7777\nnot_in_schema = true\n").unwrap();
    let (checked, _) = check(dir.path(), &config, &home);
    assert_eq!(checked.status.code(), Some(2));

    let data = dir.path().join("data");
    let shm = dir.path().join("shm");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&shm).unwrap();
    write_identity(&data.join("titan_identity_keypair.json"));
    let mut child = Command::new(KERNEL_BINARY)
        .args(["--titan-id", ID])
        .args(["--config", config.to_str().unwrap()])
        .args(["--shm-dir", shm.to_str().unwrap()])
        .args([
            "--bus-socket",
            dir.path().join("bus.sock").to_str().unwrap(),
        ])
        .args(["--data-dir", data.to_str().unwrap()])
        .env("HOME", &home)
        .env("TITAN_KERNEL_SKIP_PYTHON", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("kernel spawn");
    // A kernel that boots anyway runs until it is killed: give it 15 s, then fail by name.
    let deadline = Instant::now() + Duration::from_secs(15);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() > deadline {
            child.kill().unwrap();
            let out = child.wait_with_output().unwrap();
            panic!(
                "the kernel BOOTED on a non-canonical configuration:\n{}",
                text(&out)
            );
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let out = child.wait_with_output().unwrap();
    let logs = text(&out);
    assert_eq!(out.status.code(), Some(2), "{logs}");
    assert!(
        logs.contains("[ERR][config_daemon][CONFIG_INVALID][FATAL] api.not_in_schema="),
        "{logs}"
    );
    assert!(!logs.contains("BOOT_COMPLETE"), "{logs}");
    assert!(
        !shm.join("config").exists(),
        "a refused configuration was published"
    );
    assert!(
        !dir.path().join("bus.sock").exists(),
        "the bus was bound before the refusal"
    );
}
