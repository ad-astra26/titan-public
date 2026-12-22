//! The kernel's clocks continue where they stopped.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;
use serde_json::json;
use titan_state::Slot;

/// Never a live Titan's id: this test starts a real kernel.
const ID: &str = "clocktest";
/// The most beats a crash may skip.
const CRASH_LEAD: u64 = 10;

/// `l0_snapshot.bin`, field by field.
type Snapshot = (String, u64, f64, f32, f32, u64, u64, u32);

fn write_identity(path: &Path) {
    let signing = ed25519_dalek::SigningKey::from_bytes(&[7u8; 32]);
    let body = json!({
        "titan_id": ID,
        "secret_seed_hex": hex::encode([7u8; 32]),
        "public_key_hex": hex::encode(signing.verifying_key().as_bytes()),
    });
    fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .unwrap()
        .write_all(body.to_string().as_bytes())
        .unwrap();
}

fn start(root: &Path) -> Child {
    let mut child = Command::new(env!("CARGO_BIN_EXE_titan-kernel-rs"))
        .args(["--titan-id", ID])
        .args(["--shm-dir", root.join("shm").to_str().unwrap()])
        .args(["--bus-socket", root.join("bus.sock").to_str().unwrap()])
        .args(["--data-dir", root.join("data").to_str().unwrap()])
        .env("TITAN_KERNEL_SKIP_PYTHON", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("kernel spawn");
    let out = child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            if line.contains("BOOT_COMPLETE") {
                let _ = tx.send(());
            }
        }
    });
    rx.recv_timeout(Duration::from_secs(15))
        .expect("no BOOT_COMPLETE within 15 s");
    child
}

fn stop(mut child: Child, signal: Signal) {
    kill(Pid::from_raw(child.id() as i32), signal).unwrap();
    child.wait().unwrap();
}

fn beat(root: &Path) -> u64 {
    let slot = Slot::open(root.join("shm/epoch_counter.bin")).unwrap();
    let bytes = slot.read().unwrap_or_default();
    bytes
        .get(..8)
        .map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
}

fn day_phase(root: &Path) -> f32 {
    let slot = Slot::open(root.join("shm/circadian.bin")).unwrap();
    f32::from_le_bytes(slot.read().unwrap()[..4].try_into().unwrap())
}

fn saved(root: &Path) -> Snapshot {
    rmp_serde::from_slice(&fs::read(root.join("data/l0_snapshot.bin")).unwrap()).unwrap()
}

/// Wait until the beat has passed `past`; returns the first such beat seen.
fn first_beat_after(root: &Path, past: u64) -> u64 {
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        let now = beat(root);
        if now > past {
            return now;
        }
        assert!(
            Instant::now() < deadline,
            "the beat stands at {now}: it never passed {past}"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

fn fresh() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join("data")).unwrap();
    fs::create_dir_all(dir.path().join("shm")).unwrap();
    write_identity(&dir.path().join("data/titan_identity_keypair.json"));
    dir
}

#[test]
fn after_a_normal_stop_the_next_beat_is_the_last_one_plus_one() {
    let dir = fresh();
    let root = dir.path();
    let kernel = start(root);
    first_beat_after(root, 8);
    stop(kernel, Signal::SIGTERM);

    let (last, day) = (beat(root), day_phase(root));
    let (_, boots, _, saved_day, _, epoch, pulses, _) = saved(root);
    assert_eq!(
        (epoch, pulses, saved_day),
        (last, last, day),
        "saved at the stop"
    );

    let kernel = start(root);
    let next = first_beat_after(root, last);
    assert!(day_phase(root) >= day, "the day clock went back");
    stop(kernel, Signal::SIGTERM);
    // Seen while polling every 5 ms, at 3 beats a second, from before the first beat on.
    assert!(
        next <= last + 6,
        "stopped at {last}, came back at {next}: beats were skipped"
    );
    assert_eq!(saved(root).1, boots + 1, "one boot, one number");
}

#[test]
fn after_a_crash_no_beat_is_used_twice() {
    let dir = fresh();
    let root = dir.path();
    let kernel = start(root);
    first_beat_after(root, 3);
    // Two beats after a save, one third of a second before the next: what is on disk is old.
    let before = saved(root).2;
    while saved(root).2 == before {
        thread::sleep(Duration::from_millis(2));
    }
    first_beat_after(root, beat(root) + 1);
    stop(kernel, Signal::SIGKILL);

    let last = beat(root);
    let continues_from = saved(root).5;
    assert!(
        (last..=last + CRASH_LEAD).contains(&continues_from),
        "crashed at {last}, would continue from {continues_from}"
    );

    let kernel = start(root);
    first_beat_after(root, last);
    stop(kernel, Signal::SIGTERM);
}

#[test]
fn a_stop_that_lands_on_a_beat_does_not_wait_out_the_grace_period() {
    let dir = fresh();
    let kernel = start(dir.path());
    // The beat has just been written: its loop is busy, not waiting for a signal.
    first_beat_after(dir.path(), beat(dir.path()) + 2);
    let asked = Instant::now();
    stop(kernel, Signal::SIGTERM);
    let took = asked.elapsed();
    assert!(
        took < Duration::from_secs(1),
        "the stop took {took:?} (usually 0.05 s, grace period 10 s)"
    );
}
