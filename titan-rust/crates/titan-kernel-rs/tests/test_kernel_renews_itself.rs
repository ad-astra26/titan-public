//! The kernel replaces its own program and Titan keeps running.

mod common;

use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;
use titan_state::Slot;

use common::{env_of, until, Kernel, CHILDREN};

/// Every beat a reader sees that opened the slot once, before the renewals, and the longest time one of them
/// stood.
struct Beats {
    stop: Arc<AtomicBool>,
    reader: JoinHandle<(Vec<u64>, Duration)>,
}

impl Beats {
    fn watch(kernel: &Kernel) -> Self {
        let slot = Slot::open(kernel.path("shm/epoch_counter.bin")).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let reader = thread::spawn(move || {
            let mut seen: Vec<u64> = Vec::new();
            let (mut since, mut longest) = (Instant::now(), Duration::ZERO);
            while !stopped.load(Ordering::Relaxed) {
                if let Ok(bytes) = slot.read() {
                    let beat = u64::from_le_bytes(bytes[..8].try_into().unwrap());
                    if seen.last() != Some(&beat) {
                        seen.push(beat);
                        longest = longest.max(since.elapsed());
                        since = Instant::now();
                    }
                }
                thread::sleep(Duration::from_millis(2));
            }
            (seen, longest.max(since.elapsed()))
        });
        Self { stop, reader }
    }

    fn seen(self) -> (Vec<u64>, Duration) {
        thread::sleep(Duration::from_millis(1500)); // some beats of the kernel that runs now
        self.stop.store(true, Ordering::Relaxed);
        self.reader.join().unwrap()
    }
}

/// The four children, and that there is no other.
fn pids(kernel: &Kernel) -> Vec<i32> {
    let pids: Vec<i32> = CHILDREN.iter().map(|n| kernel.child(n, 0).1).collect();
    until("exactly four children", || {
        (kernel.children().len() == 4).then_some(())
    });
    pids
}

/// The file the running program came from.
fn program_inode(kernel: &Kernel) -> u64 {
    fs::metadata(format!("/proc/{}/exe", kernel.pid()))
        .unwrap()
        .ino()
}

fn program(kernel: &Kernel) -> PathBuf {
    kernel.path("bin/titan-kernel-rs")
}

/// Put another program where the kernel's lies, as a deploy does.
fn install(kernel: &Kernel, new: &Path) -> u64 {
    common::install(new, &program(kernel));
    fs::metadata(program(kernel)).unwrap().ino()
}

fn install_new_kernel(kernel: &Kernel) -> u64 {
    install(kernel, Path::new(common::KERNEL_BINARY))
}

async fn request(kernel: &Kernel, swap_id: &str) {
    kernel.wait_for_log("KERNEL_API_RELOAD_SUBSCRIBER_READY");
    let bus = kernel.bus("operator").await;
    let payload = rmpv::Value::Map(vec![
        ("target_root".into(), "kernel".into()),
        ("swap_id".into(), swap_id.into()),
        ("new_binary_path".into(), "/bin/false".into()), // must be ignored
    ]);
    bus.publish("SWAP_SUBTREE_REQUEST", Some("all"), Some(payload))
        .await
        .unwrap();
    bus.shutdown().await; // or it stays connected
}

/// The kernel's one answer to this request.
fn answer(kernel: &Kernel, swap_id: &str) -> serde_json::Value {
    let answers = || -> Vec<serde_json::Value> {
        fs::read_to_string(kernel.path("data/supervision.jsonl"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter(|l| l["event"] == "SWAP_SUBTREE_ACK" && l["payload"]["swap_id"] == swap_id)
            .map(|l| l["payload"].clone())
            .collect()
    };
    let first = until("the answer", || answers().into_iter().next());
    thread::sleep(Duration::from_millis(300));
    assert_eq!(answers().len(), 1, "{:?}", answers());
    first
}

/// What a process has open.
fn descriptors(pid: i32) -> Vec<String> {
    fs::read_dir(format!("/proc/{pid}/fd"))
        .unwrap()
        .flatten()
        .filter_map(|f| Some(fs::read_link(f.path()).ok()?.display().to_string()))
        .collect()
}

fn still_supervises(kernel: &mut Kernel) {
    let (_, old) = kernel.child("titan_hcl", 0);
    kill(Pid::from_raw(old), Signal::SIGKILL).unwrap();
    let (thread, new) = kernel.child("titan_hcl", old);
    assert_eq!(thread, kernel.pid(), "respawned by the main thread");
    let given = descriptors(new);
    assert!(
        !given
            .iter()
            .any(|f| f.contains("memfd") || f.contains("socket") || f.contains("kernel")),
        "a child gets nothing of the renewal: {given:?}"
    );
    assert_eq!(env_of(new, "TITAN_KERNEL_HANDOVER_FD"), None);
    let status = fs::read_to_string(format!("/proc/{new}/status")).unwrap();
    assert!(
        status.contains("SigBlk:\t0000000000000000"),
        "it can be asked to stop: {status}"
    );
    kill(Pid::from_raw(kernel.pid()), Signal::SIGTERM).unwrap();
    let status = until("the kernel to stop", || kernel.process.try_wait().unwrap());
    assert_eq!(status.code(), Some(0));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_process_the_children_and_the_memory_stay_and_no_beat_is_lost_or_repeated() {
    let mut kernel = Kernel::boot();
    kernel.wait_for_log("BOOT_COMPLETE");
    let children = pids(&kernel);
    let beats = Beats::watch(&kernel);
    thread::sleep(Duration::from_millis(700));
    let open = descriptors(kernel.pid());

    for swap_id in ["first", "second", "third"] {
        let new = install_new_kernel(&kernel);
        assert_ne!(program_inode(&kernel), new);
        request(&kernel, swap_id).await;
        let said = answer(&kernel, swap_id);
        assert_eq!(said["status"], "complete", "{said}");
        assert_eq!(program_inode(&kernel), new, "the new program runs");
        assert_eq!(pids(&kernel), children, "after {swap_id}");
    }
    request(&kernel, "third").await; // a client repeats what it could not finish sending
    answer(&kernel, "third"); // still one
                              // What is written now, two beats on, read by one who opens the memory only now ...
    let slot = Slot::open(kernel.path("shm/epoch_counter.bin")).unwrap();
    let beat = || u64::from_le_bytes(slot.read().unwrap()[..8].try_into().unwrap());
    let start = beat();
    let newest = until("two beats", || Some(beat()).filter(|b| *b >= start + 2));
    thread::sleep(Duration::from_millis(100));
    let (beats, longest) = beats.seen();
    assert!(
        beats.windows(2).all(|w| w[1] == w[0] + 1),
        "every beat once: {beats:?}"
    );
    assert!(
        *beats.last().unwrap() >= newest,
        "... is seen by a reader from before the renewals: {beats:?}, {newest}"
    );
    println!("longest time between two beats over three renewals: {longest:?}");
    assert!(
        longest < Duration::from_secs(2),
        "nobody waits longer than two seconds: {longest:?}"
    );
    // (The bus drops a client that has gone when it next writes to it.)
    until("as few descriptors as before", || {
        (descriptors(kernel.pid()).len() <= open.len()).then_some(())
    });
    still_supervises(&mut kernel);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_program_that_fails_the_check_changes_nothing() {
    let mut kernel = Kernel::boot();
    kernel.wait_for_log("BOOT_COMPLETE");
    let (children, old) = (pids(&kernel), program_inode(&kernel));
    let beats = Beats::watch(&kernel);

    install(&kernel, Path::new("/bin/false"));
    request(&kernel, "wrong-program").await;
    let said = answer(&kernel, "wrong-program");
    assert_eq!(said["status"], "preflight_failed", "{said}");
    install(&kernel, &kernel.path("data/titan_identity_keypair.json"));
    request(&kernel, "no-program").await;
    assert_eq!(answer(&kernel, "no-program")["status"], "preflight_failed");

    assert_eq!((pids(&kernel), program_inode(&kernel)), (children, old));
    let (beats, _) = beats.seen();
    assert!(beats.windows(2).all(|w| w[1] == w[0] + 1), "{beats:?}");
    still_supervises(&mut kernel);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_child_that_ends_during_the_renewal_is_started_again() {
    let mut kernel = Kernel::boot_with(&[("TITAN_KERNEL_TEST_FAULT", "slow")]);
    kernel.wait_for_log("BOOT_COMPLETE");
    let before = kernel.child(CHILDREN[1], 0).1;
    kill(Pid::from_raw(before), Signal::SIGKILL).unwrap();
    kernel.child(CHILDREN[1], before);
    let children = pids(&kernel);
    request(&kernel, "child-ends").await;
    kernel.wait_for_log("KERNEL_RENEWAL_BEGIN"); // from here on the old program collects nobody
    kill(Pid::from_raw(children[1]), Signal::SIGKILL).unwrap();
    assert_eq!(answer(&kernel, "child-ends")["status"], "complete");
    let (thread, _) = kernel.child(CHILDREN[1], children[1]);
    assert_eq!(thread, kernel.pid());
    let restarts: Vec<u64> = fs::read_to_string(kernel.path("data/supervision.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .filter(|l| l["event"] == "SUPERVISION_CHILD_DOWN")
        .map(|l| l["payload"]["restart_count"].as_u64().unwrap())
        .collect();
    assert_eq!(restarts, [0, 1], "the count goes on over the renewal");
    pids(&kernel); // one of each: only one program started it again
    still_supervises(&mut kernel);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_signal_in_the_middle_of_a_renewal_still_stops_him_cleanly() {
    // The old program waits half a second before it is replaced, so the signal finds it there.
    let mut kernel = Kernel::boot_with(&[("TITAN_KERNEL_TEST_FAULT", "slow")]);
    kernel.wait_for_log("BOOT_COMPLETE");
    request(&kernel, "stopped").await;
    kernel.wait_for_log("KERNEL_RENEWAL_BEGIN");
    kill(Pid::from_raw(kernel.pid()), Signal::SIGTERM).unwrap();
    let status = until("the kernel to stop", || kernel.process.try_wait().unwrap());
    assert_eq!(status.code(), Some(0), "{status:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_before_the_takeover_is_confirmed_is_not_undone_by_the_way_back() {
    let mut kernel = Kernel::boot_slow_to_stop();
    kernel.wait_for_log("BOOT_COMPLETE");
    let lost = kernel.bus("lost").await; // it never comes back, so nothing is confirmed
    lost.subscribe(&["NOTHING"]).await.unwrap();
    thread::sleep(Duration::from_millis(200));
    request(&kernel, "stopped-early").await;
    kernel.wait_for_log("KERNEL_RENEWAL_CONTINUES");
    kill(Pid::from_raw(kernel.pid()), Signal::SIGTERM).unwrap();
    let status = until("the kernel to stop", || kernel.process.try_wait().unwrap());
    assert_eq!(status.code(), Some(0), "{status:?}");
    let log = fs::read_to_string(kernel.path("log")).unwrap();
    assert!(!log.contains("KERNEL_RENEWAL_RETURNS"));
}

/// The new program passes the check and then fails in `how`: the old one is back, with everything.
async fn returns_to_the_old_program(how: &str) {
    let mut kernel = Kernel::boot_with(&[("TITAN_KERNEL_TEST_FAULT", how)]);
    kernel.wait_for_log("BOOT_COMPLETE");
    let (children, old) = (pids(&kernel), program_inode(&kernel));
    let beats = Beats::watch(&kernel);
    let _lost = (how == "no-client-back").then(|| kernel.bare_connection("lost", "NOTHING"));

    install_new_kernel(&kernel);
    request(&kernel, how).await;
    let said = answer(&kernel, how);
    assert_eq!(said["status"], "rolled_back", "{said}");
    let why = match how {
        "error" => "ended: ",
        "panic" => "panicked",
        _ => "in time",
    };
    assert!(
        said["failed_step"].as_str().unwrap().contains(why),
        "{said}"
    );
    assert_eq!((pids(&kernel), program_inode(&kernel)), (children, old));
    let (beats, _) = beats.seen();
    assert!(
        beats.windows(2).all(|w| w[1] > w[0] && w[1] <= w[0] + 11),
        "no beat twice, and few skipped: {beats:?}"
    );
    still_supervises(&mut kernel);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_program_that_ends_with_an_error_gives_way_to_the_old_one() {
    returns_to_the_old_program("error").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_program_that_panics_gives_way_to_the_old_one() {
    returns_to_the_old_program("panic").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_program_that_hangs_gives_way_to_the_old_one() {
    returns_to_the_old_program("hang").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_program_that_no_client_comes_back_to_gives_way_to_the_old_one() {
    returns_to_the_old_program("no-client-back").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_sent_right_after_the_renewal_waits_for_a_client_that_is_not_back_yet() {
    let kernel = Kernel::boot();
    kernel.wait_for_log("BOOT_COMPLETE");
    let _late = kernel.bare_connection("late", "NUMBER");
    let sender = kernel.bus("sender").await;
    sender.subscribe_with_intent(&[], true).await.unwrap();
    install_new_kernel(&kernel);
    request(&kernel, "waits").await;
    kernel.wait_for_log("KERNEL_RENEWAL_CONTINUES");
    // The sender is back by itself; the other one is still away.
    sender
        .publish("NUMBER", Some("all"), Some(7.into()))
        .await
        .unwrap();
    assert_eq!(answer(&kernel, "waits")["status"], "complete");
    let late = kernel.bus("late").await;
    late.subscribe(&["NUMBER"]).await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(3), late.recv()).await;
    assert!(
        matches!(&got, Ok(Some(titan_bus::InboundEvent::Message { msg_type, .. })) if msg_type == "NUMBER"),
        "{got:?}"
    );
}
