//! A stop also reaches a child that is being started at that moment, so the kernel does not wait for it until a
//! grace time runs out.

mod common;

use std::fs;
use std::thread;
use std::time::{Duration, Instant};

use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;

use common::{until, Kernel};

/// Ask the kernel to stop; it has sleeping children only, so it has nothing to wait for.
fn stops_at_once(kernel: &mut Kernel) {
    let asked = Instant::now();
    kill(Pid::from_raw(kernel.pid()), Signal::SIGTERM).unwrap();
    let status = until("the kernel to stop", || kernel.process.try_wait().unwrap());
    assert_eq!(status.code(), Some(0), "{status:?}");
    assert!(
        asked.elapsed() < Duration::from_secs(5),
        "{:?}",
        asked.elapsed()
    );
}

#[test]
fn one_that_is_started_again_after_a_crash() {
    let mut kernel = Kernel::boot();
    kernel.wait_for_log("BOOT_COMPLETE");
    let (_, child) = kernel.child("titan_hcl", 0);
    kill(Pid::from_raw(child), Signal::SIGKILL).unwrap();
    // The kernel has seen it and starts another one in about 100 ms.
    let deadline = Instant::now() + Duration::from_secs(5);
    while !fs::read_to_string(kernel.path("data/supervision.jsonl"))
        .unwrap()
        .contains("SUPERVISION_CHILD_DOWN")
    {
        assert!(Instant::now() < deadline, "the crash was not noticed");
        thread::sleep(Duration::from_millis(2));
    }
    stops_at_once(&mut kernel);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_new_api_of_a_reload_that_is_not_ready_yet() {
    let mut kernel = Kernel::boot();
    kernel.wait_for_log("KERNEL_API_RELOAD_SUBSCRIBER_READY");
    let (_, old) = kernel.child("titan_hcl_api", 0);
    let bus = kernel.bus("operator").await;
    bus.publish("KERNEL_API_RELOAD_REQUEST", Some("all"), None)
        .await
        .unwrap();
    bus.shutdown().await;
    kernel.child("titan_hcl_api", old); // it never says that it is ready
    kernel.wait_for_log("KERNEL_API_SWAP_SPAWNED_NEW");
    stops_at_once(&mut kernel);
}
