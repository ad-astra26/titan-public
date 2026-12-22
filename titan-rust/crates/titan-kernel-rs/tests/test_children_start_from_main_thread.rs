//! Every child of the kernel is started by the kernel's MAIN thread.

mod common;

use std::path::Path;

use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;

use common::{env_of, until, Kernel, CHILDREN};

#[test]
fn every_first_start_and_every_respawn_after_a_crash_comes_from_the_main_thread() {
    let mut kernel = Kernel::boot();
    kernel.wait_for_log("BOOT_COMPLETE");
    let main = kernel.pid();

    for name in CHILDREN {
        let (first_thread, first) = kernel.child(name, 0);
        assert_eq!(first_thread, main, "first start of {name}");

        kill(Pid::from_raw(first), Signal::SIGKILL).unwrap();
        let (thread, second) = kernel.child(name, first);
        assert_eq!(thread, main, "respawn of {name} ({first} -> {second})");
    }

    // The thread that starts children also ends the kernel: a stop must still be a clean one.
    kill(Pid::from_raw(main), Signal::SIGTERM).unwrap();
    let status = until("the kernel to stop", || kernel.process.try_wait().unwrap());
    assert_eq!(status.code(), Some(0));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_new_api_of_a_reload_comes_from_the_main_thread() {
    let kernel = Kernel::boot();
    kernel.wait_for_log("KERNEL_API_RELOAD_SUBSCRIBER_READY");
    let (_, old) = kernel.child("titan_hcl_api", 0);

    let bus = kernel.bus("operator").await;
    bus.publish("KERNEL_API_RELOAD_REQUEST", Some("all"), None)
        .await
        .unwrap();

    let (thread, new) = kernel.child("titan_hcl_api", old);
    assert_eq!(
        env_of(new, "TITAN_API_RELOAD_CHILD").as_deref(),
        Some("1"),
        "this is the reload's child, not a respawn"
    );
    assert_eq!(
        thread,
        kernel.pid(),
        "the reload's new API ({old} -> {new})"
    );

    // It reports ready, so the kernel lets the old one go and keeps this one.
    let ready = rmpv::Value::Map(vec![
        ("state".into(), "running".into()),
        ("pid".into(), new.into()),
    ]);
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &ready).unwrap();
    let slot = kernel.path("shm/module_api_reload_state.bin");
    titan_state::Slot::create(&slot, 1, 16384)
        .unwrap()
        .write(&bytes)
        .unwrap();
    kernel.wait_for_log("SUPERVISION_API_RELOADED");
    assert!(!Path::new(&format!("/proc/{old}")).exists());
    assert_eq!(kernel.child("titan_hcl_api", old), (kernel.pid(), new));
    bus.shutdown().await;
}
