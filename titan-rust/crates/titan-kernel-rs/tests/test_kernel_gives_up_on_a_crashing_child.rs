//! A child that keeps crashing ends the kernel with code 64, and systemd starts a whole Titan ( step 6b).

mod common;

use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;

use common::{until, Kernel};

#[test]
fn a_child_that_keeps_crashing_ends_the_kernel_with_code_64() {
    let mut kernel = Kernel::boot();
    kernel.wait_for_log("BOOT_COMPLETE");
    let mut old = 0;
    let status = until("the kernel to give up", || {
        let child = kernel
            .children()
            .into_iter()
            .map(|(_, pid)| pid)
            .find(|pid| {
                common::env_of(*pid, "TITAN_DAEMON_NAME").as_deref() == Some("trinity-substrate")
            });
        if let Some(pid) = child.filter(|pid| *pid != old) {
            kill(Pid::from_raw(pid), Signal::SIGKILL).unwrap();
            old = pid;
        }
        kernel.process.try_wait().unwrap()
    });
    assert_eq!(status.code(), Some(64), "{status:?}");
    assert!(!kernel.path("bus.sock").exists(), "the bus was stopped too");
}
