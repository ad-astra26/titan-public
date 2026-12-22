//! Every child of the kernel is started by the kernel's MAIN thread.

use std::fs;
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use ed25519_dalek::SigningKey;
use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;

const KERNEL_BINARY: &str = env!("CARGO_BIN_EXE_titan-kernel-rs");
/// Never a live Titan's id: this test starts a real kernel.
const ID: &str = "mainthreadtest";
const CHILDREN: [&str; 4] = [
    "trinity-substrate",
    "guardian_hcl",
    "titan_hcl",
    "titan_hcl_api",
];

fn write_identity(path: &Path) {
    let seed = [9u8; 32];
    let public = SigningKey::from_bytes(&seed).verifying_key();
    let body = serde_json::json!({
        "titan_id": ID,
        "secret_seed_hex": hex::encode(seed),
        "public_key_hex": hex::encode(public.as_bytes()),
    });
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .unwrap();
    f.write_all(body.to_string().as_bytes()).unwrap();
}

fn until<T>(what: &str, mut found: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if let Some(t) = found() {
            return t;
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!("timeout waiting for {what}");
}

fn env_of(pid: i32, key: &str) -> Option<String> {
    let raw = fs::read(format!("/proc/{pid}/environ")).ok()?;
    raw.split(|b| *b == 0).find_map(|e| {
        std::str::from_utf8(e)
            .ok()?
            .strip_prefix(&format!("{key}="))
            .map(str::to_owned)
    })
}

/// A running kernel and the children it started; kills them all when the test ends.
struct Kernel {
    process: Child,
    dir: tempfile::TempDir,
}

impl Kernel {
    fn boot() -> Self {
        let dir = tempfile::tempdir().unwrap();
        for sub in ["data", "shm", "bin", "scripts"] {
            fs::create_dir(dir.path().join(sub)).unwrap();
        }
        write_identity(&dir.path().join("data/titan_identity_keypair.json"));
        // The kernel starts the `titan-trinity-rs` that lies beside its own program.
        let program = dir.path().join("bin/titan-kernel-rs");
        fs::copy(KERNEL_BINARY, &program).unwrap();
        for stand_in in [
            "bin/titan-trinity-rs",
            "scripts/guardian_hcl.py",
            "scripts/titan_hcl.py",
            "scripts/titan_hcl_api.py",
        ] {
            let path = dir.path().join(stand_in);
            fs::write(&path, "#!/bin/sh\nexec /bin/sleep 600\n").unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let log = fs::File::create(dir.path().join("log")).unwrap();
        let process = Command::new(&program)
            .args(["--titan-id", ID, "--data-dir", "data"])
            .arg("--shm-dir")
            .arg(dir.path().join("shm"))
            .arg("--bus-socket")
            .arg(dir.path().join("bus.sock"))
            .current_dir(dir.path())
            .env("PYTHON", "/bin/sh")
            .env("TITAN_API_HOST", "127.0.0.1")
            .env("TITAN_API_PORT", "0")
            .stdout(Stdio::from(log.try_clone().unwrap()))
            .stderr(Stdio::from(log))
            .spawn()
            .unwrap();
        Self { process, dir }
    }

    fn pid(&self) -> i32 {
        self.process.id() as i32
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    /// `(thread that started it, pid)` of every child, as Linux keeps it.
    fn children(&self) -> Vec<(i32, i32)> {
        let mut out = Vec::new();
        let Ok(threads) = fs::read_dir(format!("/proc/{}/task", self.pid())) else {
            return out;
        };
        for t in threads.flatten() {
            let tid: i32 = t.file_name().to_string_lossy().parse().unwrap();
            let pids = fs::read_to_string(t.path().join("children")).unwrap_or_default();
            out.extend(pids.split_whitespace().map(|p| (tid, p.parse().unwrap())));
        }
        out
    }

    /// The running child called `name` that is not `old`, and the thread that started it.
    fn child(&self, name: &str, old: i32) -> (i32, i32) {
        until(name, || {
            self.children().into_iter().find(|(_, pid)| {
                *pid != old && env_of(*pid, "TITAN_DAEMON_NAME").as_deref() == Some(name)
            })
        })
    }

    fn wait_for_log(&self, event: &str) {
        until(event, || {
            fs::read_to_string(self.path("log"))
                .ok()?
                .contains(event)
                .then_some(())
        });
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        let children = self.children();
        let _ = self.process.kill();
        let _ = self.process.wait();
        for (_, pid) in children {
            let _ = kill(Pid::from_raw(pid), Signal::SIGKILL);
        }
    }
}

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

    let authkey = hex::decode(env_of(old, "TITAN_AUTHKEY_HEX").unwrap()).unwrap();
    let bus = titan_bus::BusClient::connect(&kernel.path("bus.sock"), &authkey, "operator")
        .await
        .unwrap();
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
