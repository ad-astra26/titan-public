//! A real kernel program with stand-in children (`/bin/sh` scripts that sleep), in a folder of its own. The API
//! socket takes a free port on loopback, never 7777.
#![allow(dead_code)] // each test program uses its own part

use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use ed25519_dalek::SigningKey;
use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;

pub const KERNEL_BINARY: &str = env!("CARGO_BIN_EXE_titan-kernel-rs");
/// Never a live Titan's id: these tests start a real kernel.
pub const ID: &str = "kerneltest";
pub const CHILDREN: [&str; 4] = [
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

/// Look every 50 ms, for 30 s at most.
pub fn until<T>(what: &str, mut found: impl FnMut() -> Option<T>) -> T {
    let begin = Instant::now();
    let deadline = begin + Duration::from_secs(30);
    while Instant::now() < deadline {
        if let Some(t) = found() {
            println!("{what}: {:?}", begin.elapsed());
            return t;
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!("timeout waiting for {what}");
}

/// A variable of a running process.
pub fn env_of(pid: i32, key: &str) -> Option<String> {
    let raw = fs::read(format!("/proc/{pid}/environ")).ok()?;
    raw.split(|b| *b == 0).find_map(|e| {
        std::str::from_utf8(e)
            .ok()?
            .strip_prefix(&format!("{key}="))
            .map(str::to_owned)
    })
}

/// A stand-in child. After [`Kernel::boot_slow_to_stop`], `titan_hcl` takes 11 s to end, as the real one may.
const SLEEPER: &str = r#"#!/bin/sh
case "$(ls slow_stop 2>/dev/null)$0" in
slow_stop*/titan_hcl.py) trap 'sleep 11; exit 0' TERM; while :; do sleep 0.2; done ;;
esac
exec /bin/sleep 600
"#;

/// Put a program at `to`, replacing what lies there (a new file, as a deploy leaves it). Another process writes
/// it: a program is "busy" while any process has it open for writing, and every child another test starts
/// meanwhile would inherit our open file for a moment.
pub fn install(from: &Path, to: &Path) {
    let done = Command::new("/usr/bin/install")
        .args(["-m", "755"])
        .args([from, to])
        .status()
        .unwrap();
    assert!(done.success());
}

/// A running kernel and the children it started; kills them all when the test ends.
pub struct Kernel {
    pub process: Child,
    dir: tempfile::TempDir,
}

impl Kernel {
    pub fn boot() -> Self {
        Self::boot_with(&[])
    }

    pub fn boot_slow_to_stop() -> Self {
        Self::boot_in(&[], |dir| fs::write(dir.join("slow_stop"), "").unwrap())
    }

    /// Boot with extra environment variables.
    pub fn boot_with(env: &[(&str, &str)]) -> Self {
        Self::boot_in(env, |_| ())
    }

    fn boot_in(env: &[(&str, &str)], prepare: impl FnOnce(&Path)) -> Self {
        let dir = tempfile::tempdir().unwrap();
        prepare(dir.path());
        for sub in ["data", "shm", "bin", "scripts"] {
            fs::create_dir(dir.path().join(sub)).unwrap();
        }
        write_identity(&dir.path().join("data/titan_identity_keypair.json"));
        // The kernel starts the `titan-trinity-rs` that lies beside its own program.
        let program = dir.path().join("bin/titan-kernel-rs");
        install(Path::new(KERNEL_BINARY), &program);
        let sleeper = dir.path().join("sleeper");
        fs::write(&sleeper, SLEEPER).unwrap();
        for stand_in in [
            "bin/titan-trinity-rs",
            "scripts/guardian_hcl.py",
            "scripts/titan_hcl.py",
            "scripts/titan_hcl_api.py",
        ] {
            install(&sleeper, &dir.path().join(stand_in));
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
            .envs(env.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::from(log.try_clone().unwrap()))
            .stderr(Stdio::from(log))
            .spawn()
            .unwrap();
        Self { process, dir }
    }

    pub fn pid(&self) -> i32 {
        self.process.id() as i32
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    /// `(thread that started it, pid)` of every child, as Linux keeps it.
    pub fn children(&self) -> Vec<(i32, i32)> {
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
    pub fn child(&self, name: &str, old: i32) -> (i32, i32) {
        until(name, || {
            self.children().into_iter().find(|(_, pid)| {
                *pid != old && env_of(*pid, "TITAN_DAEMON_NAME").as_deref() == Some(name)
            })
        })
    }

    /// A client on the kernel's bus.
    pub async fn bus(&self, name: &str) -> titan_bus::BusClient {
        titan_bus::BusClient::connect(&self.path("bus.sock"), &self.authkey(), name)
            .await
            .unwrap()
    }

    /// A subscribed connection that does not come back when it ends, as a client does.
    pub fn bare_connection(&self, name: &str, topic: &str) -> UnixStream {
        let mut stream = until("the bus", || {
            UnixStream::connect(self.path("bus.sock")).ok()
        });
        let mut challenge = [0u8; 32];
        stream.read_exact(&mut challenge).unwrap();
        let answer = titan_core::frame::compute_hmac(&self.authkey(), &challenge);
        stream.write_all(&answer).unwrap();
        let what = rmpv::Value::Map(vec![
            ("name".into(), name.into()),
            ("topics".into(), rmpv::Value::Array(vec![topic.into()])),
        ]);
        let subscribe = titan_bus::message::encode_simple(
            "BUS_SUBSCRIBE",
            Some(name),
            Some("broker"),
            Some(what),
        );
        let frame = titan_core::frame::encode_frame(&subscribe.unwrap()).unwrap();
        stream.write_all(&frame).unwrap();
        thread::sleep(Duration::from_millis(200)); // the bus has read it
        stream
    }

    fn authkey(&self) -> Vec<u8> {
        let (_, any) = self.child("titan_hcl_api", 0);
        hex::decode(env_of(any, "TITAN_AUTHKEY_HEX").unwrap()).unwrap()
    }

    pub fn wait_for_log(&self, event: &str) {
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
