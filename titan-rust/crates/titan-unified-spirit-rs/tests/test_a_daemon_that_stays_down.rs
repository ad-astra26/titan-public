//! A daemon that stays down is always somebody's decision: the real program, with daemons that die or are
//! missing.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use titan_bus::BusBroker;
use titan_state::{ShmStart, SlotRegistry};

const AUTHKEY: &[u8] = b"shared-secret-32-bytes-exactly!!";
const DAEMONS: [&str; 6] = [
    "titan-inner-body-rs",
    "titan-inner-mind-rs",
    "titan-inner-spirit-rs",
    "titan-outer-body-rs",
    "titan-outer-mind-rs",
    "titan-outer-spirit-rs",
];

struct UnifiedSpirit {
    dir: tempfile::TempDir,
    process: Child,
    _memory: SlotRegistry,
    _broker: BusBroker,
}

impl Drop for UnifiedSpirit {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
        for name in DAEMONS {
            for pid in self.starts(name) {
                // A number may belong to somebody else by now.
                let runs = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
                if runs == LIVES_AS {
                    let _ = Command::new("kill").arg("-9").arg(pid).status();
                }
            }
        }
    }
}

/// A daemon that notes its process number at every start and then does `then`.
fn daemon(dir: &Path, name: &str, then: &str) {
    let path = dir.join(name);
    let note = dir.join(format!("{name}.starts"));
    let fresh = dir.join(format!("{name}.new"));
    fs::write(
        &fresh,
        format!("#!/bin/sh\necho $$ >> {}\n{then}\n", note.display()),
    )
    .unwrap();
    fs::set_permissions(&fresh, fs::Permissions::from_mode(0o755)).unwrap();
    fs::rename(fresh, path).unwrap();
}

const LIVES: &str = "exec /bin/sleep 299.75";
const LIVES_AS: &[u8] = b"/bin/sleep\x00299.75\x00";

impl UnifiedSpirit {
    async fn start(prepare: impl Fn(&Path)) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let (socket, shm) = (dir.path().join("bus.sock"), dir.path().join("shm"));
        let memory = SlotRegistry::start(&shm, ShmStart::Fresh).unwrap();
        let mut broker = BusBroker::new("SPIRITTEST", AUTHKEY.to_vec());
        broker.start(&socket).await.unwrap();
        prepare(dir.path());
        let process = Command::new(env!("CARGO_BIN_EXE_titan-unified-spirit-rs"))
            .args(["--titan-id", "SPIRITTEST", "--shm-dir"])
            .arg(&shm)
            .arg("--bus-socket")
            .arg(&socket)
            .arg("--data-dir")
            .arg(dir.path())
            .arg("--daemon-binary-dir")
            .arg(dir.path())
            .env_clear()
            .env("TITAN_AUTHKEY_HEX", hex::encode(AUTHKEY))
            .stdout(fs::File::create(dir.path().join("log")).unwrap())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        Self {
            dir,
            process,
            _memory: memory,
            _broker: broker,
        }
    }

    fn starts(&self, name: &str) -> Vec<String> {
        fs::read_to_string(self.dir.path().join(format!("{name}.starts")))
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    fn log(&self) -> String {
        fs::read_to_string(self.dir.path().join("log")).unwrap()
    }

    fn path(&self) -> PathBuf {
        self.dir.path().to_path_buf()
    }
}

async fn until(what: &str, limit: Duration, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + limit;
    while !done() {
        assert!(Instant::now() < end, "waited too long for {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_daemon_that_always_dies_makes_the_whole_branch_start_anew() {
    let mut spirit = UnifiedSpirit::start(|dir| {
        for name in DAEMONS {
            let dies = name == "titan-inner-mind-rs";
            daemon(dir, name, if dies { "exit 1" } else { LIVES });
        }
    })
    .await;
    let mut ended = None;
    until("unified-spirit to give up", Duration::from_secs(20), || {
        ended = spirit.process.try_wait().unwrap();
        ended.is_some()
    })
    .await;
    // 64: its parent, the substrate, starts the branch anew.
    assert_eq!(ended.unwrap().code(), Some(64), "{}", spirit.log());
    assert_eq!(spirit.starts("titan-inner-mind-rs").len(), 6, "5 restarts");
    assert_eq!(spirit.starts("titan-outer-body-rs").len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_daemon_whose_program_is_missing_for_a_moment_is_started_and_so_are_the_others() {
    let spirit = UnifiedSpirit::start(|dir| {
        for name in &DAEMONS[1..] {
            daemon(dir, name, LIVES);
        }
    })
    .await;
    until("the five that are there", Duration::from_secs(5), || {
        DAEMONS[1..].iter().all(|n| spirit.starts(n).len() == 1)
    })
    .await;
    daemon(&spirit.path(), DAEMONS[0], LIVES);
    until("the first one", Duration::from_secs(5), || {
        spirit.starts(DAEMONS[0]).len() == 1
    })
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_daemon_whose_program_stays_missing_is_said_out_loud_and_the_others_live_on() {
    let mut spirit = UnifiedSpirit::start(|dir| {
        for name in &DAEMONS[1..] {
            daemon(dir, name, LIVES);
        }
    })
    .await;
    // a child that cannot even start is left down until the Maker looks.
    until("the error", Duration::from_secs(20), || {
        spirit.log().lines().any(|l| {
            l.contains("DAEMON_STAYS_DOWN") && l.contains(DAEMONS[0]) && l.contains("ERROR")
        })
    })
    .await;
    assert!(spirit.process.try_wait().unwrap().is_none());
    assert!(DAEMONS[1..].iter().all(|n| spirit.starts(n).len() == 1));
}
