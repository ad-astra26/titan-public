//! renewal — the kernel replaces its own program and Titan keeps running.

use std::io::{self, Read, Seek, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nix::fcntl::{fcntl, FcntlArg, FdFlag};
use serde::{Deserialize, Serialize};
use titan_bus::AwaitedClient;
use tracing::{error, info, warn};

use crate::child_starter::ChildKind;
use crate::cli::Cli;
use crate::config_daemon::{self, ConfigSlotSet};
use crate::exit::KernelExitCode;
use crate::kernel_supervisor::HandedChild;
use crate::persistence::{load_or_default, L0Snapshot};
use crate::stop_signals;
use crate::version;

/// The format of [`Letter`]. A program that does not know it refuses the check, before anything has changed.
/// Raise it when an old field changes its meaning; a new field needs a default.
pub const HANDOVER_VERSION: u32 = 1;

/// How long the new program has to take over.
pub const TAKE_OVER_LIMIT: Duration = Duration::from_secs(10);

/// How long the new program may think about [`check`].
const CHECK_LIMIT: Duration = Duration::from_secs(10);

/// Tells the new program where the letter is. Gone from the environment before a child starts.
const HANDOVER_FD_ENV: &str = "TITAN_KERNEL_HANDOVER_FD";

/// A request to renew the kernel.
#[derive(Debug)]
pub struct RenewRequest {
    /// Chosen by whoever asks; the answer carries it.
    pub swap_id: String,
}

/// What the next program cannot know by itself. It holds no key: that comes from the identity file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Letter {
    /// [`HANDOVER_VERSION`].
    pub version: u32,
    /// The request being carried out.
    pub swap_id: String,
    /// When it arrived (Unix seconds).
    pub requested_at: f64,
    /// The program that received it.
    pub old_version: String,
    /// Where the kernel's program lies: the next renewal looks there.
    pub program: PathBuf,
    /// The running children.
    pub children: Vec<HandedChild>,
    /// The clocks, exactly.
    pub clocks: L0Snapshot,
    /// Bus clients that were connected; their messages wait for them.
    pub clients: Vec<AwaitedClient>,
    /// Set when this is the way back: why the new program did not take over.
    pub failed_step: Option<String>,
    fds: Fds,
}

/// Descriptor numbers; they stay the same over an `execve`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Fds {
    bus: RawFd,
    api: Option<RawFd>,
    previous: Option<RawFd>,
}

impl Letter {
    /// A letter for `swap_id`, before the clocks have stopped.
    pub fn new(swap_id: String, program: PathBuf) -> Self {
        Self {
            version: HANDOVER_VERSION,
            swap_id,
            requested_at: unix_now(),
            old_version: version::full_version(),
            program,
            children: Vec::new(),
            clocks: L0Snapshot::new(""),
            clients: Vec::new(),
            failed_step: None,
            fds: Fds::default(),
        }
    }

    /// Was there a client to wait for? (The kernel's own do not count.)
    pub fn had_clients(&self) -> bool {
        self.clients.iter().any(|c| c.name != "kernel")
    }

    /// Milliseconds since the request.
    pub fn elapsed_ms(&self) -> u64 {
        ((unix_now() - self.requested_at).max(0.0) * 1000.0) as u64
    }
}

/// The two listening sockets. They are never closed, so nobody is refused.
#[derive(Debug)]
pub struct Sockets {
    /// The bus.
    pub bus: OwnedFd,
    /// The API; `None` if the API binds for itself.
    pub api: Option<OwnedFd>,
}

impl Sockets {
    fn try_clone(&self) -> io::Result<Self> {
        Ok(Self {
            bus: self.bus.try_clone()?,
            api: self.api.as_ref().map(OwnedFd::try_clone).transpose()?,
        })
    }
}

/// Everything the old program has prepared.
pub struct Renewal {
    /// What to tell the new program.
    pub letter: Letter,
    /// The sockets that go on.
    pub sockets: Sockets,
    /// The new program: the very file that passed the check.
    pub program: OwnedFd,
    /// The program that runs now, for the way back. `None` on the way back itself.
    pub previous: Option<OwnedFd>,
}

impl Renewal {
    /// Replace this program. Only the main thread may call it: every other thread ends here, and Linux ends the
    /// children of a thread that ends. Returns only if it failed.
    pub fn exec(&mut self) -> io::Error {
        match self.try_exec() {
            Ok(never) => match never {},
            Err(e) => e,
        }
    }

    fn try_exec(&mut self) -> io::Result<std::convert::Infallible> {
        self.letter.fds = Fds {
            bus: self.sockets.bus.as_raw_fd(),
            api: self.sockets.api.as_ref().map(AsRawFd::as_raw_fd),
            previous: self.previous.as_ref().map(AsRawFd::as_raw_fd),
        };
        // SAFETY: a plain system call with a constant name; it returns a new descriptor or -1.
        let fd = unsafe { libc::memfd_create(c"titan-handover".as_ptr(), 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the descriptor is new and nobody else owns it.
        let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
        file.write_all(&serde_json::to_vec(&self.letter)?)?;
        file.rewind()?;

        let fds = &self.letter.fds;
        for fd in [Some(fds.bus), fds.api, fds.previous].into_iter().flatten() {
            fcntl(fd, FcntlArg::F_SETFD(FdFlag::empty()))?;
        }
        let cstring = |s: std::ffi::OsString| std::ffi::CString::new(s.into_vec());
        let args = std::env::args_os()
            .map(cstring)
            .collect::<Result<Vec<_>, _>>()?;
        let env = std::env::vars_os()
            .chain([(HANDOVER_FD_ENV.into(), file.as_raw_fd().to_string().into())])
            .map(|(mut k, v)| {
                k.push("=");
                k.push(v);
                cstring(k)
            })
            .collect::<Result<Vec<_>, _>>()?;
        stop_signals::pass_on();
        Ok(nix::unistd::fexecve(self.program.as_raw_fd(), &args, &env)?)
    }
}

/// What a renewed kernel continues with.
pub struct TakenOver {
    /// From the program before.
    pub letter: Letter,
    /// The open sockets.
    pub sockets: Sockets,
}

/// Was this program started by a renewal? Call it first, while there is only one thread.
pub fn read_handover(data_dir: &Path) -> io::Result<Option<(TakenOver, Option<WayBack>)>> {
    let Ok(fd) = std::env::var(HANDOVER_FD_ENV) else {
        return Ok(None);
    };
    std::env::remove_var(HANDOVER_FD_ENV);
    let mut text = Vec::new();
    inherit(fd.parse().map_err(io::Error::other)?)
        .map(std::fs::File::from)?
        .read_to_end(&mut text)?;
    let letter: Letter = serde_json::from_slice(&text)?;
    let sockets = Sockets {
        bus: inherit(letter.fds.bus)?,
        api: letter.fds.api.map(inherit).transpose()?,
    };
    let way_back = match letter.fds.previous {
        None => None,
        Some(fd) => Some(WayBack {
            previous: inherit(fd)?,
            sockets: sockets.try_clone()?,
            letter: letter.clone(),
            snapshot: data_dir.join("l0_snapshot.bin"),
            until: Instant::now() + TAKE_OVER_LIMIT,
            armed: Arc::new(AtomicBool::new(true)),
        }),
    };
    Ok(Some((TakenOver { letter, sockets }, way_back)))
}

/// Own a descriptor the program before left open, and keep it from the children.
fn inherit(fd: RawFd) -> io::Result<OwnedFd> {
    fcntl(fd, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))?; // also: an error if it is not open
                                                       // SAFETY: it is open, and only the letter knew its number.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// The way back to the program before, until this one has taken over.
pub struct WayBack {
    previous: OwnedFd,
    sockets: Sockets,
    letter: Letter,
    snapshot: PathBuf,
    until: Instant,
    armed: Arc<AtomicBool>,
}

impl WayBack {
    /// How long this program still has.
    pub fn time_left(&self) -> Duration {
        self.until.saturating_duration_since(Instant::now())
    }

    /// The main thread has started a child: the program before must watch this one.
    pub fn started(&mut self, kind: ChildKind, pid: u32) {
        for child in &mut self.letter.children {
            if child.name == kind.name() {
                child.pid = pid;
            }
        }
    }

    /// From now on a panic in any other thread calls `tell` and stops that thread. A release build ends the whole
    /// process on a panic, right after this hook.
    pub fn on_panic(&self, tell: impl Fn() + Send + Sync + 'static) {
        let (armed, main) = (self.armed.clone(), std::thread::current().id());
        let report = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |panic| {
            report(panic);
            if armed.load(Ordering::Acquire) && std::thread::current().id() != main {
                tell();
                loop {
                    std::thread::park();
                }
            }
        }));
    }

    /// Return to the program before (main thread). If even that fails, the process ends and systemd starts a whole
    /// Titan.
    pub fn go_back(self, why: &str) -> ! {
        error!(
            event = "KERNEL_RENEWAL_RETURNS",
            why, "the new program does not take over; back to the one before"
        );
        stop_signals::hold_back();
        let mut letter = self.letter.clone();
        letter.failed_step = Some(why.to_owned());
        // This program may have used some beats already; its snapshot is ahead of all of them.
        if let Ok(Some(saved)) = load_or_default(&self.snapshot) {
            if saved.last_epoch_id > letter.clocks.last_epoch_id {
                letter.clocks = saved;
            }
        }
        let Ok(program) = self.previous.try_clone() else {
            std::process::exit(KernelExitCode::Generic as i32);
        };
        let Ok(sockets) = self.sockets.try_clone() else {
            std::process::exit(KernelExitCode::Generic as i32);
        };
        let e = Renewal {
            letter,
            sockets,
            program,
            previous: None,
        }
        .exec();
        error!(event = "KERNEL_RENEWAL_LOST", err = %e, "no way back; systemd starts anew");
        std::process::exit(KernelExitCode::Generic as i32);
    }
}

impl From<Renewal> for WayBack {
    /// The replacement itself failed: this program goes on, as the one before.
    fn from(r: Renewal) -> Self {
        Self {
            previous: r.previous.unwrap_or(r.program),
            sockets: r.sockets,
            letter: r.letter,
            snapshot: PathBuf::new(),
            until: Instant::now(),
            armed: Arc::default(),
        }
    }
}

impl Drop for WayBack {
    fn drop(&mut self) {
        self.armed.store(false, Ordering::Release);
    }
}

/// Open the program at `path` once and let it say whether it could take over ([`check`]). What comes back is the
/// file that was asked, whatever lies at `path` by then.
pub async fn ask(path: &Path) -> Result<OwnedFd, String> {
    let program = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let asked = tokio::process::Command::new(format!("/proc/self/fd/{}", program.as_raw_fd()))
        .args(std::env::args_os().skip(1))
        .arg("--check-handover")
        .arg(HANDOVER_VERSION.to_string())
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .output();
    let said = tokio::time::timeout(CHECK_LIMIT, asked)
        .await
        .map_err(|_| "the new program did not answer the check in time".to_owned())?
        .map_err(|e| format!("the new program does not start: {e}"))?;
    if said.status.success() && said.stdout.starts_with(CHECK_OK.as_bytes()) {
        return Ok(program.into());
    }
    let reasons = String::from_utf8_lossy(&said.stdout);
    let last_words = String::from_utf8_lossy(&said.stderr);
    let why: String = reasons
        .trim()
        .chars()
        .chain(last_words.trim().chars())
        .take(400)
        .collect();
    Err(format!("the new program refuses ({}): {why}", said.status))
}

/// A program that merely ends well has not answered.
const CHECK_OK: &str = "HANDOVER_CHECK_OK";

/// `--check-handover`: could this program take over from the kernel that runs now? Reads only.
pub fn check(cli: &Cli, version: u32) -> KernelExitCode {
    let reasons = reasons_against(cli, version);
    if reasons.is_empty() {
        println!(
            "{CHECK_OK} version={version} program={}",
            version::full_version()
        );
        return KernelExitCode::Clean;
    }
    for r in &reasons {
        println!("HANDOVER_REFUSED {r}");
    }
    KernelExitCode::ConfigError
}

fn reasons_against(cli: &Cli, version: u32) -> Vec<String> {
    let mut no = Vec::new();
    if version != HANDOVER_VERSION {
        no.push(format!(
            "handover format {version}; this program knows {HANDOVER_VERSION}"
        ));
    }
    let identity = cli.data_dir.join("titan_identity_keypair.json");
    if crate::identity_load::load_identity(&identity, &cli.titan_id).is_err() {
        no.push("the identity does not load".to_owned());
    }
    let shm = cli.effective_shm_dir();
    // Only a kernel that keeps the settings in shared memory has this folder.
    if shm.join("config").is_dir() {
        match config_daemon::check(&cli.config) {
            Ok(report) => no.extend(
                report
                    .errors
                    .iter()
                    .map(|e| format!("setting {} is not valid", e.key)),
            ),
            // Not the error itself: it can quote a line of the file, and this goes on the bus.
            Err(_) => no.push("the settings cannot be read (see --check-config)".to_owned()),
        }
    }
    let slots = titan_state::SlotRegistry::misfits(&shm)
        .into_iter()
        .chain(ConfigSlotSet::misfits(&shm))
        .chain(titan_cgn::cgn_live_weights_fit(&shm).err());
    no.extend(slots.map(|e| format!("shared memory: {e}")));
    // On a ring that is in use this only looks: it is set up already.
    if let Err(e) = titan_fastbus::Ring::attach(&shm.join("fastbus.bin")) {
        no.push(format!("fast bus: {e}"));
    }
    no
}

/// Where the kernel's program lies. In a renewed kernel Linux may only know a replaced file.
pub fn program_path(taken: Option<&TakenOver>) -> io::Result<PathBuf> {
    match taken {
        Some(t) => Ok(t.letter.program.clone()),
        None => std::env::current_exe(),
    }
}

/// Linux names a program started from a descriptor after its number; tools look for ours.
pub fn restore_process_name() {
    // SAFETY: a NUL-terminated constant; Linux copies at most 16 bytes of it.
    if unsafe { libc::prctl(libc::PR_SET_NAME, c"titan-kernel-rs".as_ptr()) } != 0 {
        warn!("the process name could not be set");
    }
}

/// Fail as the test asks for, after everything has been taken over. Not in a release build.
#[cfg(debug_assertions)]
pub async fn fail_on_purpose() -> Result<(), crate::kernel::KernelError> {
    match std::env::var("TITAN_KERNEL_TEST_FAULT").as_deref() {
        Ok("error") => {
            return Err(crate::kernel::KernelError::Persistence(
                "on purpose".to_owned(),
            ))
        }
        Ok("panic") => {
            tokio::spawn(async { panic!("on purpose") });
            std::future::pending::<()>().await;
        }
        Ok("hang") => loop {
            std::thread::park();
        },
        _ => {}
    }
    Ok(())
}

/// Give a test the time to do something between two programs. Not in a release build.
#[cfg(debug_assertions)]
pub async fn dawdle_on_purpose() {
    if std::env::var("TITAN_KERNEL_TEST_FAULT").as_deref() == Ok("slow") {
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Said once by whoever the letter reaches.
pub fn announce(taken: &TakenOver) {
    info!(
        event = "KERNEL_RENEWAL_CONTINUES",
        swap_id = %taken.letter.swap_id,
        returning = taken.letter.failed_step.is_some(),
        from = %taken.letter.old_version,
        children = ?taken.letter.children,
        "this program continues the running kernel"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn a_letter_without_the_fields_of_tomorrow_and_with_unknown_ones_is_understood() {
        let mut v = serde_json::to_value(Letter::new("x".into(), "/bin/k".into())).unwrap();
        v["added_later"] = 1.into();
        let letter: Letter = serde_json::from_value(v).unwrap();
        assert_eq!(letter.swap_id, "x");
    }

    #[test]
    fn every_reason_against_taking_over_is_named() {
        let dir = tempfile::tempdir().unwrap();
        let shm = dir.path().join("shm");
        std::fs::create_dir_all(&shm).unwrap();
        titan_state::Slot::create(shm.join("epoch_counter.bin"), 99, 8).unwrap();
        let cli = Cli::parse_from([
            "k".as_ref(),
            "--titan-id".as_ref(),
            "renewtest".as_ref(),
            "--data-dir".as_ref(),
            dir.path().as_os_str(),
            "--shm-dir".as_ref(),
            shm.as_os_str(),
        ]);
        let no = reasons_against(&cli, HANDOVER_VERSION + 1).join("\n");
        for reason in [
            "handover format",
            "identity",
            "epoch_counter.bin",
            "fast bus",
        ] {
            assert!(no.contains(reason), "{reason} is missing in: {no}");
        }
    }
}
