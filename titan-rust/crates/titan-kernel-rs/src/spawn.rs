//! spawn — Spawn `titan-trinity-rs` + `python -u scripts/guardian_hcl.py` per B8 +. Sets all canonical env vars

use std::collections::HashMap;
use std::os::fd::RawFd;
use std::path::PathBuf;
use std::sync::Arc;

use parking_lot::Mutex;
use tokio::process::{Child, Command};
use tracing::{info, warn};

use crate::child_starter::StarterThread;

/// fixed descriptor on which the kernel's pre-bound api listening socket is handed to the `titan_hcl_api` child
/// (systemd `SD_LISTEN_FDS_START` convention: 0/1/2 are stdio, 3 is the first inherited socket).
/// `api_subprocess.py` reads `TITAN_API_LISTEN_FD` and wraps this fd for uvicorn.
const API_CHILD_LISTEN_FD: RawFd = 3;

/// Errors during child spawn.
#[derive(Debug, thiserror::Error)]
pub enum SpawnError {
    /// Failed to spawn the child process (binary not found, perms, etc.).
    #[error("spawn {binary} failed: {source}")]
    SpawnFailed {
        /// Binary path attempted.
        binary: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// The kernel is ending; the thread that starts children no longer takes orders.
    #[error("the kernel is ending; no child is started any more")]
    StarterGone,
}

/// Spawn-time configuration.
#[derive(Debug, Clone)]
pub struct SpawnConfig {
    /// Internal.
    pub titan_id: String,
    /// Boot generation (monotonic counter passed to children).
    pub boot_generation: u64,
    /// Main bus socket path.
    pub bus_socket: PathBuf,
    /// Fast bus path.
    pub fastbus_path: PathBuf,
    /// Shm root dir.
    pub shm_dir: PathBuf,
    /// Data dir.
    pub data_dir: PathBuf,
    /// HKDF-derived authkey hex (32 bytes encoded as 64 hex chars).
    pub authkey_hex: String,
    /// Log level passed to children via env.
    pub log_level: String,
    /// Path to `titan-trinity-rs` binary (renamed from `titan-trinity-rs-placeholder` in chunk C3-3).
    pub substrate_binary: PathBuf,
    /// Path to Python executable (for `python -u scripts/guardian_hcl.py`).
    pub python_executable: Option<PathBuf>,
    /// CWD for Python child (where `scripts/guardian_hcl.py` lives).
    pub python_cwd: Option<PathBuf>,
    /// `false` = skip spawning the L1 supervisor (used by tests). gates `scripts/guardian_hcl.py` (was
    /// `spawn_python_main` gating `scripts/titan_hcl.py --server`).
    pub spawn_guardian_hcl: bool,
    /// `true` = kernel-rs spawns `scripts/titan_hcl.py` as the L2 orchestrator process peer to guardian_hcl (instead
    /// of guardian_hcl Popen-spawning it as a child).
    pub spawn_titan_hcl: bool,
    /// `true` = kernel-rs spawns `scripts/titan_hcl_api.py` as the L3 api peer (instead of guardian.start_all
    /// spawning it as a Guardian-supervised module).
    pub spawn_titan_hcl_api: bool,
    /// raw fd of the kernel-owned api listening socket (socket activation). When `Some`, every api child inherits
    /// this fd (dup'd onto [`API_CHILD_LISTEN_FD`] in its pre-exec hook) and serves uvicorn on it instead of binding
    /// its own — so OLD + NEW share ONE accept queue during a zero-downtime reload (the queue is never destroyed mid-
    /// flight ⇒ zero dropped connections). `None` = standalone boot (tests / api-run-alone): the child self-binds.
    /// The kernel holds the socket for its whole lifetime, so this fd stays valid across api crash-respawns too (no
    /// rebind, no TIME_WAIT gap).
    pub api_listen_fd: Option<RawFd>,
}

impl SpawnConfig {
    /// Compute the canonical env var set per + (sets BOTH new + legacy names during transition).
    pub fn build_child_env(&self, daemon_name: &str) -> HashMap<String, String> {
        let mut env = HashMap::new();
        env.insert("TITAN_KERNEL_TITAN_ID".into(), self.titan_id.clone());
        env.insert(
            "TITAN_KERNEL_BOOT_GENERATION".into(),
            self.boot_generation.to_string(),
        );
        env.insert(
            "TITAN_KERNEL_BUS_SOCKET_PATH".into(),
            self.bus_socket.to_string_lossy().into_owned(),
        );
        env.insert(
            "TITAN_KERNEL_FASTBUS_PATH".into(),
            self.fastbus_path.to_string_lossy().into_owned(),
        );
        env.insert(
            "TITAN_KERNEL_SHM_DIR".into(),
            self.shm_dir.to_string_lossy().into_owned(),
        );
        env.insert(
            "TITAN_KERNEL_DATA_DIR".into(),
            self.data_dir.to_string_lossy().into_owned(),
        );
        env.insert("TITAN_KERNEL_LOG_LEVEL".into(), self.log_level.clone());
        env.insert("TITAN_AUTHKEY_HEX".into(), self.authkey_hex.clone());
        env.insert("TITAN_DAEMON_NAME".into(), daemon_name.into());
        env.insert(
            "TITAN_DAEMON_PARENT_PID".into(),
            std::process::id().to_string(),
        );

        // Legacy aliases per (kernel sets BOTH; consumers can
        // read either; old names removed)
        env.insert("TITAN_BUS_TITAN_ID".into(), self.titan_id.clone());
        env.insert("TITAN_ID".into(), self.titan_id.clone());
        env.insert(
            "TITAN_SHM_ROOT".into(),
            self.shm_dir.to_string_lossy().into_owned(),
        );
        env.insert(
            "TITAN_DATA_DIR".into(),
            self.data_dir.to_string_lossy().into_owned(),
        );

        env.insert("MALLOC_ARENA_MAX".into(), "2".into());

        if let Ok(daemon_bin_dir) = std::env::var("TITAN_DAEMON_BINARY_DIR") {
            env.insert("TITAN_DAEMON_BINARY_DIR".into(), daemon_bin_dir);
        }

        env
    }
}

/// Tracks the spawned children so shutdown can SIGTERM them.
pub struct SpawnedChildren {
    /// Substrate (placeholder; real titan-trinity-rs).
    pub substrate: Mutex<Option<Child>>,
    /// Python L1 supervisor `guardian_hcl` (optional; when `spawn_guardian_hcl=true`). was `python_main` gating
    /// `titan_hcl.py --server`. Field name retained for binary-on-disk handle compatibility.
    pub python_main: Mutex<Option<Child>>,
    /// Python L2 orchestrator `titan_hcl` (peer to guardian_hcl, not its child).
    pub titan_hcl: Mutex<Option<Child>>,
    /// Python L3 `titan_hcl_api` (peer to titan_hcl + guardian_hcl, not a Guardian-supervised module).
    pub titan_hcl_api: Mutex<Option<Child>>,
}

impl SpawnedChildren {
    /// New empty registry.
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            substrate: Mutex::new(None),
            python_main: Mutex::new(None),
            titan_hcl: Mutex::new(None),
            titan_hcl_api: Mutex::new(None),
        })
    }

    /// Send SIGTERM to all live children (best-effort).
    pub async fn sigterm_all(&self) {
        if let Some(mut child) = self.substrate.lock().take() {
            let pid = child.id();
            info!(pid, "kernel: sending SIGTERM to substrate");
            let _ = child.start_kill();
        }
        if let Some(mut child) = self.python_main.lock().take() {
            let pid = child.id();
            info!(pid, "kernel: sending SIGTERM to guardian_hcl (python_main)");
            let _ = child.start_kill();
        }
        if let Some(mut child) = self.titan_hcl.lock().take() {
            let pid = child.id();
            info!(pid, "kernel: sending SIGTERM to titan_hcl");
            let _ = child.start_kill();
        }
        if let Some(mut child) = self.titan_hcl_api.lock().take() {
            let pid = child.id();
            info!(pid, "kernel: sending SIGTERM to titan_hcl_api");
            let _ = child.start_kill();
        }
    }
}

impl Default for SpawnedChildren {
    fn default() -> Self {
        Self {
            substrate: Mutex::new(None),
            python_main: Mutex::new(None),
            titan_hcl: Mutex::new(None),
            titan_hcl_api: Mutex::new(None),
        }
    }
}

/// Spawn the substrate placeholder per B8.
pub fn spawn_substrate(_: &StarterThread, config: &SpawnConfig) -> Result<Child, SpawnError> {
    let env = config.build_child_env("trinity-substrate");
    let mut cmd = Command::new(&config.substrate_binary);
    cmd.env_clear().envs(env).kill_on_drop(false);

    info!(
        binary = ?config.substrate_binary,
        titan_id = %config.titan_id,
        "kernel: spawning substrate placeholder"
    );

    cmd.spawn().map_err(|source| SpawnError::SpawnFailed {
        binary: config.substrate_binary.to_string_lossy().into_owned(),
        source,
    })
}

/// Spawn `python -u scripts/guardian_hcl.py`. Returns `Ok(None)` if `spawn_guardian_hcl=false` (tests).
pub fn spawn_guardian_hcl(
    _: &StarterThread,
    config: &SpawnConfig,
) -> Result<Option<Child>, SpawnError> {
    if !config.spawn_guardian_hcl {
        return Ok(None);
    }
    let python = config
        .python_executable
        .as_ref()
        .ok_or_else(|| SpawnError::SpawnFailed {
            binary: "python".into(),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "python_executable not configured",
            ),
        })?;
    let cwd = config
        .python_cwd
        .as_ref()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    let mut env = config.build_child_env("guardian_hcl");
    for key in ["PATH", "HOME", "USER", "LANG", "LC_ALL", "TZ"] {
        if let Ok(v) = std::env::var(key) {
            env.entry(key.into()).or_insert(v);
        }
    }

    let mut cmd = Command::new(python);
    cmd.arg("-u")
        .arg("scripts/guardian_hcl.py")
        .current_dir(&cwd)
        .env_clear()
        .envs(env)
        .kill_on_drop(false);

    info!(
        python = ?python,
        cwd = ?cwd,
        titan_id = %config.titan_id,
        "kernel: spawning python -u scripts/guardian_hcl.py"
    );

    let child = cmd.spawn().map_err(|source| {
        warn!(err = ?source, "guardian_hcl spawn failed");
        SpawnError::SpawnFailed {
            binary: python.to_string_lossy().into_owned(),
            source,
        }
    })?;
    Ok(Some(child))
}

/// Spawn `python -u scripts/titan_hcl.py` per /. Returns Ok(None) if spawn_titan_hcl=false (tests).
pub fn spawn_titan_hcl(
    _: &StarterThread,
    config: &SpawnConfig,
) -> Result<Option<Child>, SpawnError> {
    if !config.spawn_titan_hcl {
        return Ok(None);
    }
    let python = config
        .python_executable
        .as_ref()
        .ok_or_else(|| SpawnError::SpawnFailed {
            binary: "python".into(),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "python_executable not configured",
            ),
        })?;
    let cwd = config
        .python_cwd
        .as_ref()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    let mut env = config.build_child_env("titan_hcl");
    // single-writer: only titan_hcl publishes titan_hcl_state.bin.
    env.insert("TITAN_HCL_STATE_WRITER_CANONICAL".into(), "1".into());
    for key in ["PATH", "HOME", "USER", "LANG", "LC_ALL", "TZ"] {
        if let Ok(v) = std::env::var(key) {
            env.entry(key.into()).or_insert(v);
        }
    }

    let mut cmd = Command::new(python);
    cmd.arg("-u")
        .arg("scripts/titan_hcl.py")
        .current_dir(&cwd)
        .env_clear()
        .envs(env)
        .kill_on_drop(false);

    info!(
        python = ?python,
        cwd = ?cwd,
        titan_id = %config.titan_id,
        "kernel: spawning python -u scripts/titan_hcl.py"
    );

    let child = cmd.spawn().map_err(|source| {
        warn!(err = ?source, "titan_hcl spawn failed");
        SpawnError::SpawnFailed {
            binary: python.to_string_lossy().into_owned(),
            source,
        }
    })?;
    Ok(Some(child))
}

/// Spawn `python -u scripts/titan_hcl_api.py` Returns Ok(None) if spawn_titan_hcl_api=false (tests).
pub fn spawn_titan_hcl_api(
    on: &StarterThread,
    config: &SpawnConfig,
) -> Result<Option<Child>, SpawnError> {
    spawn_titan_hcl_api_inner(on, config, false)
}

/// spawn the NEW api process for a kernel-driven zero-downtime reload swap. Identical to [`spawn_titan_hcl_api`]
/// but additionally flags the child as a reload child (`TITAN_API_RELOAD_CHILD=1`) so `api_main.py` writes its
/// readiness to the dedicated `module_api_reload_state.bin` slot (the kernel health-gates on it, pid-specific)
/// and self-promotes to the canonical slot only after OLD exits — keeping every state slot single-writer.
pub fn spawn_titan_hcl_api_reload_child(
    on: &StarterThread,
    config: &SpawnConfig,
) -> Result<Option<Child>, SpawnError> {
    spawn_titan_hcl_api_inner(on, config, true)
}

/// Build the full child env for a `titan_hcl_api` spawn. Pure (no spawn) so the env contract is unit-testable.
fn build_api_child_env(config: &SpawnConfig, reload_child: bool) -> HashMap<String, String> {
    let mut env = config.build_child_env("titan_hcl_api");
    for key in ["PATH", "HOME", "USER", "LANG", "LC_ALL", "TZ"] {
        if let Ok(v) = std::env::var(key) {
            env.entry(key.into()).or_insert(v);
        }
    }
    if config.api_listen_fd.is_some() {
        env.insert(
            "TITAN_API_LISTEN_FD".into(),
            API_CHILD_LISTEN_FD.to_string(),
        );
    }
    if reload_child {
        env.insert("TITAN_API_RELOAD_CHILD".into(), "1".into());
    }
    env
}

fn spawn_titan_hcl_api_inner(
    _: &StarterThread,
    config: &SpawnConfig,
    reload_child: bool,
) -> Result<Option<Child>, SpawnError> {
    if !config.spawn_titan_hcl_api {
        return Ok(None);
    }
    let python = config
        .python_executable
        .as_ref()
        .ok_or_else(|| SpawnError::SpawnFailed {
            binary: "python".into(),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "python_executable not configured",
            ),
        })?;
    let cwd = config
        .python_cwd
        .as_ref()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    let env = build_api_child_env(config, reload_child);

    let mut cmd = Command::new(python);
    cmd.arg("-u")
        .arg("scripts/titan_hcl_api.py")
        .current_dir(&cwd)
        .env_clear()
        .envs(env)
        .kill_on_drop(false);

    if let Some(listen_fd) = config.api_listen_fd {
        unsafe {
            cmd.pre_exec(move || {
                if libc::dup2(listen_fd, API_CHILD_LISTEN_FD) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    info!(
        python = ?python,
        cwd = ?cwd,
        titan_id = %config.titan_id,
        "kernel: spawning python -u scripts/titan_hcl_api.py"
    );

    let child = cmd.spawn().map_err(|source| {
        warn!(err = ?source, "titan_hcl_api spawn failed");
        SpawnError::SpawnFailed {
            binary: python.to_string_lossy().into_owned(),
            source,
        }
    })?;
    Ok(Some(child))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn test_config() -> SpawnConfig {
        SpawnConfig {
            titan_id: "T1".into(),
            boot_generation: 1,
            bus_socket: PathBuf::from("/tmp/test_bus.sock"),
            fastbus_path: PathBuf::from("/tmp/test_fastbus.bin"),
            shm_dir: PathBuf::from("/tmp/test_shm"),
            data_dir: PathBuf::from("/tmp/test_data"),
            authkey_hex: "00".repeat(32),
            log_level: "info".into(),
            substrate_binary: PathBuf::from("/nonexistent/binary"),
            python_executable: None,
            python_cwd: None,
            spawn_guardian_hcl: false,
            spawn_titan_hcl: false,
            spawn_titan_hcl_api: false,
            api_listen_fd: None,
        }
    }

    #[test]
    fn build_child_env_sets_canonical_and_legacy_names() {
        let cfg = test_config();
        let env = cfg.build_child_env("trinity-substrate");
        assert_eq!(env.get("TITAN_KERNEL_TITAN_ID"), Some(&"T1".to_string()));
        assert_eq!(env.get("TITAN_ID"), Some(&"T1".to_string())); // legacy
        assert_eq!(env.get("TITAN_AUTHKEY_HEX"), Some(&"00".repeat(32)));
        assert_eq!(env.get("MALLOC_ARENA_MAX"), Some(&"2".to_string()));
        assert_eq!(
            env.get("TITAN_DAEMON_NAME"),
            Some(&"trinity-substrate".to_string())
        );
    }

    #[test]
    fn build_child_env_includes_parent_pid() {
        let cfg = test_config();
        let env = cfg.build_child_env("x");
        assert_eq!(
            env.get("TITAN_DAEMON_PARENT_PID"),
            Some(&std::process::id().to_string())
        );
    }

    #[test]
    fn api_child_env_socket_activation_contract() {
        // when the kernel owns the listening socket, the child
        // gets TITAN_API_LISTEN_FD (= fd 3) and NEVER the retired
        // TITAN_API_REUSEPORT. Reload child also gets TITAN_API_RELOAD_CHILD.
        let mut cfg = test_config();
        cfg.api_listen_fd = Some(7);

        let normal = build_api_child_env(&cfg, false);
        assert_eq!(
            normal.get("TITAN_API_LISTEN_FD"),
            Some(&API_CHILD_LISTEN_FD.to_string())
        );
        assert_eq!(normal.get("TITAN_API_REUSEPORT"), None);
        assert_eq!(normal.get("TITAN_API_RELOAD_CHILD"), None);

        let reload = build_api_child_env(&cfg, true);
        assert_eq!(
            reload.get("TITAN_API_LISTEN_FD"),
            Some(&API_CHILD_LISTEN_FD.to_string())
        );
        assert_eq!(reload.get("TITAN_API_RELOAD_CHILD"), Some(&"1".to_string()));
    }

    #[test]
    fn api_child_env_standalone_has_no_listen_fd() {
        // No kernel socket (standalone / api-run-alone) ⇒ no TITAN_API_LISTEN_FD
        // ⇒ api_subprocess self-binds.
        let cfg = test_config(); // api_listen_fd = None
        let env = build_api_child_env(&cfg, false);
        assert_eq!(env.get("TITAN_API_LISTEN_FD"), None);
        assert_eq!(env.get("TITAN_API_REUSEPORT"), None);
    }

    #[test]
    fn spawn_substrate_fails_for_missing_binary() {
        let cfg = test_config();
        let result = spawn_substrate(&StarterThread::for_test(), &cfg);
        assert!(matches!(result, Err(SpawnError::SpawnFailed { .. })));
    }

    #[test]
    fn spawn_guardian_hcl_returns_none_when_disabled() {
        let cfg = test_config();
        let result = spawn_guardian_hcl(&StarterThread::for_test(), &cfg).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn spawn_titan_hcl_returns_none_when_disabled() {
        let cfg = test_config();
        let result = spawn_titan_hcl(&StarterThread::for_test(), &cfg).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn spawn_titan_hcl_api_returns_none_when_disabled() {
        let cfg = test_config();
        let result = spawn_titan_hcl_api(&StarterThread::for_test(), &cfg).unwrap();
        assert!(result.is_none());
    }
}
