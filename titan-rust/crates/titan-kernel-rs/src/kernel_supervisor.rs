//! kernel_supervisor — Kernel's child supervisor wrapper.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use thiserror::Error;
use titan_bus::broker::BusBroker;
use titan_core::constants::{
    API_RELOAD_DRAIN_TIMEOUT_S, API_RELOAD_HEALTH_TIMEOUT_S, SUPERVISION_LOG_PATH,
};
use titan_core::supervisor::{
    classify_exit, compute_backoff,
    escalation::kernel_default_decision,
    event::{SupervisionEvent, SupervisionPublisher, SwapStatus},
    restart::RestartDecision,
    ChildSpec, EscalationDecision, MockDepProbe, Supervisor, SupervisorError,
};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

use crate::child_starter::{ChildKind, ChildStarter};
use crate::kernel_child::KernelChild;
use crate::renewal::Letter;
use crate::spawn::{SpawnConfig, SpawnError};
use crate::supervision_log::{JsonlSupervisionPublisher, SupervisionLogError};

/// Canonical child name for the trinity-substrate (titan-trinity-rs) child. MUST match
pub const CHILD_NAME_SUBSTRATE: &str = "trinity-substrate";

/// Canonical child name for the guardian_hcl (L1 supervisor) Python peer. Historically "titan_HCL" (the
/// supervised "python" child); kept stable for the supervision.jsonl audit trail. MUST match
pub const CHILD_NAME_PYTHON: &str = "titan_HCL";

/// the titan_hcl (L2 orchestrator) Python peer.
pub const CHILD_NAME_TITAN_HCL: &str = "titan_hcl";

/// the titan_hcl_api (L3) Python peer.
pub const CHILD_NAME_TITAN_HCL_API: &str = "titan_hcl_api";

/// a deliberate, zero-downtime api code-reload request delivered to the api `watch_loop` from the kernel's
/// inbound `KERNEL_API_RELOAD_REQUEST` bus subscriber. Carries the bus-payload provenance fields (`{reason,
/// requested_by}`) for the audit log.
#[derive(Debug, Clone)]
pub struct ApiReloadCommand {
    /// Free-text reason from the operator (`reload-api` surface).
    pub reason: String,
    /// Who requested the reload (operator identity / host).
    pub requested_by: String,
}

/// What a `watch_loop` iteration woke on: the child exited (crash path) or a planned api-reload command arrived
/// (api child only). Distinguishing these is load-bearing — a planned drain must NOT be classified as a crash
/// (the crash-vs-planned-swap trap).
enum WatchEvent {
    /// The child has ended; its exit status is still with Linux.
    Exit,
    /// A reload command arrived on the api reload channel (`Some`), or the channel closed (`None` → drop reload
    /// capability, keep crash-watching).
    Reload(Option<ApiReloadCommand>),
}

/// Errors during kernel-supervisor setup.
#[derive(Debug, Error)]
pub enum KernelSupervisorError {
    /// Underlying titan-core Supervisor returned an error.
    #[error("supervisor: {0}")]
    Supervisor(#[from] SupervisorError),
    /// Failed to construct the supervision.jsonl publisher.
    #[error("supervision_log: {0}")]
    Log(#[from] SupervisionLogError),
    /// Failed to spawn a child via spawn::spawn_*.
    #[error("spawn {child}: {source}")]
    Spawn {
        /// Child name (substrate / python).
        child: String,
        /// Underlying spawn error.
        #[source]
        source: SpawnError,
    },
}

/// Kernel-level supervisor — tracks substrate + python_main with full restart cascade.
pub struct KernelChildSupervisor {
    /// Wrapped titan-core Supervisor (bookkeeping + decision logic).
    supervisor: Arc<Mutex<Supervisor>>,
    /// supervision.jsonl publisher (writes JSONL + fans to bus broker). Held via Arc shared with the wrapped
    /// Supervisor — the Supervisor invokes it on every state transition; a renewal's answer goes here too.
    publisher: Arc<JsonlSupervisionPublisher>,
    /// Spawn config (binaries, env, paths) — shared by both children.
    spawn_config: Arc<SpawnConfig>,
    /// Starts children from the main thread: first start, respawn and API swap.
    starter: ChildStarter,
    /// Notifies the steady-state loop that we want to exit (e.g. on `EscalationDecision::Terminate`).
    shutdown: CancellationToken,
    /// Whether kernel shutdown is in progress (used to distinguish clean exits during shutdown from unexpected
    /// crashes).
    shutdown_active: Arc<AtomicBool>,
    /// Tokio runtime handle (for spawning watch tasks).
    runtime: tokio::runtime::Handle,
    /// Whether the escalation policy has resolved to terminate (set by any watch task; checked by main loop).
    terminate_requested: Arc<AtomicBool>,
    /// sender half of the api-only reload channel. The kernel's `KERNEL_API_RELOAD_REQUEST` bus subscriber clones
    /// this to hand reload commands to the api `watch_loop`. `None` for every other child; one bounded channel for
    /// the api.
    api_reload_tx: mpsc::Sender<ApiReloadCommand>,
    /// Receiver half — taken once by `spawn_and_watch_titan_hcl_api` and moved into the api watch task's
    /// `tokio::select!`. Wrapped so the single-consumer move is explicit + idempotent-guarded.
    api_reload_rx: Mutex<Option<mpsc::Receiver<ApiReloadCommand>>>,
    /// Broker handle for emitting the `SUPERVISION_API_*` bus events (reloaded / failed / rejected / degraded).
    /// `None` in test fixtures.
    broker: Option<Arc<BusBroker>>,
    /// shm dir (for reading the NEW api's `module_api_reload_state.bin` readiness slot during the health-gate).
    /// Mirrors `spawn_config.shm_dir`.
    shm_dir: PathBuf,
    /// Children the program before this one was watching, until they are watched here.
    handed: Mutex<Vec<HandedChild>>,
    /// A renewal has begun. Set and read under the `supervisor` lock, as `api_swap` is.
    handing_over: AtomicBool,
    /// An API reload is running.
    api_swap: AtomicBool,
    /// The children have been asked to stop. Set and read under the `supervisor` lock.
    children_asked_to_stop: AtomicBool,
}

/// A running child, as one program tells the next about it.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct HandedChild {
    /// Its canonical name.
    pub name: String,
    /// Its process number.
    pub pid: u32,
    /// Restarts in the current intensity window.
    pub restarts: u32,
}

fn ask_to_stop(name: &str, pid: u32) {
    use nix::sys::signal::{kill, Signal};
    use nix::unistd::Pid;
    if pid == 0 {
        return;
    }
    info!(child = %name, pid, "kernel shutdown: SIGTERM to supervised child");
    if let Err(e) = kill(Pid::from_raw(pid as i32), Signal::SIGTERM) {
        warn!(child = %name, pid, err = ?e,
            "kernel shutdown: SIGTERM to child failed (already exited?)");
    }
}

impl KernelChildSupervisor {
    /// Construct a kernel-level supervisor and register substrate + python ChildSpecs.
    pub fn new(
        spawn_config: SpawnConfig,
        starter: ChildStarter,
        boot_generation: u64,
        broker: Option<Arc<BusBroker>>,
        shutdown: CancellationToken,
        runtime: tokio::runtime::Handle,
        handed: Vec<HandedChild>,
    ) -> Result<Arc<Self>, KernelSupervisorError> {
        let log_path: PathBuf = spawn_config.data_dir.join(
            // SUPERVISION_LOG_PATH is "data/supervision.jsonl"; we already
            // joined data_dir so use just the filename.
            std::path::Path::new(SUPERVISION_LOG_PATH)
                .file_name()
                .unwrap_or_else(|| std::ffi::OsStr::new("supervision.jsonl")),
        );
        // Keep a broker handle for SUPERVISION_API_* emits + capture
        // shm_dir for the reload health-gate before spawn_config is moved.
        let broker_for_self = broker.clone();
        let shm_dir = spawn_config.shm_dir.clone();
        let publisher = Arc::new(JsonlSupervisionPublisher::new(
            log_path,
            boot_generation,
            broker,
            runtime.clone(),
        )?);

        // Kernel children have no critical-dep declarations yet (Maker can
        // add via runtime override later via framework).
        let dep_probe = Arc::new(MockDepProbe::default());
        let mut sup = Supervisor::new("kernel", publisher.clone(), dep_probe);

        // Register both ChildSpecs. critical_data_writer=true on both:
        // substrate writes shm slots, python plugin writes inner_memory.db
        // observatory.db etc. Their shutdown discipline matters
        sup.register_child(ChildSpec::new(CHILD_NAME_SUBSTRATE).critical_data_writer())?;
        sup.register_child(ChildSpec::new(CHILD_NAME_PYTHON).critical_data_writer())?;
        sup.register_child(ChildSpec::new(CHILD_NAME_TITAN_HCL).critical_data_writer())?;
        sup.register_child(ChildSpec::new(CHILD_NAME_TITAN_HCL_API))?;

        // bounded api reload channel (depth 8: a reload is a
        // rare operator action; the concurrency guard in P3 rejects overlap
        // anyway, so a small buffer is ample).
        let (api_reload_tx, api_reload_rx) = mpsc::channel::<ApiReloadCommand>(8);

        Ok(Arc::new(Self {
            supervisor: Arc::new(Mutex::new(sup)),
            publisher,
            spawn_config: Arc::new(spawn_config),
            starter,
            shutdown,
            shutdown_active: Arc::new(AtomicBool::new(false)),
            runtime,
            terminate_requested: Arc::new(AtomicBool::new(false)),
            api_reload_tx,
            api_reload_rx: Mutex::new(Some(api_reload_rx)),
            broker: broker_for_self,
            shm_dir,
            handed: Mutex::new(handed),
            handing_over: AtomicBool::new(false),
            api_swap: AtomicBool::new(false),
            children_asked_to_stop: AtomicBool::new(false),
        }))
    }

    /// a clone of the api reload-channel sender for the kernel's `KERNEL_API_RELOAD_REQUEST` bus subscriber to
    /// publish reload commands onto. The api `watch_loop` owns the receiver.
    pub fn api_reload_sender(&self) -> mpsc::Sender<ApiReloadCommand> {
        self.api_reload_tx.clone()
    }

    /// Mark kernel shutdown in progress. Watch tasks observing child exit after this point treat the exit as clean
    /// (graceful cascade). Idempotent.
    pub fn mark_shutdown_active(&self) {
        self.shutdown_active.store(true, Ordering::Release);
    }

    /// explicitly SIGTERM every supervised child (substrate, guardian_hcl, titan_hcl, titan_hcl_api) at
    /// SHUTDOWN_BEGIN, while the bus broker is still alive.
    pub async fn sigterm_children(&self) {
        let sup = self.supervisor.lock();
        self.children_asked_to_stop.store(true, Ordering::Release);
        for (name, pid) in sup.running_pids() {
            ask_to_stop(&name, pid);
        }
    }

    /// A child has been started in place of an earlier one: it is on the list from now on.
    fn now_running(&self, name: &str, pid: u32) -> Result<(), SupervisorError> {
        let mut sup = self.supervisor.lock();
        sup.mark_running(name, pid)?;
        if self.children_asked_to_stop.load(Ordering::Acquire) {
            ask_to_stop(name, pid);
        }
        Ok(())
    }

    /// The pids of currently-tracked children. The orphan reaper (`crate::orphan_reaper`) uses this to distinguish
    /// OUR workers — which each watch loop's `KernelChild::wait()` reaps — from adopted orphans, which nothing else
    /// reaps. It must never reap a pid in this set.
    pub fn tracked_pids(&self) -> std::collections::HashSet<i32> {
        self.supervisor
            .lock()
            .running_pids()
            .into_iter()
            .map(|(_, pid)| pid as i32)
            .collect()
    }

    /// True iff a watch task escalated to Terminate (kernel must exit with code 64 so systemd cascades a fresh
    /// restart per step 6b + escalation range).
    pub fn terminate_requested(&self) -> bool {
        self.terminate_requested.load(Ordering::Acquire)
    }

    /// Watch a child from now on: the one the program before this one was watching, or a new one. `Ok(None)`: this
    /// child is switched off.
    pub async fn start_and_watch(
        self: &Arc<Self>,
        kind: ChildKind,
    ) -> Result<Option<JoinHandle<()>>, KernelSupervisorError> {
        let name = kind.name();
        let (child, restarts) = match self.taken_over(name) {
            Some(running) => running,
            None => {
                let started =
                    self.starter
                        .start(kind, &self.spawn_config)
                        .await
                        .map_err(|source| KernelSupervisorError::Spawn {
                            child: name.to_string(),
                            source,
                        })?;
                match started {
                    Some(child) => (child, 0),
                    None => return Ok(None),
                }
            }
        };
        let pid = child.id();
        self.supervisor.lock().take_over(name, pid, restarts)?;
        info!(
            event = "KERNEL_SUPERVISOR_CHILD_WATCHED",
            child = name,
            pid,
            restarts,
            "child is supervised"
        );
        // only the api takes the single reload receiver.
        let reload_rx = match kind {
            ChildKind::TitanHclApi => self.api_reload_rx.lock().take(),
            _ => None,
        };
        let this = Arc::clone(self);
        let handle = self
            .runtime
            .spawn(async move { this.watch_loop(name, child, kind, reload_rx).await });
        Ok(Some(handle))
    }

    /// The child called `name` that was handed over, and its restart count.
    fn taken_over(&self, name: &str) -> Option<(KernelChild, u32)> {
        let mut handed = self.handed.lock();
        let i = handed.iter().position(|c| c.name == name)?;
        let HandedChild { pid, restarts, .. } = handed.swap_remove(i);
        match KernelChild::watch(pid) {
            Ok(child) => Some((child, restarts)),
            Err(e) => {
                warn!(child = name, pid, err = %e, "handed-over child is gone; starting it anew");
                None
            }
        }
    }

    /// The children a renewal would hand over, or what speaks against renewing now.
    pub fn ready_for_renewal(&self) -> Result<Vec<HandedChild>, String> {
        self.children_to_hand_over(&self.supervisor.lock())
    }

    /// From here on no child is collected, started or replaced: they belong to the next program. One that ends now is
    /// found by it. An error changes nothing.
    pub fn hold_for_renewal(&self) -> Result<Vec<HandedChild>, String> {
        let sup = self.supervisor.lock();
        let children = self.children_to_hand_over(&sup)?;
        self.handing_over.store(true, Ordering::Release);
        Ok(children)
    }

    fn children_to_hand_over(&self, sup: &Supervisor) -> Result<Vec<HandedChild>, String> {
        if self.api_swap.load(Ordering::Acquire) {
            return Err("an API reload is running".to_owned());
        }
        let expected = [
            (ChildKind::Substrate, true),
            (ChildKind::GuardianHcl, self.spawn_config.spawn_guardian_hcl),
            (ChildKind::TitanHcl, self.spawn_config.spawn_titan_hcl),
            (
                ChildKind::TitanHclApi,
                self.spawn_config.spawn_titan_hcl_api,
            ),
        ];
        let running = sup.running_pids();
        let mut children = Vec::new();
        for (kind, _) in expected.into_iter().filter(|(_, on)| *on) {
            let name = kind.name();
            let Some((_, pid)) = running.iter().find(|(n, _)| n == name) else {
                return Err(format!("{name} is not running"));
            };
            children.push(HandedChild {
                name: name.to_owned(),
                pid: *pid,
                restarts: sup.restart_count_in_window(name).unwrap_or(0),
            });
        }
        Ok(children)
    }

    /// Answer a renewal request: `supervision.jsonl` and the bus.
    pub fn answer_renewal(&self, letter: &Letter, status: SwapStatus, failed_step: Option<String>) {
        let answer = SupervisionEvent::SwapSubtreeAck {
            target_root: "kernel".to_owned(),
            swap_id: letter.swap_id.clone(),
            status,
            failed_step,
            old_version: letter.old_version.clone(),
            new_version: crate::version::full_version(),
            total_elapsed_ms: letter.elapsed_ms(),
            ts: std::time::SystemTime::now(),
        };
        info!(event = "KERNEL_RENEWAL_ANSWER", answer = ?answer, "renewal request answered");
        let _ = self.publisher.publish(&answer);
    }

    /// Per-child watch loop: await child exit, classify, decide, respawn or escalate
    async fn watch_loop(
        self: Arc<Self>,
        name: &'static str,
        mut child: KernelChild,
        kind: ChildKind,
        mut reload_rx: Option<mpsc::Receiver<ApiReloadCommand>>,
    ) {
        loop {
            let pid = child.id();

            // Wake on EITHER child exit (crash path) OR — api child only — a
            // planned reload command. `child.ended()` is cancel-safe, so when
            // the reload arm fires we simply re-await on the next iteration.
            let event = match reload_rx.as_mut() {
                Some(rx) => {
                    tokio::select! {
                        _ = child.ended() => WatchEvent::Exit,
                        cmd = rx.recv() => WatchEvent::Reload(cmd),
                    }
                }
                None => {
                    child.ended().await;
                    WatchEvent::Exit
                }
            };

            match event {
                WatchEvent::Reload(Some(cmd)) => {
                    info!(
                        event = "KERNEL_API_RELOAD_RECEIVED",
                        child = name,
                        pid,
                        reason = %cmd.reason,
                        requested_by = %cmd.requested_by,
                        "api reload command received; starting zero-downtime swap"
                    );
                    {
                        let _sup = self.supervisor.lock();
                        if self.handing_over.load(Ordering::Acquire) {
                            return; // the next program has no reload running
                        }
                        self.api_swap.store(true, Ordering::Release);
                    }
                    let swapped = self.run_api_swap(&child).await;
                    self.api_swap.store(false, Ordering::Release);
                    match swapped {
                        Some(new_child) => child = new_child,
                        None => {  }
                    }
                    // reject (not queue) any reload commands
                    // that arrived during the swap. A single swap at a time.
                    if let Some(rx) = reload_rx.as_mut() {
                        while let Ok(rejected) = rx.try_recv() {
                            warn!(
                                event = "SUPERVISION_API_RELOAD_REJECTED",
                                reason = "swap_in_flight",
                                rejected_reason = %rejected.reason,
                                "api reload rejected — a swap was already in-flight"
                            );
                            self.emit_api_event(
                                "SUPERVISION_API_RELOAD_REJECTED",
                                vec![(
                                    "reason".to_string(),
                                    rmpv::Value::String("swap_in_flight".into()),
                                )],
                            );
                        }
                    }
                    continue;
                }
                WatchEvent::Reload(None) => {
                    // Sender dropped (kernel shutdown / no subscriber). Drop the
                    // reload capability and fall back to pure crash-watch so the
                    // loop never spins on a closed channel.
                    warn!(
                        child = name,
                        "api reload channel closed; continuing with crash-watch only"
                    );
                    reload_rx = None;
                    continue;
                }
                WatchEvent::Exit => {}
            }

            let (reason, decision) = {
                let mut sup = self.supervisor.lock();
                if self.handing_over.load(Ordering::Acquire) {
                    return; // the next program finds it ended, and collects it
                }
                let exit_code = child.collect().ok().and_then(|s| s.code());

                // Distinguish clean shutdown cascade from unexpected crash.
                if self.shutdown_active.load(Ordering::Acquire) {
                    info!(
                        event = "SUPERVISION_CHILD_CLEAN_EXIT",
                        child = name,
                        pid,
                        exit_code,
                        "child exited cleanly during kernel shutdown"
                    );
                    return;
                }

                // Unexpected exit — classify + decide.
                let reason = exit_code
                    .map(classify_exit)
                    .unwrap_or(titan_core::supervisor::SupervisionReason::Killed);
                let detail = format!("child={name} pid={pid} exit_code={exit_code:?}");
                match sup.handle_child_exit(name, reason, detail, exit_code) {
                    Ok(d) => (reason, d),
                    Err(e) => {
                        error!(err = ?e, child = name, "supervisor handle_child_exit failed");
                        return;
                    }
                }
            };

            match decision {
                RestartDecision::Respawn { delay } => {
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    info!(
                        event = "SUPERVISION_CHILD_RESPAWNING",
                        child = name,
                        delay_ms = delay.as_millis() as u64,
                        "respawning child"
                    );
                    let respawn = match self.starter.start(kind, &self.spawn_config).await {
                        Ok(Some(c)) => Some(c),
                        Ok(None) => None,
                        Err(e) => {
                            error!(err = ?e, child = name, "respawn failed");
                            None
                        }
                    };
                    match respawn {
                        Some(new_child) => {
                            let new_pid = new_child.id();
                            if let Err(e) = self.now_running(name, new_pid) {
                                error!(err = ?e, child = name, "mark_running failed after respawn");
                                return;
                            }
                            child = new_child;
                            // Continue the loop with the new child.
                        }
                        None => {
                            warn!(
                                child = name,
                                "respawn returned no child; aborting watch loop"
                            );
                            return;
                        }
                    }
                }
                RestartDecision::Escalate { escalation_id } => {
                    if matches!(kind, ChildKind::TitanHclApi) {
                        let restart_count = self
                            .supervisor
                            .lock()
                            .restart_count_in_window(name)
                            .unwrap_or(0);
                        let backoff = compute_backoff(restart_count.max(1));
                        warn!(
                            event = "SUPERVISION_API_DEGRADED",
                            child = name,
                            escalation_id = %escalation_id,
                            restart_count,
                            backoff_s = backoff.as_secs_f64(),
                            "api repeated crash — capped-backoff Continue (NEVER Terminate)"
                        );
                        self.emit_api_event(
                            "SUPERVISION_API_DEGRADED",
                            vec![
                                ("pid".to_string(), rmpv::Value::Nil),
                                (
                                    "restart_count".to_string(),
                                    rmpv::Value::from(restart_count),
                                ),
                                (
                                    "backoff_s".to_string(),
                                    rmpv::Value::from(backoff.as_secs_f64()),
                                ),
                                (
                                    "detail".to_string(),
                                    rmpv::Value::String(
                                        "api escalation → capped-backoff continue".into(),
                                    ),
                                ),
                            ],
                        );
                        // Reset the window so the next exit starts fresh (never
                        // re-escalates immediately → never spins, never gives up).
                        let _ = self.supervisor.lock().reset_restart_counter(name);
                        tokio::time::sleep(backoff).await;
                        let respawn = match self.starter.start(kind, &self.spawn_config).await {
                            Ok(Some(c)) => Some(c),
                            Ok(None) => None,
                            Err(e) => {
                                error!(err = ?e, child = name, "api degraded respawn failed");
                                None
                            }
                        };
                        match respawn {
                            Some(new_child) => {
                                let new_pid = new_child.id();
                                if let Err(e) = self.now_running(name, new_pid) {
                                    error!(err = ?e, child = name, "mark_running failed after api degraded respawn");
                                    return;
                                }
                                child = new_child;
                                continue;
                            }
                            None => {
                                warn!(
                                    child = name,
                                    "api degraded respawn returned no child; aborting watch"
                                );
                                return;
                            }
                        }
                    }

                    let policy_decision = kernel_default_decision(reason);
                    warn!(
                        event = "SUPERVISION_ESCALATION_DECIDED",
                        child = name,
                        escalation_id = %escalation_id,
                        most_common_reason = reason.as_str(),
                        decision = ?policy_decision,
                        "kernel-self escalation decided per default policy"
                    );
                    match policy_decision {
                        EscalationDecision::Continue => {
                            warn!(
                                child = name,
                                "Continue policy: counter reset not yet \
                                 implemented; letting systemd cascade fresh tree"
                            );
                            self.terminate_requested.store(true, Ordering::Release);
                            self.shutdown.cancel();
                            return;
                        }
                        EscalationDecision::Terminate => {
                            error!(
                                child = name,
                                "Terminate policy: kernel will exit with code 64 \
                                 → systemd cascades fresh tree"
                            );
                            self.terminate_requested.store(true, Ordering::Release);
                            self.shutdown.cancel();
                            return;
                        }
                        EscalationDecision::Halt => {
                            warn!(
                                child = name,
                                "Halt policy: leaving child dead; Maker must \
                                 intervene. Periodic CHILD_DOWN reminder follows."
                            );
                            // For Halt: leave the watch task dead; child
                            // stays down. Future: emit periodic CHILD_DOWN
                            // reminder per step 6c.
                            return;
                        }
                    }
                }
                RestartDecision::RespawnBlocked {
                    blocked_dep,
                    recheck_interval,
                } => {
                    warn!(
                        event = "SUPERVISION_DEPENDENCY_BLOCKED",
                        child = name,
                        blocked_dep = %blocked_dep,
                        recheck_ms = recheck_interval.as_millis() as u64,
                        "respawn blocked on dependency; waiting for recovery"
                    );
                    // For now: sleep and exit — Supervisor will reattempt
                    // on next handle_child_exit. Full recheck loop is a
                    // future enhancement (use SupervisionEvent timer thread).
                    tokio::time::sleep(recheck_interval).await;
                    return;
                }
                RestartDecision::NoRestart => {
                    info!(
                        event = "SUPERVISION_CHILD_NO_RESTART",
                        child = name,
                        "child marked restart_on_crash=false; not restarting"
                    );
                    return;
                }
            }
        }
    }

    /// the zero-downtime api swap (runs inside the api watch_loop's reload arm; `old_child` is the tracked OLD api
    /// Child).
    async fn run_api_swap(self: &Arc<Self>, old_child: &KernelChild) -> Option<KernelChild> {
        let old_pid = old_child.id();

        // 1. Spawn NEW (inherits the kernel-owned listen fd; flagged
        //    reload-child so it writes the dedicated readiness slot + defers its
        //    accept loop until warm + self-promotes after OLD exits).
        let new_child = match self
            .starter
            .start(ChildKind::TitanHclApiReload, &self.spawn_config)
            .await
        {
            Ok(Some(c)) => c,
            Ok(None) => {
                warn!("api swap: spawn returned None (disabled); reload is a no-op");
                self.emit_api_event(
                    "SUPERVISION_API_RELOAD_FAILED",
                    vec![
                        ("stage".to_string(), rmpv::Value::String("spawn".into())),
                        ("old_pid".to_string(), rmpv::Value::from(old_pid)),
                        (
                            "detail".to_string(),
                            rmpv::Value::String("spawn disabled".into()),
                        ),
                    ],
                );
                return None;
            }
            Err(e) => {
                error!(err = ?e, "api swap: spawn NEW failed; OLD keeps serving");
                self.emit_api_event(
                    "SUPERVISION_API_RELOAD_FAILED",
                    vec![
                        ("stage".to_string(), rmpv::Value::String("spawn".into())),
                        ("old_pid".to_string(), rmpv::Value::from(old_pid)),
                        (
                            "detail".to_string(),
                            rmpv::Value::String(format!("{e:?}").into()),
                        ),
                    ],
                );
                return None;
            }
        };
        let new_pid = new_child.id();
        info!(
            event = "KERNEL_API_SWAP_SPAWNED_NEW",
            old_pid, new_pid, "api swap: NEW spawned; health-gating"
        );

        // 2. Health-gate NEW (SHM, pid-specific). NEW must reach RUNNING before
        // OLD is touched.
        let health_start = tokio::time::Instant::now();
        let healthy = self.gate_api_health(new_pid).await;
        let health_wait_s = health_start.elapsed().as_secs_f64();

        if !healthy {
            // 3. Rollback — SIGKILL NEW, leave OLD serving.
            warn!(
                event = "KERNEL_API_SWAP_ROLLBACK",
                old_pid,
                new_pid,
                health_wait_s,
                "api swap: NEW did not reach RUNNING in budget; rolling back (OLD keeps serving)"
            );
            new_child.kill();
            let _ = new_child.wait().await;
            self.emit_api_event(
                "SUPERVISION_API_RELOAD_FAILED",
                vec![
                    ("stage".to_string(), rmpv::Value::String("health".into())),
                    ("old_pid".to_string(), rmpv::Value::from(old_pid)),
                    ("new_pid".to_string(), rmpv::Value::from(new_pid)),
                    (
                        "detail".to_string(),
                        rmpv::Value::String("NEW api never reached state=running".into()),
                    ),
                ],
            );
            return None;
        }

        // 4. Drain + retire OLD (SIGTERM graceful; SIGKILL on drain-timeout).
        let drain_start = tokio::time::Instant::now();
        self.drain_old_api(old_child, old_pid).await;
        let drain_s = drain_start.elapsed().as_secs_f64();

        // 5. Adopt NEW (PID swap) + reset the api restart counter (fresh, clean
        //    process → don't carry OLD's crash history into NEW's window).
        if let Err(e) = self.now_running(CHILD_NAME_TITAN_HCL_API, new_pid) {
            error!(err = ?e, "api swap: mark_running(NEW) failed");
        }
        let _ = self
            .supervisor
            .lock()
            .reset_restart_counter(CHILD_NAME_TITAN_HCL_API);
        info!(
            event = "SUPERVISION_API_RELOADED",
            old_pid, new_pid, health_wait_s, drain_s, "api zero-downtime reload complete"
        );
        self.emit_api_event(
            "SUPERVISION_API_RELOADED",
            vec![
                ("old_pid".to_string(), rmpv::Value::from(old_pid)),
                ("new_pid".to_string(), rmpv::Value::from(new_pid)),
                (
                    "health_wait_s".to_string(),
                    rmpv::Value::from(health_wait_s),
                ),
                ("drain_s".to_string(), rmpv::Value::from(drain_s)),
            ],
        );
        Some(new_child)
    }

    /// Poll the NEW api's `module_api_reload_state.bin` readiness slot until `state=="running"` AND `pid==new_pid`
    /// (pid-specific — Preamble state via SHM), bounded by `API_RELOAD_HEALTH_TIMEOUT_S`. Returns `true` once NEW is
    /// healthy, `false` on timeout or when the kernel stops meanwhile.
    async fn gate_api_health(self: &Arc<Self>, new_pid: u32) -> bool {
        let slot_path = self.shm_dir.join("module_api_reload_state.bin");
        let deadline =
            tokio::time::Instant::now() + Duration::from_secs_f64(API_RELOAD_HEALTH_TIMEOUT_S);
        loop {
            if let Some((state, pid)) = read_api_reload_state(&slot_path) {
                if pid == new_pid && state == "running" {
                    return true;
                }
            }
            if self.shutdown.is_cancelled() || tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    /// Drain + retire the OLD api: SIGTERM (uvicorn graceful — finishes in-flight requests, closes WebSockets),
    /// bounded by `API_RELOAD_DRAIN_TIMEOUT_S`; SIGKILL only on drain-timeout. The OLD exit is consumed HERE (not by
    /// the watch_loop's crash arm).
    async fn drain_old_api(self: &Arc<Self>, old_child: &KernelChild, old_pid: u32) {
        // Graceful SIGTERM (tokio's start_kill sends SIGKILL — we want a clean
        // uvicorn shutdown, so signal explicitly via nix).
        if old_pid != 0 {
            use nix::sys::signal::{kill, Signal};
            use nix::unistd::Pid;
            if let Err(e) = kill(Pid::from_raw(old_pid as i32), Signal::SIGTERM) {
                warn!(old_pid, err = ?e, "api drain: SIGTERM to OLD failed; will SIGKILL");
            }
        }
        let drain_timeout = Duration::from_secs_f64(API_RELOAD_DRAIN_TIMEOUT_S);
        match tokio::time::timeout(drain_timeout, old_child.wait()).await {
            Ok(_) => {
                info!(old_pid, "api drain: OLD exited gracefully");
            }
            Err(_) => {
                warn!(
                    old_pid,
                    drain_timeout_s = API_RELOAD_DRAIN_TIMEOUT_S,
                    "api drain: OLD did not exit in budget; SIGKILL"
                );
                old_child.kill();
                let _ = old_child.wait().await;
            }
        }
    }

    /// Emit a `SUPERVISION_API_*` bus event via the kernel broker. A `ts` field is appended automatically. No-op if
    /// no broker (tests).
    fn emit_api_event(&self, topic: &str, mut fields: Vec<(String, rmpv::Value)>) {
        let broker = match &self.broker {
            Some(b) => b.clone(),
            None => return,
        };
        // Append a wall-clock ts (seconds) per the payload schemas.
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        fields.push(("ts".to_string(), rmpv::Value::from(ts)));
        let payload = rmpv::Value::Map(
            fields
                .into_iter()
                .map(|(k, v)| (rmpv::Value::String(k.into()), v))
                .collect(),
        );
        let envelope = match titan_bus::message::encode_simple(
            topic,
            Some("kernel"),
            Some("all"),
            Some(payload),
        ) {
            Ok(b) => b,
            Err(e) => {
                warn!(err = ?e, topic, "emit_api_event: encode failed");
                return;
            }
        };
        let topic_owned = topic.to_string();
        self.runtime.spawn(async move {
            broker
                .publish_local(&topic_owned, "kernel:supervisor", envelope)
                .await;
        });
    }
}

/// Read the api reload-readiness slot (`module_api_reload_state.bin`) and return `(state, pid)` from the msgpack
/// `ModuleStateEntry`, or `None` if the slot is missing / uninitialized / undecodable. Uses the canonical
/// `titan_state::Slot` SeqLock-safe reader (never hand-rolled offset reads).
fn read_api_reload_state(slot_path: &Path) -> Option<(String, u32)> {
    let slot = titan_state::Slot::open(slot_path).ok()?;
    let bytes = slot.read().ok()?;
    if bytes.is_empty() {
        return None;
    }
    let val: rmpv::Value = rmpv::decode::read_value(&mut std::io::Cursor::new(&bytes[..])).ok()?;
    let entries = match val {
        rmpv::Value::Map(m) => m,
        _ => return None,
    };
    let mut state: Option<String> = None;
    let mut pid: Option<u32> = None;
    for (k, v) in entries {
        if let rmpv::Value::String(ks) = &k {
            match ks.as_str() {
                Some("state") => state = v.as_str().map(|s| s.to_string()),
                Some("pid") => pid = v.as_u64().map(|p| p as u32),
                _ => {}
            }
        }
    }
    match (state, pid) {
        (Some(s), Some(p)) => Some((s, p)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use titan_core::supervisor::SupervisionReason;

    #[test]
    fn child_names_match_spec_9a() {
        // Per naming — these are the canonical names that
        // appear in supervision.jsonl + arch_map supervision-log queries.
        assert_eq!(CHILD_NAME_SUBSTRATE, "trinity-substrate");
        assert_eq!(CHILD_NAME_PYTHON, "titan_HCL");
    }

    fn write_reload_slot(path: &std::path::Path, state: &str, pid: u32) {
        let mut slot = titan_state::Slot::create(path, 1, 16384).unwrap();
        let payload = rmpv::Value::Map(vec![
            (
                rmpv::Value::String("state".into()),
                rmpv::Value::String(state.into()),
            ),
            (rmpv::Value::String("pid".into()), rmpv::Value::from(pid)),
        ]);
        let mut buf = Vec::new();
        rmpv::encode::write_value(&mut buf, &payload).unwrap();
        slot.write(&buf).unwrap();
    }

    #[test]
    fn read_api_reload_state_decodes_state_and_pid() {
        // health-gate reader: decodes {state, pid} from the
        // dedicated reload-readiness slot via the canonical SeqLock Slot.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("module_api_reload_state.bin");
        write_reload_slot(&path, "running", 54321);
        assert_eq!(
            read_api_reload_state(&path),
            Some(("running".to_string(), 54321))
        );
    }

    #[test]
    fn read_api_reload_state_reflects_pre_running_state() {
        // A NEW api still booting reports "starting"/"booted" — the gate must
        // see the non-running state (and so keep waiting), never false-pass.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("module_api_reload_state.bin");
        write_reload_slot(&path, "starting", 777);
        let (state, pid) = read_api_reload_state(&path).unwrap();
        assert_eq!(state, "starting");
        assert_eq!(pid, 777);
    }

    #[test]
    fn read_api_reload_state_missing_slot_is_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("does_not_exist.bin");
        assert_eq!(read_api_reload_state(&path), None);
    }

    #[test]
    fn classify_exit_smoke() {
        // Sanity check that classify_exit + kernel_default_decision align
        // on the worst-case escalation paths (load-bearing for cascade).
        assert_eq!(classify_exit(0), SupervisionReason::CleanExit);
        assert_eq!(classify_exit(1), SupervisionReason::Panic);
        assert_eq!(classify_exit(2), SupervisionReason::ConfigError);
        assert_eq!(classify_exit(139), SupervisionReason::Segv);
        assert_eq!(classify_exit(137), SupervisionReason::Killed);

        // Kernel default policy for each reason.
        assert_eq!(
            kernel_default_decision(SupervisionReason::Panic),
            EscalationDecision::Terminate
        );
        assert_eq!(
            kernel_default_decision(SupervisionReason::ConfigError),
            EscalationDecision::Halt
        );
        assert_eq!(
            kernel_default_decision(SupervisionReason::Empty),
            EscalationDecision::Halt
        );
    }
}
