//! kernel — Top-level `Kernel` struct + `Kernel::run()` boot orchestrator.

use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Mutex as AsyncMutex;
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

use titan_bus::BusBroker;
use titan_cgn::start_cgn_live_weights;
use titan_clocks::{run_circadian_loop, run_pi_heartbeat_loop, EpochTickPublisher};
use titan_core::constants::{
    BUS_API_HTTP_PORT_DEFAULT, KERNEL_PYTHON_DRAIN_GRACE_S, KERNEL_SHUTDOWN_GRACE_S,
};
use titan_state::{ShmStart, Slot, SlotRegistry};

use crate::broker_publisher::BrokerEpochPublisher;
use crate::child_starter::ChildStarter;
use crate::cli::Cli;
use crate::exit::KernelExitCode;
use crate::fastbus_publisher::spawn_kernel_fastbus_publisher;
use crate::identity_load::load_identity;
use crate::kernel_supervisor::KernelChildSupervisor;
use crate::persistence::{load_or_default, run_snapshot_loop, write_snapshot, KernelClocks};
use crate::spawn::{SpawnConfig, SpawnedChildren};

/// Kernel boot + run errors.
#[derive(Debug, thiserror::Error)]
pub enum KernelError {
    /// Identity load failed → exit 3.
    #[error("identity load failed")]
    Identity,
    /// Slot registry creation failed → exit 5.
    #[error("shm slot registry creation failed: {0}")]
    SlotRegistry(String),
    /// CGN slot creation failed → exit 5.
    #[error("cgn_live_weights creation failed: {0}")]
    CgnSlot(String),
    /// Bus broker bind failed → exit 4.
    #[error("bus broker start failed: {0}")]
    BrokerStart(String),
    /// Fastbus attach failed → exit 5 (shm). chunk C3-6 addition.
    #[error("fastbus attach failed: {0}")]
    FastbusAttach(String),
    /// The merged configuration violates the canonical schema → exit 2. The kernel never boots non-canonical.
    #[error("configuration is not canonical: {0}")]
    ConfigInvalid(String),
    /// Substrate placeholder spawn failed → exit 6.
    #[error("substrate spawn failed: {0}")]
    SubstrateSpawn(String),
    /// L0 persistence error.
    #[error("L0 persistence error: {0}")]
    Persistence(String),
    /// Kernel-supervisor wiring failed ( Gap B).
    #[error("kernel supervisor failed: {0}")]
    Supervisor(String),
}

impl KernelError {
    /// Map to canonical exit code
    pub fn to_exit_code(&self) -> KernelExitCode {
        match self {
            KernelError::Identity => KernelExitCode::IdentityLoadFailure,
            KernelError::SlotRegistry(_)
            | KernelError::CgnSlot(_)
            | KernelError::FastbusAttach(_) => KernelExitCode::ShmCreateFailure,
            KernelError::BrokerStart(_) => KernelExitCode::BusBindFailure,
            KernelError::ConfigInvalid(_) => KernelExitCode::ConfigError,
            KernelError::SubstrateSpawn(_) => KernelExitCode::ChildLimitReached,
            KernelError::Persistence(_) => KernelExitCode::Generic,
            KernelError::Supervisor(_) => KernelExitCode::Generic,
        }
    }
}

/// Optional knobs for tests + ops.
pub struct KernelRunOptions {
    /// `false` → skip spawning the substrate placeholder (tests).
    pub spawn_substrate: bool,
    /// `false` → skip spawning `python -u scripts/guardian_hcl.py` (tests).
    pub spawn_guardian_hcl: bool,
    /// `false` → skip spawning `python -u scripts/titan_hcl.py` (tests). Production main.rs flips TRUE per peer-spawn
    /// architecture.
    pub spawn_titan_hcl: bool,
    /// `false` → skip spawning `python -u scripts/titan_hcl_api.py` (tests). Production main.rs flips TRUE so api
    /// becomes a kernel-rs peer to titan_hcl + guardian_hcl.
    pub spawn_titan_hcl_api: bool,
    /// Path to the substrate placeholder binary. None → use a default resolved relative to `target/debug/`.
    pub substrate_binary: Option<PathBuf>,
    /// Auto-shutdown after this duration (tests). `None` → run until SIGTERM.
    pub auto_shutdown_after: Option<Duration>,
}

impl Default for KernelRunOptions {
    fn default() -> Self {
        Self {
            spawn_substrate: true,
            // spawn_*_hcl* default FALSE so test fixtures don't have to
            // tear down Python children. PRODUCTION main.rs explicitly flips
            // these to TRUE per peer-spawn architecture.
            spawn_guardian_hcl: false,
            spawn_titan_hcl: false,
            spawn_titan_hcl_api: false,
            substrate_binary: None,
            auto_shutdown_after: None,
        }
    }
}

/// read `[api].host` / `[api].port` from `config.toml` (the `--config` path). Returns `(host, port)` as `Option`s
/// — `None` for any key that is absent, the file unreadable, or the TOML unparseable (the caller then falls back
/// to env / the canonical default). This keeps `config.toml` the single source of truth for the api port the
/// kernel binds.
fn read_api_bind_from_config(config_path: &std::path::Path) -> (Option<String>, Option<u16>) {
    let txt = match std::fs::read_to_string(config_path) {
        Ok(t) => t,
        Err(e) => {
            warn!(path = %config_path.display(), err = %e,
                "api socket: config unreadable — using env/default port");
            return (None, None);
        }
    };
    let val: toml::Value = match txt.parse() {
        Ok(v) => v,
        Err(e) => {
            warn!(path = %config_path.display(), err = %e,
                "api socket: config TOML parse failed — using env/default port");
            return (None, None);
        }
    };
    let api = val.get("api");
    let host = api
        .and_then(|a| a.get("host"))
        .and_then(|h| h.as_str())
        .map(str::to_owned);
    let port = api
        .and_then(|a| a.get("port"))
        .and_then(toml::Value::as_integer)
        .and_then(|p| u16::try_from(p).ok());
    (host, port)
}

/// bind the kernel-owned api listening socket (socket activation). The kernel binds ONCE and holds the socket for
/// its whole lifetime; every api child (boot + every zero-downtime reload) inherits this exact fd (dup'd to
/// `TITAN_API_LISTEN_FD` in its pre-exec hook) and serves uvicorn on it — so OLD + NEW share ONE never-destroyed
/// accept queue across a swap ⇒ zero dropped connections (OLD closing its dup only decrements the socket
/// refcount; the kernel + NEW keep the queue alive).
fn bind_api_listen_socket(config_path: &std::path::Path) -> Option<socket2::Socket> {
    use socket2::{Domain, Protocol, SockAddr, Socket, Type};
    let (cfg_host, cfg_port) = read_api_bind_from_config(config_path);
    let host = std::env::var("TITAN_API_HOST")
        .ok()
        .or(cfg_host)
        .unwrap_or_else(|| "0.0.0.0".to_string());
    let port: u16 = std::env::var("TITAN_API_PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .or(cfg_port)
        .unwrap_or(BUS_API_HTTP_PORT_DEFAULT as u16);
    let ip: std::net::IpAddr = host.parse().unwrap_or_else(|e| {
        warn!(host = %host, err = %e, "api socket: invalid TITAN_API_HOST; using 0.0.0.0");
        std::net::IpAddr::from([0u8, 0, 0, 0])
    });
    let domain = if ip.is_ipv6() {
        Domain::IPV6
    } else {
        Domain::IPV4
    };
    let addr = std::net::SocketAddr::new(ip, port);
    let sock = match Socket::new(domain, Type::STREAM, Some(Protocol::TCP)) {
        Ok(s) => s,
        Err(e) => {
            warn!(err = %e, "api socket: socket() failed — api will self-bind");
            return None;
        }
    };
    if let Err(e) = sock.set_reuse_address(true) {
        warn!(err = %e, "api socket: SO_REUSEADDR failed (continuing)");
    }
    if let Err(e) = sock.bind(&SockAddr::from(addr)) {
        warn!(addr = %addr, err = %e,
            "api socket: bind failed — api will self-bind (reloads not zero-downtime)");
        return None;
    }
    // SOMAXCONN-class backlog (matches uvicorn's default 2048-ish accept depth).
    if let Err(e) = sock.listen(1024) {
        warn!(addr = %addr, err = %e, "api socket: listen failed — api will self-bind");
        return None;
    }
    info!(
        event = "BOOT_B8_5_API_LISTEN_BOUND",
        addr = %addr,
        fd = sock.as_raw_fd(),
        "kernel api listening socket bound (socket activation)"
    );
    Some(sock)
}

/// Run the kernel from boot to shutdown. Returns exit code.
pub async fn run(
    cli: &Cli,
    options: KernelRunOptions,
    starter: ChildStarter,
) -> Result<KernelExitCode, KernelError> {
    let titan_id = cli.titan_id.as_str();
    let shm_dir = cli.effective_shm_dir();
    let bus_socket = cli.effective_bus_socket();
    let data_dir = cli.data_dir.clone();
    let identity_path = data_dir.join("titan_identity_keypair.json");

    info!(event = "BOOT_B1_IDENTITY_LOAD", path = ?identity_path, "B1 identity load");
    let identity = load_identity(&identity_path, titan_id).map_err(|_| KernelError::Identity)?;

    info!(event = "BOOT_B2_AUTHKEY_DERIVE", "B2 HKDF authkey derive");
    let authkey = titan_core::authkey::derive_bus_authkey(identity.secret_seed.as_slice())
        .map_err(|_e| KernelError::Identity)?;
    let authkey_hex = hex::encode(authkey);

    info!(event = "BOOT_B3_SHM_SLOTS", dir = ?shm_dir, "B3 shm slot registry");
    let registry = SlotRegistry::start(&shm_dir, ShmStart::Fresh)
        .map_err(|e| KernelError::SlotRegistry(format!("{e:?}")))?;
    let _cgn_slot: Slot = start_cgn_live_weights(&shm_dir, ShmStart::Fresh)
        .map_err(|e| KernelError::CgnSlot(format!("{e:?}")))?;
    info!(
        event = "BOOT_B3_SHM_SLOTS_DONE",
        kernel_slots = registry.count(),
        "B3 created kernel-owned shm slots + cgn_live_weights"
    );

    let config_daemon_enabled = std::env::var("TITAN_KERNEL_CONFIG_DAEMON")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let config_slots = if config_daemon_enabled {
        let schema_path = crate::config_daemon::schema_path_for(&cli.config);
        match crate::config_schema::ConfigSchema::load(&schema_path) {
            Ok(schema) => {
                let schema = Arc::new(schema);
                match crate::config_daemon::ConfigSlotSet::seed(
                    &shm_dir,
                    &cli.config,
                    &schema,
                    true,
                    ShmStart::Fresh,
                ) {
                    Ok(set) => {
                        info!(
                            event = "CONFIG_DAEMON_SEEDED",
                            sections = set.section_count(),
                            schema_keys = schema.len(),
                            "config-as-SHM-state slots seeded"
                        );
                        Some((set, schema))
                    }
                    Err(e) => {
                        error!(event = "CONFIG_DAEMON_SEED_FAIL", err = %e,
                            "config seed failed — refusing to boot");
                        return Err(KernelError::ConfigInvalid(e));
                    }
                }
            }
            Err(e) => {
                warn!(event = "CONFIG_DAEMON_NO_SCHEMA", path = ?schema_path, err = %e,
                    "config_schema.toml not loadable — config daemon disabled");
                None
            }
        }
    } else {
        info!(
            event = "CONFIG_DAEMON_DISABLED",
            "config daemon disabled via env"
        );
        None
    };

    info!(event = "BOOT_B4_BUS_BIND", path = ?bus_socket, "B4 bus broker bind");
    let mut broker = BusBroker::new(titan_id, authkey.to_vec());
    broker
        .start(&bus_socket)
        .await
        .map_err(|e| KernelError::BrokerStart(format!("{e:?}")))?;
    let broker = Arc::new(broker);
    info!(
        event = "BOOT_B4_BUS_BIND_DONE",
        path = ?bus_socket,
        "B4 bus broker bound + accept loop running"
    );

    // B7: load L0 snapshot
    let l0_snapshot_path = data_dir.join("l0_snapshot.bin");
    let prev_snapshot = load_or_default(&l0_snapshot_path)
        .map_err(|e| KernelError::Persistence(format!("{e:?}")))?;
    let clocks = KernelClocks::continue_from(prev_snapshot.as_ref());
    let boot_generation = clocks.boot_generation();
    info!(
        event = "BOOT_B7_SNAPSHOT_LOAD",
        boot_generation,
        prev_existed = prev_snapshot.is_some(),
        continues_from_beat = clocks.pi.lock().epoch_id(),
        "B7 L0 snapshot loaded"
    );

    // B6: clocks. Wrap each kernel-managed slot we'll write to in
    // Arc<AsyncMutex<Slot>> so async loops can lock + write.
    info!(event = "BOOT_B6_CLOCKS_START", "B6 starting clocks");
    let circadian_slot = Arc::new(AsyncMutex::new(
        Slot::open(shm_dir.join("circadian.bin"))
            .map_err(|e| KernelError::SlotRegistry(format!("{e:?}")))?,
    ));
    let pi_slot = Arc::new(AsyncMutex::new(
        Slot::open(shm_dir.join("pi_heartbeat.bin"))
            .map_err(|e| KernelError::SlotRegistry(format!("{e:?}")))?,
    ));
    let epoch_slot = Arc::new(AsyncMutex::new(
        Slot::open(shm_dir.join("epoch_counter.bin"))
            .map_err(|e| KernelError::SlotRegistry(format!("{e:?}")))?,
    ));

    // Stays given once given: a loop that is busy when the stop comes still sees it afterwards.
    let shutdown = CancellationToken::new();

    let runtime_handle = tokio::runtime::Handle::current();
    let epoch_publisher: Arc<dyn EpochTickPublisher> = Arc::new(BrokerEpochPublisher::new(
        broker.clone(),
        runtime_handle.clone(),
    ));

    let circadian_handle = {
        let clock = clocks.circadian.clone();
        let slot = circadian_slot.clone();
        let shutdown = shutdown.clone();
        tokio::spawn(async move { run_circadian_loop(clock, slot, shutdown).await })
    };
    let pi_handle = {
        let clock = clocks.pi.clone();
        let pi = pi_slot.clone();
        let epoch = epoch_slot.clone();
        let pub_ = epoch_publisher.clone();
        let shutdown = shutdown.clone();
        tokio::spawn(async move { run_pi_heartbeat_loop(clock, pi, epoch, pub_, shutdown).await })
    };

    // B11: L0 snapshot loop
    info!(
        event = "BOOT_B11_PERSISTENCE_LOOP",
        "B11 L0 snapshot loop start"
    );
    let snapshot_handle = {
        let path = l0_snapshot_path.clone();
        let clocks = clocks.clone();
        let shutdown = shutdown.clone();
        tokio::spawn(async move { run_snapshot_loop(path, clocks, shutdown).await })
    };

    // B6.5: config-daemon watch loop. Spawned here
    // (still BEFORE the B8 python spawn) so the slots stay live + re-applied on
    // file change. `None` ⇒ daemon disabled/seed-failed this boot (already logged).
    let config_watch_handle = config_slots.map(|(set, schema)| {
        let broker = broker.clone();
        let shutdown = shutdown.clone();
        tokio::spawn(async move {
            crate::config_daemon::run_config_watch_loop(
                set,
                schema,
                shutdown,
                move |topic, payload| {
                    let broker = broker.clone();
                    async move {
                        broker.publish_local(topic, "config_daemon", payload).await;
                    }
                },
            )
            .await
        })
    });

    let fastbus_path = shm_dir.join("fastbus.bin");
    info!(
        event = "BOOT_B7_5_FASTBUS_ATTACH",
        path = ?fastbus_path,
        "kernel fastbus producer attach"
    );
    let fastbus_handle = spawn_kernel_fastbus_publisher(fastbus_path.clone(), shutdown.clone())
        .map_err(|e| KernelError::FastbusAttach(format!("{e:?}")))?;
    info!(
        event = "BOOT_B7_5_FASTBUS_ATTACH_DONE",
        "kernel fastbus producer running"
    );

    // B8: spawn substrate (real titan-trinity-rs since chunk C3-3 rename)
    let substrate_binary = options.substrate_binary.unwrap_or_else(|| {
        // Default location: same directory as kernel binary
        std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|p| p.join("titan-trinity-rs")))
            .unwrap_or_else(|| PathBuf::from("titan-trinity-rs"))
    });

    let api_listen_socket = if options.spawn_titan_hcl_api {
        bind_api_listen_socket(&cli.config)
    } else {
        None
    };
    let api_listen_fd = api_listen_socket.as_ref().map(|s| s.as_raw_fd());

    let spawn_config = SpawnConfig {
        titan_id: titan_id.into(),
        boot_generation,
        bus_socket: bus_socket.clone(),
        fastbus_path: shm_dir.join("fastbus.bin"),
        shm_dir: shm_dir.clone(),
        data_dir: data_dir.clone(),
        authkey_hex: authkey_hex.clone(),
        log_level: format!("{:?}", cli.log_level).to_lowercase(),
        substrate_binary,
        python_executable: std::env::var_os("PYTHON")
            .or_else(|| Some("python3".into()))
            .map(PathBuf::from),
        python_cwd: std::env::current_dir().ok(),
        spawn_guardian_hcl: options.spawn_guardian_hcl,
        spawn_titan_hcl: options.spawn_titan_hcl,
        spawn_titan_hcl_api: options.spawn_titan_hcl_api,
        api_listen_fd,
    };

    let kernel_supervisor = KernelChildSupervisor::new(
        spawn_config.clone(),
        starter,
        boot_generation,
        Some(broker.clone()),
        shutdown.clone(),
        runtime_handle.clone(),
        &data_dir,
    )
    .map_err(|e| KernelError::Supervisor(format!("{e:?}")))?;

    let children = SpawnedChildren::new();

    let _orphan_reaper_handle = {
        let ks = kernel_supervisor.clone();
        let shutdown = shutdown.clone();
        tokio::spawn(
            async move { crate::orphan_reaper::run_orphan_reaper_loop(ks, shutdown).await },
        )
    };

    let mut substrate_watch_handle: Option<tokio::task::JoinHandle<()>> = None;
    let mut python_watch_handle: Option<tokio::task::JoinHandle<()>> = None;
    let mut titan_hcl_watch_handle: Option<tokio::task::JoinHandle<()>> = None;
    let mut titan_hcl_api_watch_handle: Option<tokio::task::JoinHandle<()>> = None;

    if options.spawn_substrate {
        info!(
            event = "BOOT_B8_SPAWN_SUBSTRATE",
            "B8 spawning substrate via KernelChildSupervisor"
        );
        match kernel_supervisor.spawn_and_watch_substrate().await {
            Ok(handle) => {
                substrate_watch_handle = handle;
                info!("B8 substrate watch task running");
            }
            Err(e) => {
                return Err(KernelError::SubstrateSpawn(format!("{e:?}")));
            }
        }
    } else {
        info!("B8 substrate spawn skipped (test mode)");
    }

    // B9: spawn python_main via supervisor
    if options.spawn_guardian_hcl {
        info!(
            event = "BOOT_B9_SPAWN_PYTHON",
            "B9 spawning python -m titan_hcl via KernelChildSupervisor"
        );
        match kernel_supervisor.spawn_and_watch_python().await {
            Ok(Some(handle)) => {
                python_watch_handle = Some(handle);
                info!("B9 python_main watch task running");
            }
            Ok(None) => {
                info!("B9 python_main spawn returned None (disabled)");
            }
            Err(e) => {
                // Per: Python crashes are not fatal at boot
                // log + continue. The supervisor's max_restarts handles
                // sustained-failure mode via escalation.
                warn!(err = ?e, "B9 python_main spawn failed; continuing without");
            }
        }
    } else {
        info!("B9 python_main spawn skipped (default off)");
    }

    if options.spawn_titan_hcl {
        info!(
            event = "BOOT_B9b_SPAWN_TITAN_HCL",
            "B9.b spawning titan_hcl (Phase 11 peer, supervised)"
        );
        match kernel_supervisor.spawn_and_watch_titan_hcl().await {
            Ok(Some(handle)) => {
                titan_hcl_watch_handle = Some(handle);
                info!("B9.b titan_hcl watch task running");
            }
            Ok(None) => info!("B9.b titan_hcl spawn returned None (disabled)"),
            Err(e) => warn!(err = ?e, "B9.b titan_hcl spawn failed; continuing"),
        }
    }
    if options.spawn_titan_hcl_api {
        info!(
            event = "BOOT_B9c_SPAWN_TITAN_HCL_API",
            "B9.c spawning titan_hcl_api (Phase 11 peer, supervised)"
        );
        match kernel_supervisor.spawn_and_watch_titan_hcl_api().await {
            Ok(Some(handle)) => {
                titan_hcl_api_watch_handle = Some(handle);
                info!("B9.c titan_hcl_api watch task running");
            }
            Ok(None) => info!("B9.c titan_hcl_api spawn returned None (disabled)"),
            Err(e) => warn!(err = ?e, "B9.c titan_hcl_api spawn failed; continuing"),
        }
    }

    let api_reload_subscriber_handle = crate::api_reload_subscriber::spawn_api_reload_subscriber(
        bus_socket.clone(),
        authkey.to_vec(),
        kernel_supervisor.api_reload_sender(),
        shutdown.clone(),
    );

    info!(
        event = "BOOT_COMPLETE",
        boot_generation,
        spawned_substrate = options.spawn_substrate,
        spawned_python = options.spawn_guardian_hcl,
        spawned_titan_hcl = options.spawn_titan_hcl,
        spawned_titan_hcl_api = options.spawn_titan_hcl_api,
        "kernel boot complete; entering steady state"
    );

    if let Some(d) = options.auto_shutdown_after {
        // Test mode: auto-shutdown after N seconds.
        tokio::time::sleep(d).await;
        info!("auto_shutdown_after elapsed; triggering shutdown");
    } else {
        // Production: wait for SIGTERM/SIGINT or supervisor-driven shutdown.
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("install SIGTERM handler");
        let mut sigint = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
            .expect("install SIGINT handler");
        tokio::select! {
            _ = sigterm.recv() => info!(reason = "SIGTERM", "shutdown signal received"),
            _ = sigint.recv() => info!(reason = "SIGINT", "shutdown signal received"),
            _ = shutdown.cancelled() => info!(
                reason = "supervisor_escalation",
                terminate_requested = kernel_supervisor.terminate_requested(),
                "supervisor signaled shutdown (escalation cascade)"
            ),
        }
    }

    let supervisor_terminate = kernel_supervisor.terminate_requested();
    info!(
        event = "SHUTDOWN_BEGIN",
        grace_s = KERNEL_SHUTDOWN_GRACE_S,
        supervisor_terminate,
        "kernel shutdown begin"
    );
    kernel_supervisor.mark_shutdown_active();
    shutdown.cancel();

    children.sigterm_all().await; // retained: no-op today, future-proofs the registry path
    kernel_supervisor.sigterm_children().await;

    let mut clock_tasks = [circadian_handle, pi_handle, snapshot_handle];

    // fast L0/L1 drain: the kernel-internal loops resolve on
    // shutdown.cancel(); substrate (L1) + guardian_hcl exit quickly.
    // Bounded by KERNEL_SHUTDOWN_GRACE_S.
    let _ = tokio::time::timeout(Duration::from_secs_f64(KERNEL_SHUTDOWN_GRACE_S), async {
        for task in &mut clock_tasks {
            let _ = task.await;
        }
        let _ = fastbus_handle.await;
        if let Some(h) = config_watch_handle {
            let _ = h.await;
        }
        if let Some(h) = substrate_watch_handle {
            let _ = h.await;
        }
        if let Some(h) = python_watch_handle {
            let _ = h.await;
        }
        // B9.d api reload subscriber exits on shutdown.cancelled().
        let _ = api_reload_subscriber_handle.await;
    })
    .await;

    let _ = tokio::time::timeout(
        Duration::from_secs_f64(KERNEL_PYTHON_DRAIN_GRACE_S),
        async {
            if let Some(h) = titan_hcl_watch_handle {
                let _ = h.await;
            }
            if let Some(h) = titan_hcl_api_watch_handle {
                let _ = h.await;
            }
        },
    )
    .await;

    // The clocks must stand still, and nobody else may be writing the snapshot, before the exact
    // state is saved: end whatever outlived the grace period and wait until it has ended.
    for task in &mut clock_tasks {
        if !task.is_finished() {
            task.abort();
            let _ = task.await;
        }
    }
    if let Err(e) = write_snapshot(&l0_snapshot_path, &clocks.snapshot(0)) {
        warn!(err = ?e, "final L0 snapshot write failed; the next boot skips a few beats");
    }

    // Stop broker
    let mut broker_owned = match Arc::try_unwrap(broker) {
        Ok(b) => b,
        Err(arc) => {
            warn!(
                refcount = Arc::strong_count(&arc),
                "broker still referenced at shutdown; aborting handles"
            );
            return Ok(KernelExitCode::Clean);
        }
    };
    broker_owned.stop().await;

    info!(event = "SHUTDOWN_COMPLETE", "kernel shutdown complete");
    // Gap B: if shutdown was triggered by supervisor escalation
    // resolving to Terminate, exit with code 64 (escalation range per
    // step 6b) so systemd cascades a fresh tree.
    if supervisor_terminate {
        Ok(KernelExitCode::SupervisorSelfTerminate)
    } else {
        Ok(KernelExitCode::Clean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn read_api_bind_from_config_extracts_port_and_host() {
        let f = tempfile_with("[network]\nx = 1\n\n[api]\nhost = \"127.0.0.1\"\nport = 7778\n");
        let (host, port) = read_api_bind_from_config(f.path());
        assert_eq!(host.as_deref(), Some("127.0.0.1"));
        assert_eq!(port, Some(7778));
        f.close();
    }

    #[test]
    fn read_api_bind_from_config_missing_keys_and_file() {
        // No [api] section → both None (caller falls back to env/default).
        let f = tempfile_with("[network]\nx = 1\n");
        assert_eq!(read_api_bind_from_config(f.path()), (None, None));
        f.close();
        // Unreadable file → (None, None), never panics.
        assert_eq!(
            read_api_bind_from_config(std::path::Path::new("/nonexistent/config.toml")),
            (None, None)
        );
        // Malformed TOML → (None, None).
        let bad = tempfile_with("this is not = = toml [[[");
        assert_eq!(read_api_bind_from_config(bad.path()), (None, None));
        bad.close();
    }

    /// Minimal self-cleaning temp file (no extra dep — writes under the test tmp dir keyed by the calling test via a
    /// monotonic-ish unique name).
    struct TmpCfg {
        path: std::path::PathBuf,
    }
    impl TmpCfg {
        fn path(&self) -> &std::path::Path {
            &self.path
        }
        fn close(self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
    fn tempfile_with(contents: &str) -> TmpCfg {
        // Unique name from process id + a hash of the contents (Date/rand are
        // unavailable in this workspace's test policy; contents differ per test).
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(contents, &mut hasher);
        let h = std::hash::Hasher::finish(&hasher);
        let path = std::env::temp_dir().join(format!(
            "titan_kernel_api_cfg_test_{}_{}.toml",
            std::process::id(),
            h
        ));
        let mut file = std::fs::File::create(&path).expect("create temp config");
        file.write_all(contents.as_bytes())
            .expect("write temp config");
        TmpCfg { path }
    }

    #[test]
    fn kernel_error_to_exit_code_matches_spec_15() {
        assert_eq!(
            KernelError::Identity.to_exit_code(),
            KernelExitCode::IdentityLoadFailure
        );
        assert_eq!(
            KernelError::SlotRegistry("x".into()).to_exit_code(),
            KernelExitCode::ShmCreateFailure
        );
        assert_eq!(
            KernelError::BrokerStart("x".into()).to_exit_code(),
            KernelExitCode::BusBindFailure
        );
        assert_eq!(
            KernelError::SubstrateSpawn("x".into()).to_exit_code(),
            KernelExitCode::ChildLimitReached
        );
    }
}
