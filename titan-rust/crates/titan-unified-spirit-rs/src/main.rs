//! titan-unified-spirit-rs — Microkernel Rust L1b binary.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

use std::process::ExitCode;

use clap::Parser;
use nix::sys::signal::Signal;
use tracing::info;

use titan_unified_spirit_rs::cli::Cli;
use titan_unified_spirit_rs::logging;
use titan_unified_spirit_rs::runtime::Runtime;
use titan_unified_spirit_rs::version;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    let _log_guard = logging::init(cli.log_level.to_tracing(), cli.titan_id.as_str());

    if let Err(e) = titan_core::supervisor::prctl_unix::set_pdeathsig(Signal::SIGTERM) {
        tracing::warn!(err = ?e, "set_pdeathsig failed (non-Linux dev?); continuing");
    }

    info!(
        event = "BOOT_STARTING",
        binary = "unified-spirit",
        titan_id = cli.titan_id.as_str(),
        cargo_version = version::CARGO_VERSION,
        git_sha = version::GIT_SHA,
        spec_version = titan_core::constants::SPEC_VERSION,
        full_version = %version::full_version(),
        pid = std::process::id(),
        "titan-unified-spirit-rs boot starting"
    );
    info!(
        shm_dir = ?cli.effective_shm_dir(),
        bus_socket = ?cli.effective_bus_socket(),
        data_dir = ?cli.data_dir,
        daemon_binary_dir = ?cli.daemon_binary_dir,
        use_placeholder_daemons = cli.use_placeholder_daemons,
        self_assembly_cadence_ms = cli.self_assembly_cadence_ms,
        "boot configuration resolved"
    );

    // Boot the integrated runtime (Steps 2-9).
    let runtime = match Runtime::boot(&cli).await {
        Ok(r) => r,
        Err(code) => {
            tracing::error!(
                event = "BOOT_FAILED",
                exit_code = code as u8,
                label = code.as_str(),
                "runtime boot failed"
            );
            return code.to_exit_code();
        }
    };

    let exit_code = runtime.run().await;

    info!(
        event = "EXIT",
        binary = "unified-spirit",
        titan_id = cli.titan_id.as_str(),
        code = exit_code as u8,
        label = exit_code.as_str(),
        pid = std::process::id(),
        "unified-spirit exit"
    );
    exit_code.to_exit_code()
}
