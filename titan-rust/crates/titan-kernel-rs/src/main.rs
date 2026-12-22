//! titan-kernel-rs — Microkernel Rust L0 binary.
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod broker_publisher;
pub mod child_starter;
pub mod cli;
pub mod config_daemon;
pub mod config_schema;
pub mod control_subscriber;
pub mod exit;
pub mod fastbus_publisher;
pub mod identity_load;
pub mod kernel;
pub mod kernel_child;
pub mod kernel_supervisor;
pub mod logging;
pub mod orphan_reaper;
pub mod persistence;
pub mod renewal;
pub mod spawn;
pub mod stop_signals;
pub mod substrate_watch;
pub mod supervision_log;
pub mod version;

use std::process::ExitCode;

use clap::Parser;
use nix::sys::signal::Signal;
use tracing::{error, info};

use crate::cli::Cli;
use crate::exit::KernelExitCode;
use crate::kernel::{run, Ended, KernelRunOptions};
use crate::renewal::WayBack;
use crate::stop_signals::StopSignals;

/// The main thread starts the children; the async kernel runs beside it (`child_starter`).
fn main() -> ExitCode {
    let cli = Cli::parse();

    // Check-only run: before logging, before prctl, before anything a boot does.
    if cli.check_config {
        return check_config_and_exit(&cli);
    }
    if let Some(version) = cli.check_handover {
        return renewal::check(&cli, version).to_exit_code();
    }

    // Before any thread exists: does this program continue a running kernel?
    let handover = renewal::read_handover(&cli.data_dir);
    renewal::restore_process_name();

    let _log_guard = logging::init(cli.log_level.to_tracing(), cli.titan_id.as_str());

    let (taken, mut way_back) = match handover {
        Ok(Some((taken, way_back))) => {
            renewal::announce(&taken);
            (Some(taken), way_back)
        }
        Ok(None) => (None, None),
        Err(e) => {
            error!(event = "EXIT", err = %e, "the handover cannot be read; systemd starts anew");
            return ExitCode::FAILURE;
        }
    };

    // (1): kernel sets PR_SET_CHILD_SUBREAPER so orphaned
    // descendants get reparented here instead of init/systemd.
    if let Err(e) = titan_core::supervisor::prctl_unix::set_child_subreaper(true) {
        tracing::warn!(err = ?e, "set_child_subreaper failed (non-Linux dev?); continuing");
    }
    // Also set our own PDEATHSIG so we die if our parent (systemd) does.
    if let Err(e) = titan_core::supervisor::prctl_unix::set_pdeathsig(Signal::SIGTERM) {
        tracing::warn!(err = ?e, "set_pdeathsig failed; continuing");
    }

    info!(
        event = "BOOT_STARTING",
        titan_id = cli.titan_id.as_str(),
        cargo_version = version::CARGO_VERSION,
        git_sha = version::GIT_SHA,
        spec_version = titan_core::constants::SPEC_VERSION,
        full_version = %version::full_version(),
        "titan-kernel-rs boot starting"
    );

    info!(
        shm_dir = ?cli.effective_shm_dir(),
        bus_socket = ?cli.effective_bus_socket(),
        kernel_rpc_socket = ?cli.effective_kernel_rpc_socket(),
        data_dir = ?cli.data_dir,
        "boot configuration resolved"
    );

    let skip_python = std::env::var("TITAN_KERNEL_SKIP_PYTHON")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let options = KernelRunOptions {
        spawn_guardian_hcl: !skip_python,
        spawn_titan_hcl: !skip_python,
        spawn_titan_hcl_api: !skip_python,
        program: match renewal::program_path(taken.as_ref()) {
            Ok(path) => path,
            Err(e) => {
                error!(event = "EXIT", err = %e, "this program does not know where it lies");
                return ExitCode::FAILURE;
            }
        },
        ..KernelRunOptions::default()
    };

    let started = tokio::runtime::Runtime::new().and_then(|runtime| {
        let _in = runtime.enter();
        let stop_signals = StopSignals::listen()?;
        drop(_in);
        Ok((runtime, stop_signals))
    });
    let (runtime, stop_signals) = match started {
        Ok(r) => r,
        Err(e) => {
            error!(err = ?e, "the async runtime did not start");
            if let Some(way) = way_back {
                way.go_back("the async runtime did not start");
            }
            return ExitCode::FAILURE;
        }
    };
    let ended = child_starter::run_beside(&runtime, &mut way_back, |starter| {
        run(&cli, options, starter, stop_signals, taken)
    });
    let exit_code = match ended {
        Ok(Ended::Stopped(exit_code)) => {
            info!(
                event = "EXIT",
                code = exit_code as u8,
                label = exit_code.as_str(),
                "kernel exit"
            );
            exit_code
        }
        Ok(Ended::Renews(mut renewal)) => {
            stop_signals::hold_back();
            runtime.shutdown_timeout(std::time::Duration::from_secs(1));
            let e = renewal.exec();
            WayBack::from(*renewal).go_back(&format!("the program could not be replaced: {e}"))
        }
        Err(e) => {
            if let Some(way) = way_back {
                way.go_back(&format!("the new program ended: {e}"));
            }
            let exit_code: KernelExitCode = e.to_exit_code();
            error!(
                event = "EXIT",
                code = exit_code as u8,
                label = exit_code.as_str(),
                err = ?e,
                "kernel boot/run failed"
            );
            exit_code
        }
    };
    exit_code.to_exit_code()
}

/// `--check-config`: plain lines on stdout (it is read by a person and by the start/restart gate), exit 0 or the
/// kernel's own config-error code.
fn check_config_and_exit(cli: &Cli) -> ExitCode {
    match crate::config_daemon::check(&cli.config) {
        Ok(report) if report.errors.is_empty() => {
            println!(
                "CONFIG_CHECK_OK sections={} schema_keys={} config={}",
                report.sections,
                report.schema_keys,
                cli.config.display()
            );
            ExitCode::SUCCESS
        }
        Ok(report) => {
            for e in &report.errors {
                println!("CONFIG_INVALID {}={}", e.key, e.detail);
            }
            println!(
                "CONFIG_CHECK_FAILED invalid={} — the kernel would refuse to boot on this configuration",
                report.errors.len()
            );
            crate::exit::KernelExitCode::ConfigError.to_exit_code()
        }
        Err(e) => {
            println!("CONFIG_CHECK_FAILED unreadable: {e}");
            crate::exit::KernelExitCode::ConfigError.to_exit_code()
        }
    }
}
