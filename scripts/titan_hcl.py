#!/usr/bin/env python3
"""titan_hcl.py — The Titan Sovereign Agent Launcher."""
import asyncio
import logging
import os
import sys
import signal
import threading

# Ensure project root is on path
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

try:
    import setproctitle as _spt
    _spt.setproctitle("titan_hcl")
except ImportError:
    pass

# Native-crash visibility — dump a C+Python traceback to
# stderr→journal on a fatal native signal (SIGSEGV/SIGABRT/SIGBUS/SIGFPE);
# the @with_error_envelope cascade only catches Python exceptions, not signals.
try:
    import faulthandler as _faulthandler
    _faulthandler.enable()
except Exception:
    pass

_tracemalloc_started = False
try:
    import tomllib
    _params_path = os.path.join(os.path.dirname(__file__), "..", "titan_hcl", "titan_params.toml")
    with open(_params_path, "rb") as _pf:
        _prof_cfg = tomllib.load(_pf).get("profiling", {})
    if _prof_cfg.get("tracemalloc_enabled", True):
        import tracemalloc
        tracemalloc.start(_prof_cfg.get("tracemalloc_nframes", 1))
        _tracemalloc_started = True
except Exception:
    pass  # Config not found or parse error — skip silently


def setup_logging():
    """Configure logging based on merged config plugin_log_level."""
    try:
        # read [openclaw] from the SHM slot
        # (config-as-state). SHM is live at B8 (daemon seeds at B3.5
        # before python spawn); SHM-absent → get_params bootstraps.
        from titan_hcl.params import get_params
        level_str = get_params("openclaw").get("plugin_log_level", "INFO")
    except Exception:
        level_str = "INFO"

    level = getattr(logging, level_str.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    from titan_hcl.utils.blank_exception_filter import install as _install_blank_exc
    _install_blank_exc()
    from titan_hcl.utils.log_secrets import install as _keep_secrets_out
    _keep_secrets_out()


def print_banner():
    print()
    print("=" * 60)
    print("  TITAN — Sovereign Agent Mode")
    print("=" * 60)
    print()


def print_status(plugin):
    """Print a compact Bio-State summary."""
    try:
        mode = plugin._last_execution_mode
        limbo = "LIMBO" if plugin._limbo_mode else "ACTIVE"
        nodes = plugin.memory.get_persistent_count() if plugin.memory else 0
        mood = plugin.mood_engine.get_mood_label() if plugin.mood_engine else "N/A"
        meditating = plugin._is_meditating

        print(f"\n  Bio-State: {limbo} | Mood: {mood} | Nodes: {nodes} | Mode: {mode}")
        if meditating:
            print("  [Meditation cycle in progress...]")
        print()
    except Exception:
        print("  [Bio-State unavailable]")
        print()


async def prompt_loop(plugin, agent):
    """Interactive prompt loop using the Agno sovereign agent."""
    print("  Type a prompt to interact with the Titan.")
    print("  Commands: /status, /health, /quit")
    print()

    loop = asyncio.get_event_loop()

    while True:
        try:
            line = await loop.run_in_executor(None, lambda: input("  You > "))
            line = line.strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Shutting down gracefully...")
            break

        if not line:
            continue

        if line == "/quit":
            print("  Shutting down gracefully...")
            break

        if line == "/status":
            print_status(plugin)
            continue

        if line == "/health":
            await _print_health(plugin)
            continue

        if plugin._limbo_mode:
            print("  [LIMBO] The Titan has no brain. Awaiting resurrection at POST /maker/resurrect.")
            continue

        # Run through Agno agent (full cognitive pipeline)
        try:
            run_output = await agent.arun(line)

            response_text = ""
            if hasattr(run_output, "content"):
                response_text = str(run_output.content)
            elif isinstance(run_output, str):
                response_text = run_output
            else:
                response_text = str(run_output)

            mode = plugin._last_execution_mode
            mood = plugin.mood_engine.get_mood_label() if plugin.mood_engine else "N/A"
            print(f"\n  [{mode}|{mood}] Titan > {response_text}\n")

        except ValueError as e:
            if "Sovereignty Violation" in str(e):
                print(f"\n  [GUARDIAN BLOCKED] {e}\n")
            else:
                logging.error("Agent error: %s", e)
                print(f"\n  [ERROR] {e}\n")
        except Exception as e:
            logging.error("Agent error: %s", e, exc_info=True)
            print(f"\n  [ERROR] {e}\n")


async def _print_health(plugin):
    """Print health status inline."""
    print()
    try:
        from titan_hcl.utils.solana_client import is_available as solana_ok

        checks = {
            "Solana SDK": "active" if solana_ok() else "degraded",
            "Memory": "active" if plugin.memory else "absent",
            "Metabolism": "active" if plugin.metabolism else "absent",
            "Soul": "active" if plugin.soul else "absent",
            "Guardian": "active" if plugin.guardian else "absent",
            "Studio": "active" if getattr(plugin, "studio", None) else "absent",
            "Social": "active" if plugin.social else "absent",
            "Agent": "active",
            "Observatory": "active",
        }

        for name, status in checks.items():
            symbol = "+" if status == "active" else ("~" if status == "degraded" else "-")
            print(f"  [{symbol}] {name}: {status}")

        if plugin.memory:
            nodes = plugin.memory.get_persistent_count()
            print(f"\n  Persistent nodes: {nodes}")

    except Exception as e:
        print(f"  Health check error: {e}")
    print()


def _resolve_asyncio_pool_size(config: dict | None = None) -> int:
    """Resolve the asyncio default-executor pool size from config."""
    if config is None:
        try:
            # [microkernel] from the SHM slot.
            from titan_hcl.params import get_params
            config = {"microkernel": get_params("microkernel")}
        except Exception:
            config = {}
    mk = config.get("microkernel", {}) if isinstance(config, dict) else {}
    if not isinstance(mk, dict):
        mk = {}
    if not mk.get("asyncio_pool_bounded_enabled", True):
        return 64  # legacy escape hatch
    try:
        return int(mk.get("asyncio_pool_max_workers", 16))
    except (TypeError, ValueError):
        return 16


_orchestrator_stop_event = None  # threading.Event set in finally to halt helper threads
_orchestrator_client = None      # BusSocketClient stopped in finally
_orchestrator_ref = None         # Orchestrator instance stopped in finally


def _start_lifecycle_subscriber(bus, orchestrator, stop_event):
    """Subscribe to MODULE_*_REQUEST messages and dispatch to Orchestrator."""
    import logging as _logging
    from queue import Empty
    from titan_hcl.bus import (
        MODULE_START_REQUEST, MODULE_STOP_REQUEST, MODULE_RESTART_REQUEST,
        MODULE_RELOAD_REQUEST, BUS_WORKER_ADOPT_REQUEST, MODULE_NAME_ALL,
    )
    log = _logging.getLogger(__name__)
    q = bus.subscribe(
        "guardian_hcl_lifecycle",
        types=[MODULE_START_REQUEST, MODULE_STOP_REQUEST, MODULE_RESTART_REQUEST,
               MODULE_RELOAD_REQUEST, BUS_WORKER_ADOPT_REQUEST],
        reply_only=True,
    )

    def _loop():
        while not stop_event.is_set():
            try:
                msg = q.get(timeout=0.5)
            except Empty:
                continue
            except Exception:
                continue
            mtype = msg.get("type")
            payload = msg.get("payload", {}) or {}
            name = payload.get("name") or payload.get("module_name")
            if not name:
                continue
            try:
                if mtype == MODULE_START_REQUEST:
                    orchestrator.start(name)
                elif mtype == MODULE_STOP_REQUEST:
                    if name == MODULE_NAME_ALL:
                        stopped = orchestrator.stop_all(
                            reason=payload.get("reason", "requested"))
                        log.warning(
                            "[titan_hcl] stop_all requested (%s) — %s module(s) drained",
                            payload.get("reason", "requested"), stopped)
                    else:
                        orchestrator.stop(
                            name, reason=payload.get("reason", "requested"))
                elif mtype == MODULE_RESTART_REQUEST:
                    orchestrator.restart_async(
                        name,
                        reason=payload.get("reason", "requested"),
                        swap_id=payload.get("swap_id"),
                    )
                elif mtype == MODULE_RELOAD_REQUEST:
                    orchestrator._dispatch_reload_request(msg)
                elif mtype == BUS_WORKER_ADOPT_REQUEST:
                    # worker-swap adoption executes on the real orch.
                    orchestrator._handle_worker_adopt_request(msg)
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "[titan_hcl] lifecycle request %s for '%s' failed: %s",
                    mtype, name, e)

    t = threading.Thread(
        target=_loop, name="titan-hcl-lifecycle", daemon=True)
    t.start()
    return t


async def run(health_only: bool = False, server_only: bool = False,
              restore_from: str | None = None, shadow_port: int | None = None):
    """Boot the Titan and enter the main loop."""
    setup_logging()

    import concurrent.futures
    _max_workers = _resolve_asyncio_pool_size()
    _executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=_max_workers, thread_name_prefix="asyncio")
    asyncio.get_running_loop().set_default_executor(_executor)
    logging.getLogger(__name__).info(
        "[asyncio] default executor bounded: max_workers=%d", _max_workers)

    from titan_hcl.core.disk_health import assert_disk_bootable
    assert_disk_bootable(os.getcwd())

    # Load config for wallet path override
    wallet_path = os.path.join(os.path.dirname(__file__), "..", "authority.json")
    try:
        # [network] from the SHM slot.
        from titan_hcl.params import get_params
        wallet_path = get_params("network").get("wallet_keypair_path", wallet_path)
    except Exception:
        pass

    from titan_hcl.params import load_titan_params as _load_cfg
    from titan_hcl.core.state_registry import resolve_titan_id as _resolve_id
    from titan_hcl.bus import (
        MODULE_HEARTBEAT, MODULE_READY, MODULE_SHUTDOWN, MODULE_CRASHED,
        MODULE_RELOAD_REQUEST, BUS_WORKER_ADOPT_REQUEST, BUS_PEER_DIED,
    )
    from scripts._titan_bus_client_helpers import (
        build_bus_and_client as _build_bus_and_client,
        start_inbound_dispatcher as _start_inbound_dispatcher,
    )
    _orch_cfg = _load_cfg()
    _orch_titan_id = _resolve_id()
    _orch_stop = threading.Event()
    _orch_broadcast = [
        MODULE_HEARTBEAT, MODULE_READY, MODULE_SHUTDOWN, MODULE_CRASHED,
        MODULE_RELOAD_REQUEST, BUS_WORKER_ADOPT_REQUEST, BUS_PEER_DIED,
    ]
    _orch_bus, _orch_client = _build_bus_and_client(
        _orch_titan_id, _orch_cfg,
        subscriber_name="guardian",
        broadcast_topics=_orch_broadcast,
        reply_only=False,
    )
    _orch_client.subscribe_alias("guardian_hcl_lifecycle")
    logging.info(
        "[titan_hcl] orchestrator bus client connected "
        "(name=guardian, alias=guardian_hcl_lifecycle)")

    from titan_hcl.orchestrator import Orchestrator
    from titan_hcl.module_catalog import build_catalog
    # titan_hcl does NOT subscribe "guardian" (liveness is
    # guardian_hcl's; titan_hcl receives spawn-side admin on
    # guardian_hcl_lifecycle) — prevents the undrained-queue heartbeat flood.
    _orchestrator = Orchestrator(_orch_bus, config=_orch_cfg.get("guardian", {}),
                                 subscribe_guardian=False)
    _orchestrator._kernel_ref = None

    os.environ["TITAN_HCL_STATE_WRITER_CANONICAL"] = "1"

    build_catalog(_orch_bus, _orchestrator, titan_id=_orch_titan_id)
    logging.info(
        "[titan_hcl] module catalog built — %d modules registered",
        len(_orchestrator._modules))

    _start_inbound_dispatcher(_orch_bus, _orch_client, _orch_stop)
    _start_lifecycle_subscriber(_orch_bus, _orchestrator, _orch_stop)

    _orchestrator.start_all()
    logging.info(
        "[titan_hcl] start_all complete — modules: %s",
        list(_orchestrator._modules.keys()))

    # Stash for the `finally` block at the bottom of run() so shutdown
    # tears down workers + bus client cleanly.
    global _orchestrator_stop_event, _orchestrator_client, _orchestrator_ref
    _orchestrator_stop_event = _orch_stop
    _orchestrator_client = _orch_client
    _orchestrator_ref = _orchestrator

    print()
    print("=" * 60)
    print("  TITAN — Microkernel Mode (kernel/plugin split)")
    print("=" * 60)
    print()

    from titan_hcl.core.kernel import TitanKernel
    from titan_hcl.core.plugin import TitanHCL
    logging.info("Booting Titan microkernel v2 (kernel+plugin split)...")
    kernel = TitanKernel(wallet_path)

    _restore_result = None
    if restore_from:
        _restore_result = kernel.restore_from_snapshot(restore_from)
        if _restore_result.get("verified"):
            logging.info(
                "[B.1] Shadow restore VERIFIED — event_id=%s gap=%.1fs",
                _restore_result["event_id"][:8],
                _restore_result.get("age_seconds", 0.0),
            )
        else:
            logging.warning(
                "[B.1] Shadow restore REFUSED — reason=%s — clean boot",
                _restore_result.get("reason", "?"),
            )

    if shadow_port:
        os.environ["TITAN_API_PORT"] = str(shadow_port)
        logging.info("[B.1] Shadow port set: API will listen on %d", shadow_port)

    try:
        from titan_hcl.logic.trinity_restoring_publisher import (
            publish_trinity_restoring_cfg,
        )
        publish_trinity_restoring_cfg()
        from titan_hcl import params as _params
        _params.register_config_reload(
            "trinity_restoring", lambda _new: publish_trinity_restoring_cfg()
        )
        _params.start_config_watch()
    except Exception as _e:
        logging.exception(
            "[trinity_restoring] publish/watch setup failed; daemons will run on crate "
            "DEFAULT_* gains until the next restart: %s",
            _e,
        )

    core = TitanHCL(kernel)
    await core.boot()

    # After workers spawn + are ready, surface the restore event_id
    # to the bus so SystemForkBlock can be written by timechain_worker
    # and SYSTEM_RESUMED can be published by spirit_worker.
    if _restore_result and _restore_result.get("verified"):
        from titan_hcl.bus import make_msg, SYSTEM_RESUMED
        kernel.bus.publish(make_msg(
            SYSTEM_RESUMED, src="kernel", dst="all",
            payload={
                "event_id": _restore_result["event_id"],
                "kernel_version_from": _restore_result.get("kernel_version_from"),
                "kernel_version_to": kernel.kernel_version,
                "gap_seconds": _restore_result.get("age_seconds", 0.0),
            },
        ))


    # ── Profiling baseline snapshot (after all boot allocations) ──
    if _tracemalloc_started:
        import tracemalloc as _tm
        from titan_hcl.core.profiler import TraceMallocCollector
        core._profiling_collector = TraceMallocCollector(
            cache_ttl=_prof_cfg.get("snapshot_cache_ttl_s", 30.0))
        core._profiling_collector.set_baseline(_tm.take_snapshot())
        logging.info("[Profiling] tracemalloc baseline captured (nframes=%d)",
                     _prof_cfg.get("tracemalloc_nframes", 1))
    else:
        core._profiling_collector = None

    if core._limbo_mode:
        logging.warning("Titan booted in LIMBO STATE.")
    else:
        logging.info("Titan Core online. Modules load on demand.")

    agent = core.create_agent()
    core._agent = agent
    if hasattr(core, '_observatory_app') and core._observatory_app:
        core._observatory_app.state.titan_agent = agent

    v3_status = core.get_v3_status()
    from titan_hcl.params import get_params as _gp
    api_port = _gp("api").get("port", 7777)
    print(f"  Bus modules:  {v3_status['bus_modules']}")
    print(f"  Bus stats:    {v3_status['bus_stats']}")
    print(f"  Observatory:  http://localhost:{api_port}")
    print()

    if health_only:
        print("  Health check: OK")
        return

    try:
        if server_only:
            print("  Running in API-only mode (--server). Modules load on demand.")
            print("  Press Ctrl+C to stop.\n")
            while True:
                await asyncio.sleep(3600)
        else:
            await prompt_loop(core, agent)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        _stop_every_module()
        logging.info("Titan session ended.")


def _stop_every_module() -> None:
    """The end of run(), on every way out."""
    from titan_hcl.core.worker_shutdown import stop_is_being_obeyed
    stop_is_being_obeyed()
    if _orchestrator_ref is not None:
        try:
            logging.info("Stopping orchestrator modules...")
            _orchestrator_ref.stop_all(reason="shutdown")
        except Exception as _e:  # noqa: BLE001
            logging.warning("orchestrator stop_all error: %s", _e)
        try:
            _orchestrator_ref._module_ready_publisher_stop.set()
        except Exception:
            pass
        try:
            _orchestrator_ref._restart_executor.shutdown(wait=False)
        except Exception:
            pass
    if _orchestrator_stop_event is not None:
        _orchestrator_stop_event.set()
    if _orchestrator_client is not None:
        try:
            _orchestrator_client.stop()
        except Exception:
            pass


_pid_lock_fd = None  # Module-level so finally block can release


def _acquire_pid_lock() -> bool:
    """Prevent multiple titan_hcl instances via atomic file lock (fcntl.flock)."""
    import fcntl
    global _pid_lock_fd

    pid_path = os.path.join(os.path.dirname(__file__), "..", "data", "titan_hcl.pid")
    pid_path = os.path.normpath(pid_path)
    os.makedirs(os.path.dirname(pid_path), exist_ok=True)

    fd = None
    try:
        # Open WITHOUT truncating — preserves existing PID if lock fails.
        fd = os.open(pid_path, os.O_RDWR | os.O_CREAT, 0o644)
        _pid_lock_fd = os.fdopen(fd, "r+")
        fcntl.flock(_pid_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Lock acquired — now safe to truncate and write our PID.
        _pid_lock_fd.seek(0)
        _pid_lock_fd.truncate()
        _pid_lock_fd.write(str(os.getpid()))
        _pid_lock_fd.flush()
        return True
    except (IOError, OSError):
        # Another instance holds the lock — DO NOT TRUNCATE.
        # Read live PID from the intact file.
        old_pid = "?"
        if _pid_lock_fd is not None:
            try:
                _pid_lock_fd.seek(0)
                content = _pid_lock_fd.read().strip()
                if content:
                    old_pid = content
            except Exception:
                pass
            try:
                _pid_lock_fd.close()
            except Exception:
                pass
            _pid_lock_fd = None
        elif fd is not None:
            try:
                os.close(fd)
            except Exception:
                pass
        print(f"\n  *** ABORT: Another titan_hcl is already running (PID {old_pid}) ***")
        print(f"  If this is stale, remove {pid_path} and retry.\n")
        return False


def _release_pid_lock():
    """Release PID file lock and remove file on clean shutdown."""
    import fcntl
    global _pid_lock_fd

    pid_path = os.path.join(os.path.dirname(__file__), "..", "data", "titan_hcl.pid")
    pid_path = os.path.normpath(pid_path)
    if _pid_lock_fd:
        try:
            fcntl.flock(_pid_lock_fd, fcntl.LOCK_UN)
            _pid_lock_fd.close()
        except Exception:
            pass
        _pid_lock_fd = None
    try:
        os.remove(pid_path)
    except FileNotFoundError:
        pass


def main():
    """Entry point for the titan-main console script."""
    import argparse

    parser = argparse.ArgumentParser(description="Titan Sovereign Agent Launcher")
    parser.add_argument("--health-only", action="store_true", help="Boot, run health check, and exit")
    parser.add_argument("--server", action="store_true", help="API-only mode (no interactive prompt loop)")
    # ── Microkernel — Shadow Core Swap ─────
    parser.add_argument("--shadow-port", type=int, default=None,
        help="Boot kernel on a shadow API port (e.g. 7779) for shadow swap. "
             "Used by scripts/shadow_swap.py. Sets TITAN_API_PORT env var.")
    parser.add_argument("--restore-from", type=str, default=None,
        help="Path to runtime.msgpack from a hibernated kernel. Triggers "
             "compatibility verification + SYSTEM_RESUMED publish on bus.")
    # --v3 kept for backwards compatibility (ignored — Guardian is always used)
    parser.add_argument("--v3", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    # Auto-detect non-interactive stdin (cron, nohup, systemd) → server mode
    server_only = args.server or not os.isatty(sys.stdin.fileno())

    if not args.health_only:
        if args.shadow_port:
            # Shadow kernel — use port-suffixed lock for parallel running.
            global _pid_lock_path  # type: ignore
            _pid_lock_path = os.path.join(
                os.path.dirname(__file__), "..", "data",
                f"titan_hcl.shadow_{args.shadow_port}.pid",
            )
            _pid_lock_path = os.path.normpath(_pid_lock_path)
            # Inline equivalent of _acquire_pid_lock but using the shadow path.
            try:
                import fcntl
                fd = os.open(_pid_lock_path, os.O_RDWR | os.O_CREAT, 0o644)
                lock_fp = os.fdopen(fd, "r+")
                fcntl.flock(lock_fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock_fp.seek(0); lock_fp.truncate()
                lock_fp.write(str(os.getpid())); lock_fp.flush()
                # Stash for cleanup at shutdown
                global _pid_lock_fd  # type: ignore
                _pid_lock_fd = lock_fp
                logging.info("[B.1] Shadow PID lock acquired: %s", _pid_lock_path)
            except (IOError, OSError) as e:
                print(f"\n  *** ABORT: Shadow PID lock {_pid_lock_path} held by another shadow ({e})\n")
                sys.exit(1)
        else:
            if not _acquire_pid_lock():
                sys.exit(1)

    try:
        os.setpgrp()
    except OSError:
        pass  # May fail if already group leader

    # SIGTERM unwinds run(), whose finally stops every module and lets it save. It is asked again
    # when a cleanup callback drops it (core/worker_shutdown.py).
    from titan_hcl.core.worker_shutdown import install_worker_sigterm_handler
    install_worker_sigterm_handler()
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    import atexit

    def _kill_stragglers():
        """Last-resort cleanup: SIGKILL our process group + any known children."""
        try:
            import psutil
            me = psutil.Process(os.getpid())
            children = me.children(recursive=True)
            for child in children:
                try:
                    child.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except Exception:
            pass
        try:
            os.killpg(os.getpgrp(), signal.SIGKILL)
        except OSError:
            pass

    atexit.register(_kill_stragglers)

    try:
        asyncio.run(run(health_only=args.health_only, server_only=server_only,
                        restore_from=args.restore_from, shadow_port=args.shadow_port))
    except KeyboardInterrupt:
        print("\n  Titan shutdown complete.")
    except SystemExit:
        pass
    finally:
        if not args.health_only:
            _release_pid_lock()


if __name__ == "__main__":
    main()
