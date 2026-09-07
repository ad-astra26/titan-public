"""titan_hcl/api/api_main.py — Standalone entry for the titan_hcl_api L3 process."""
from __future__ import annotations
from titan_hcl.params import get_params


def entry(recv_queue, send_queue, name: str, config: dict) -> None:
    """Module entry function called by Guardian via mp.Process."""
    # set ps identity as first I/O. Soft-fallback matches
    # scripts/titan_hcl.py + scripts/guardian_hcl.py.
    try:
        import setproctitle as _spt
        _spt.setproctitle("titan_hcl_api")
    except ImportError:
        pass

    # Native-crash visibility — dump a C+Python traceback to
    # stderr→journal on a fatal native signal; the @with_error_envelope cascade
    # only catches Python exceptions, not signals.
    try:
        import faulthandler as _faulthandler
        _faulthandler.enable()
    except Exception:
        pass

    import os as _os
    _is_reload_child = _os.environ.get("TITAN_API_RELOAD_CHILD") == "1"
    _state_module_name = "api_reload" if _is_reload_child else "api"

    try:
        from titan_hcl.core.module_state import BootPriority, ModuleStateWriter
        _state_writer = ModuleStateWriter(
            module_name=_state_module_name,
            layer="L3",
            boot_priority=BootPriority.MANDATORY,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "[titan_hcl_api] Phase 11 ModuleStateWriter init failed "
            "(continuing on legacy MODULE_READY path): %s", _sw_err)
        _state_writer = None

    from titan_hcl.api.api_subprocess import api_subprocess_main
    # Surface "booted" pre-delegate so the SHM slot transitions out of
    # "starting" early.
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
        except Exception:
            pass
        import threading as _threading

        def _self_attest_running() -> None:
            import os as _os
            import time as _time
            import urllib.request as _url
            try:
                _port = int(_os.environ.get("TITAN_API_PORT")
                            or get_params("api").get("port", 7777))
            except Exception:  # noqa: BLE001
                _port = int(_os.environ.get("TITAN_API_PORT", "7777"))
            _hc = f"http://127.0.0.1:{_port}/health"
            _deadline = _time.time() + 180.0  # uvicorn bind + kernel_rpc connect
            while _time.time() < _deadline:
                try:
                    with _url.urlopen(_hc, timeout=3) as _r:
                        if getattr(_r, "status", None) == 200 or _r.getcode() == 200:
                            _state_writer.write_state("running")
                            return
                except Exception:  # noqa: BLE001
                    pass
                _time.sleep(2.0)

        _threading.Thread(
            target=_self_attest_running,
            name="api-self-attest-running", daemon=True).start()

        if _is_reload_child:
            def _promote_to_canonical() -> None:
                import time as _time
                import logging as _plog
                _lg = _plog.getLogger(__name__)
                try:
                    from titan_hcl.core.module_state import (
                        BootPriority as _BP, ModuleStateReader as _MSR,
                        ModuleStateWriter as _MSW)
                except Exception as _imp_err:  # noqa: BLE001
                    _lg.warning("[titan_hcl_api] promote import failed: %s", _imp_err)
                    return
                _my_pid = _os.getpid()
                try:
                    _canon_reader = _MSR(module_name="api")
                except Exception:  # noqa: BLE001
                    _canon_reader = None

                def _old_alive() -> bool:
                    # OLD owns the canonical slot. Alive iff its pid is a live,
                    # distinct process. Missing slot / dead pid / our-own-pid
                    # all mean "no OLD to wait for → promote now".
                    if _canon_reader is None:
                        return False
                    try:
                        _entry = _canon_reader.read()
                    except Exception:  # noqa: BLE001
                        return False
                    if _entry is None:
                        return False
                    _old_pid = int(getattr(_entry, "pid", 0) or 0)
                    if _old_pid <= 0 or _old_pid == _my_pid:
                        return False
                    try:
                        _os.kill(_old_pid, 0)
                        return True            # live, distinct OLD still up
                    except ProcessLookupError:
                        return False           # OLD gone → promote
                    except PermissionError:
                        return True            # exists (not ours) → still up
                    except Exception:  # noqa: BLE001
                        return False

                _deadline = _time.time() + 60.0
                while _old_alive() and _time.time() < _deadline:
                    _time.sleep(1.0)
                try:
                    _canon = _MSW(
                        module_name="api", layer="L3",
                        boot_priority=_BP.MANDATORY)
                    _canon.write_state("running")
                    # Keep a process-lifetime ref so its heartbeat daemon
                    # (which keeps the canonical slot fresh) is not GC'd.
                    globals()["_api_canonical_writer"] = _canon
                    _lg.info(
                        "[titan_hcl_api] promoted to canonical module_api_state.bin (pid=%d) after OLD exit", _my_pid)
                except Exception as _pe:  # noqa: BLE001
                    _lg.warning("[titan_hcl_api] canonical promotion failed: %s", _pe)

            _threading.Thread(
                target=_promote_to_canonical,
                name="api-reload-promote", daemon=True).start()
    api_subprocess_main(recv_queue, send_queue, name, config)


def main() -> None:
    """Manual invocation entry — supports `python -m titan_hcl.api.api_main`."""
    import sys
    print(
        "titan_hcl_api is normally spawned by guardian_hcl as a "
        "Guardian-supervised L3 module. To run standalone for diagnostics, "
        "wire mp.Queue handles to entry(recv_queue, send_queue, name, config) "
        "directly. See titan_hcl/api/api_subprocess.py for the body.",
        file=sys.stderr,
    )
    sys.exit(2)


if __name__ == "__main__":
    main()
