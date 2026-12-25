"""Centralized parameter loader for Titan — config-as-SHM-state."""
import logging
import os
import threading
import time
from typing import Callable, Optional

_LOG = logging.getLogger("titan.params")

# The runtime secrets overlay file. Single source for the bootstrap READ
# (_bootstrap_merge) and the runtime WRITE (update_secret) so a test can
# redirect both by patching this one symbol.
_SECRETS_PATH = os.path.join(os.path.expanduser("~/.titan"), "secrets.toml")

# Per-section config slot capacity — MUST match the Rust daemon's CONFIG_SLOT_BYTES
# (titan-kernel-rs/src/config_daemon.rs); total file = 16 + 3*(16 + 65536) = 196672 B.
_CONFIG_SLOT_BYTES = 65536

_shm_readers: dict = {}          # section -> StateRegistryReader (cached; mmap reused)
_shm_root = None                 # resolved once
_reload_callbacks: dict = {}     # section -> list[Callable[[dict], None]]
_last_versions: dict = {}        # section -> last slot version seen by poll
_shm_unavailable = False         # set once if the SHM stack can't be imported/resolved
_watch_thread = None             # the universal config-watch daemon thread (one per process)
_watch_lock = threading.Lock()


def _config_shm_enabled() -> bool:
    """Whether ``get_params`` reads the SHM slot (vs the ``_bootstrap_merge`` fallback)."""
    return os.environ.get("TITAN_CONFIG_SHM_READ", "1").lower() in ("1", "true", "yes", "on")


def _reader_for(section: str):
    """Cached ``StateRegistryReader`` for ``config/<section>.bin``; ``None`` if SHM unavailable."""
    global _shm_root, _shm_unavailable
    if _shm_unavailable:
        return None
    reader = _shm_readers.get(section)
    if reader is not None:
        return reader
    try:
        import numpy as np
        from titan_hcl.core.state_registry import (
            RegistrySpec,
            StateRegistryReader,
            resolve_shm_root,
        )
        if _shm_root is None:
            _shm_root = resolve_shm_root()
        spec = RegistrySpec(
            name=f"config/{section}",
            dtype=np.dtype(np.uint8),
            shape=(_CONFIG_SLOT_BYTES,),
            variable_size=True,
        )
        reader = StateRegistryReader(spec, _shm_root)
        _shm_readers[section] = reader
        return reader
    except Exception as e:  # SHM stack missing (minimal test env) → permanent fallback
        _shm_unavailable = True
        _LOG.info("params: SHM config read unavailable (%s) — using bootstrap-merge fallback", e)
        return None


def _read_config_slot(section: str) -> Optional[dict]:
    """Read + msgpack-decode the section's SHM slot. ``None`` ⇒ caller falls back."""
    reader = _reader_for(section)
    if reader is None:
        return None
    try:
        import msgpack
        raw = reader.read_variable()
        if not raw:
            return None
        val = msgpack.unpackb(raw, raw=False)
        return val if isinstance(val, dict) else None
    except Exception as e:
        _LOG.debug("params: SHM read of %s failed (%s) — falling back", section, e)
        return None


def _deep_merge_into(base: dict, overlay: dict) -> None:
    """Table-deep, later-wins merge of ``overlay`` into ``base`` (in place) — mirrors the Rust config daemon's
    ``deep_merge`` and the retired ``config_loader._deep_merge``.
    """
    for k, v in overlay.items():
        if isinstance(base.get(k), dict) and isinstance(v, dict):
            _deep_merge_into(base[k], v)
        else:
            base[k] = v


def _bootstrap_merge(base_dir: Optional[str] = None) -> dict:
    """Minimal whole-config merge: titan_params.toml ⊎ config.toml + the ~/.titan/secrets.toml overlay — table-deep,
    later-wins, NO microkernel layer (matching the Rust config daemon, which dropped the override layer).
    """
    import tomllib
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    merged: dict = {}
    for fname in ("titan_params.toml", "config.toml"):
        path = os.path.join(base_dir, fname)
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    _deep_merge_into(merged, tomllib.load(f))
            except Exception as e:
                _LOG.warning("params: bootstrap merge of %s failed: %s", fname, e)
    if os.path.exists(_SECRETS_PATH):
        try:
            with open(_SECRETS_PATH, "rb") as f:
                _deep_merge_into(merged, tomllib.load(f))
        except Exception as e:
            _LOG.warning("params: bootstrap secrets merge failed: %s", e)
    return merged


# ── Runtime secrets writer ──────────────────────────────────────────────────
# The ONLY runtime config WRITE path (config is otherwise read-only SHM-state).
# Relocated from the retired config_loader.py.
def update_secret(section: str, key: str, value) -> bool:
    """Atomically update a single ``[section].key`` field in ``~/.titan/secrets.toml``."""
    import tomllib
    import tomli_w

    try:
        secrets_dir = os.path.dirname(_SECRETS_PATH)
        os.makedirs(secrets_dir, exist_ok=True)
        try:
            os.chmod(secrets_dir, 0o700)
        except Exception:
            pass

        existing: dict = {}
        if os.path.exists(_SECRETS_PATH):
            # Unreadable: the outer except refuses. Writing here would cost every other secret of the file.
            with open(_SECRETS_PATH, "rb") as f:
                existing = tomllib.load(f)

        if section not in existing or not isinstance(existing.get(section), dict):
            existing[section] = {}
        existing[section][key] = value

        tmp_path = _SECRETS_PATH + ".tmp"
        try:
            os.unlink(tmp_path)          # a leftover would keep its own mode
        except FileNotFoundError:
            pass
        with os.fdopen(os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            tomli_w.dump(existing, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, _SECRETS_PATH)
        return True
    except Exception as e:
        _LOG.warning("params: update_secret(%s.%s) failed: %s", section, key, e)
        return False


def _all_config_sections() -> Optional[list]:
    """Top-level config section names from the SHM ``config/`` dir (one ``<section>.bin`` slot per section, seeded by
    the in-kernel daemon). ``None`` ⇒ SHM unavailable ⇒ the caller bootstraps.
    """
    global _shm_root, _shm_unavailable
    if _shm_unavailable:
        return None
    try:
        from titan_hcl.core.state_registry import resolve_shm_root
        if _shm_root is None:
            _shm_root = resolve_shm_root()
        cfg_dir = os.path.join(str(_shm_root), "config")
        if not os.path.isdir(cfg_dir):
            return None
        return sorted(n[:-4] for n in os.listdir(cfg_dir) if n.endswith(".bin"))
    except Exception as e:
        _LOG.debug("params: cannot list SHM config slots (%s)", e)
        return None


def load_titan_params(force_reload: bool = False) -> dict:
    """Return the full merged Titan config as ``{section: dict}``."""
    if _config_shm_enabled():
        sections = _all_config_sections()
        if sections:
            whole: dict = {}
            for sec in sections:
                d = _read_config_slot(sec)
                if d is not None:
                    whole[sec] = d
            if whole:
                return whole
    return _bootstrap_merge()


def get_params(section: str) -> dict:
    """Get a section's config dict — from the per-section SHM slot (config-as-state). Falls back to
    ``_bootstrap_merge`` ONLY when the SHM slot is absent (pytest with no daemon, or birth/installer before the
    daemon seeds slots).
    """
    if _config_shm_enabled():
        d = _read_config_slot(section)
        if d is not None:
            return d
    return dict(_bootstrap_merge().get(section, {}))


def register_config_reload(section: str, callback: Callable[[dict], None]) -> None:
    """Register ``callback(new_section_dict)`` to fire when ``section``'s slot version bumps (call
    ``poll_config_reloads`` from the worker's heartbeat). Only needed for values a worker DERIVES/caches at boot;
    per-call ``get_params`` readers see live values for free. restart_required sections are never hot-applied.
    """
    _reload_callbacks.setdefault(section, []).append(callback)


def poll_config_reloads() -> list:
    """Heartbeat hook: for each registered section, if its slot version bumped since the last poll, re-read it and
    fire the callbacks. Returns the list of sections re-applied. Cheap (one int version-compare per registered
    section); never raises.
    """
    applied = []
    for section, callbacks in list(_reload_callbacks.items()):
        reader = _reader_for(section)
        if reader is None:
            continue
        try:
            meta = reader.read_meta()
            if not meta:
                continue
            version = meta.get("version")
            if version is None or _last_versions.get(section) == version:
                continue
            _last_versions[section] = version
            new = get_params(section)
            for cb in callbacks:
                try:
                    cb(new)
                except Exception as e:
                    _LOG.warning("params: config-reload callback for %s failed: %s", section, e)
            applied.append(section)
        except Exception as e:
            _LOG.debug("params: poll_config_reloads(%s) error: %s", section, e)
    return applied


def start_config_watch(interval_s: float = 3.0):
    """Start the UNIVERSAL heartbeat config-watch daemon thread (idempotent per process). Installed once per worker
    at the orchestrator's _module_wrapper: a daemon thread that, while SHM reads are enabled, calls
    poll_config_reloads every interval_s so a slot version bump fires the worker's registered hot reload callbacks
    (the "worker reads on heartbeat" model). Per-call ``get_params`` readers already see live values for free —
    this thread exists ONLY to re-apply values a worker derived once at boot. restart_required sections are
    surfaced by the daemon (CONFIG_RESTART_REQUIRED) and carry no hot callback, so they are never hot-applied
    here. The thread is a no-op (cheap version-poll) when no callback is registered, and sleeps harmlessly when
    the flag is off.
    """
    global _watch_thread
    with _watch_lock:
        if _watch_thread is not None and _watch_thread.is_alive():
            return _watch_thread

        def _loop():
            while True:
                try:
                    if _config_shm_enabled():
                        poll_config_reloads()
                except Exception:  # never let the watch thread die or crash the worker
                    pass
                time.sleep(interval_s)

        t = threading.Thread(target=_loop, name="titan-config-watch", daemon=True)
        t.start()
        _watch_thread = t
        return t
