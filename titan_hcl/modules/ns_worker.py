"""NS Worker — L2 Subprocess."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from queue import Empty
from typing import Any, Optional

import numpy as np

from titan_hcl import bus
from titan_hcl.logic.emot_bundle_protocol import NS_PROGRAMS
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev
from titan_hcl.utils.silent_swallow import swallow_warn

logger = logging.getLogger("ns")

NS_PROGRAM_NAMES: tuple[str, ...] = tuple(NS_PROGRAMS)

NS_PROGRAM_COUNT = 11
NS_FIELD_COUNT = 4  # urgency, fire_count, total_updates, last_loss
TITANVM_REGISTERS_PAYLOAD_BYTES = NS_PROGRAM_COUNT * NS_FIELD_COUNT * 4  # 176

# Field axis indexes (within the (11, 4) ndarray).
FIELD_URGENCY = 0
FIELD_FIRE_COUNT = 1
FIELD_TOTAL_UPDATES = 2
FIELD_LAST_LOSS = 3

URGENCY_PEAK_HOLD_DECAY = 0.9

# Cadence + lifecycle constants.
HEARTBEAT_INTERVAL_S = 30.0
SLOT_WRITE_MIN_INTERVAL_S = 1.0
POLL_INTERVAL_S = 0.2

IMPULSE_TICK_INTERVAL_S = 60.0

# impulse_engine_state.bin publish cadence — row 711 specifies 1 Hz.
IMPULSE_STATE_PUBLISH_INTERVAL_S = 1.0

# IMPULSE deficit threshold for HORMONE_STIMULUS bridge — verbatim from
# spirit_worker.py:2698. Trinity max_deficit above this fires the cross-worker
# stimulus event to hormonal_worker.
HORMONE_STIMULUS_DEFICIT_THRESHOLD = 0.1
HORMONE_STIMULUS_SCALE = 0.5
HORMONE_STIMULUS_DT = 0.1

# Reward magnitude threshold for IMPULSE NeuralReflexNet record_outcome —
# verbatim from spirit_worker.py:8423.
NS_REWARD_THRESHOLD = 0.05

# Persistence cadence — save state every N ticks (in addition to MODULE_SHUTDOWN).
STATE_PERSIST_EVERY_N_TICKS = 100

# Module name (matches titan_HCL row line 982).
MODULE_NAME = "ns_module"


def encode_ns_state(
    programs: Optional[dict],
    urgencies: Optional[dict] = None,
) -> np.ndarray:
    """Encode NS program state to a (11, 4) float32 numpy array suitable for direct write to `titanvm_registers.bin`
    via StateRegistryWriter.
    """
    arr = np.zeros((NS_PROGRAM_COUNT, NS_FIELD_COUNT), dtype=np.float32)
    if not programs:
        return arr
    urgencies = urgencies or {}
    for i, name in enumerate(NS_PROGRAM_NAMES):
        prog = programs.get(name)
        if prog is None:
            continue
        arr[i, FIELD_URGENCY] = float(urgencies.get(name, 0.0))
        arr[i, FIELD_FIRE_COUNT] = float(getattr(prog, "fire_count", 0))
        arr[i, FIELD_TOTAL_UPDATES] = float(getattr(prog, "total_updates", 0))
        arr[i, FIELD_LAST_LOSS] = float(getattr(prog, "last_loss", 0.0))
    return arr


def decode_ns_state(arr: np.ndarray) -> dict[str, dict[str, float]]:
    """Reverse of `encode_ns_state` — returns `{program_name: {urgency, fire_count, total_updates, last_loss}}`."""
    if arr.shape != (NS_PROGRAM_COUNT, NS_FIELD_COUNT):
        raise ValueError(
            f"titanvm_registers shape mismatch: expected "
            f"({NS_PROGRAM_COUNT}, {NS_FIELD_COUNT}), got {arr.shape}"
        )
    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(NS_PROGRAM_NAMES):
        out[name] = {
            "urgency": float(arr[i, FIELD_URGENCY]),
            "fire_count": float(arr[i, FIELD_FIRE_COUNT]),
            "total_updates": float(arr[i, FIELD_TOTAL_UPDATES]),
            "last_loss": float(arr[i, FIELD_LAST_LOSS]),
        }
    return out


def _build_neural_nervous_system(full_config: dict):
    """Construct a NeuralNervousSystem."""
    from titan_hcl.logic.neural_nervous_system import NeuralNervousSystem
    project_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    nn_cfg = (get_params("neural_nervous_system") or {})
    data_dir = nn_cfg.get("data_dir") or os.path.join(
        project_root, "data", "neural_nervous_system")
    return NeuralNervousSystem(config=nn_cfg, data_dir=data_dir)


def _maybe_get_writer(spec, titan_id: str):
    """Lazily construct a StateRegistryWriter for titanvm_registers.bin."""
    try:
        from titan_hcl.core.state_registry import (
            StateRegistryWriter,
            ensure_shm_root,
        )
        shm_root = ensure_shm_root(titan_id=titan_id)
        return StateRegistryWriter(spec, shm_root)
    except Exception as e:
        logger.warning(
            "[NSWorker] titanvm_registers writer init failed: %s — "
            "slot writes disabled", e)
        return None


def _maybe_get_titanvm_spec():
    """Build the RegistrySpec for titanvm_registers.bin."""
    from titan_hcl.core.state_registry import RegistrySpec
    from titan_hcl._phase_c_constants import TITANVM_REGISTERS_SCHEMA_VERSION
    return RegistrySpec(
        name="titanvm_registers",
        dtype=np.dtype("<f4"),
        shape=(NS_PROGRAM_COUNT, NS_FIELD_COUNT),
        feature_flag="microkernel.shm_ns_enabled",
        schema_version=int(TITANVM_REGISTERS_SCHEMA_VERSION),
    )


# ── IMPULSE + INTUITION NS program engines ──────────

def _init_impulse_engine(config: dict):
    """Initialize Step 7.1 Impulse Engine."""
    try:
        from titan_hcl.logic.impulse_engine import ImpulseEngine
        return ImpulseEngine(config=config)
    except Exception as e:
        logger.warning("[NSWorker] ImpulseEngine init failed: %s", e)
        return None


def _init_intuition_engine(config: Optional[dict]):
    """Initialize INTUITION engine."""
    try:
        from titan_hcl.logic.intuition import IntuitionEngine
        return IntuitionEngine(config=config)
    except Exception as e:
        logger.warning("[NSWorker] IntuitionEngine init failed: %s", e)
        return None


def _build_shm_reader_bank(titan_id: str):
    """Construct ShmReaderBank for Inner Trinity + hormonal SHM reads."""
    try:
        from titan_hcl.api.shm_reader_bank import ShmReaderBank
        return ShmReaderBank(titan_id=titan_id)
    except Exception as e:
        logger.warning(
            "[NSWorker] ShmReaderBank init failed: %s — IMPULSE pipeline disabled",
            e)
        return None


def _build_impulse_state_writer(titan_id: str):
    """Construct StateRegistryWriter for impulse_engine_state.bin."""
    try:
        from titan_hcl.logic.spirit_state_specs import (
            IMPULSE_ENGINE_STATE_SPEC,
        )
        from titan_hcl.core.state_registry import (
            StateRegistryWriter,
            ensure_shm_root,
        )
        shm_root = ensure_shm_root(titan_id=titan_id)
        return StateRegistryWriter(IMPULSE_ENGINE_STATE_SPEC, shm_root)
    except Exception as e:
        logger.warning(
            "[NSWorker] impulse_engine_state writer init failed: %s — "
            "slot writes disabled", e)
        return None


def _publish_impulse_engine_state(
    writer,
    impulse_engine,
    shm_bank,
) -> None:
    """Write impulse_engine_state.bin payload."""
    if writer is None or impulse_engine is None:
        return
    try:
        import msgpack
    except Exception as e:
        logger.debug("[NSWorker] msgpack unavailable: %s", e)
        return

    engine_stats: dict[str, Any] = {}
    try:
        if hasattr(impulse_engine, "get_stats"):
            engine_stats = dict(impulse_engine.get_stats())
    except Exception as e:
        logger.debug("[NSWorker] ImpulseEngine.get_stats raised: %s", e)

    per_hormone: dict[str, dict[str, float]] = {}
    if shm_bank is not None:
        try:
            horm_snap = shm_bank.read_hormonal()
            if horm_snap and isinstance(horm_snap.get("hormones"), dict):
                # ShmReaderBank surfaces hormones with field names per
                # HORMONE_FIELDS. Map to legacy spirit_state_publisher
                # schema keys (consumers depend on these names).
                for name, fields in horm_snap["hormones"].items():
                    per_hormone[str(name)] = {
                        "level": float(fields.get("level", 0.0)),
                        "fire_threshold": float(fields.get("threshold", 0.0)),
                        "refractory_until_ts": float(
                            fields.get("refractory", 0.0)),
                        "peak_level": float(fields.get("peak_level", 0.0)),
                        "last_fire_ts": 0.0,
                    }
        except Exception as e:
            logger.debug("[NSWorker] hormonal SHM read failed: %s", e)

    payload = {
        "engine": engine_stats,
        "hormones": per_hormone,
        "ts": time.time(),
    }
    try:
        encoded = msgpack.packb(payload, use_bin_type=True)
        from titan_hcl._phase_c_constants import IMPULSE_ENGINE_STATE_MAX_BYTES
        max_bytes = int(IMPULSE_ENGINE_STATE_MAX_BYTES)
        if len(encoded) > max_bytes:
            logger.warning(
                "[NSWorker] impulse_engine_state payload %d > cap %d — skipping",
                len(encoded), max_bytes)
            return
        writer.write_variable(encoded)
    except Exception as e:
        swallow_warn('[NSWorker] impulse_engine_state write failed', e,
                     key="modules.ns_worker.impulse_engine_state_write_failed", throttle=100)



def _ns_state_path(full_config: dict) -> str:
    """Resolve `data/ns_worker_state.json` per data_dir config."""
    data_dir = (get_params("memory_and_storage") or {}).get(
        "data_dir", "./data")
    if not data_dir:
        data_dir = "./data"
    return os.path.join(data_dir, "ns_worker_state.json")


def _load_ns_state(path: str, impulse_engine, intuition_engine) -> None:
    """Restore adaptive state from JSON on boot. critical-data."""
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
    except Exception as e:
        logger.warning("[NSWorker] state load failed (%s): %s", path, e)
        return
    if impulse_engine is not None:
        try:
            ie = state.get("impulse_engine", {})
            if "threshold" in ie:
                impulse_engine._threshold = float(ie["threshold"])
            if "outcome_history" in ie and isinstance(
                    ie["outcome_history"], list):
                # ImpulseEngine uses _outcome_history deque (cap 100 per
                # impulse_engine.py:64); ndarray-safe truncation.
                from collections import deque
                impulse_engine._outcome_history = deque(
                    ie["outcome_history"][-100:], maxlen=100)
            logger.info(
                "[NSWorker] ImpulseEngine restored: threshold=%.4f",
                getattr(impulse_engine, "_threshold", 0.0))
        except Exception as e:
            logger.warning("[NSWorker] ImpulseEngine restore failed: %s", e)
    if intuition_engine is not None:
        try:
            ig = state.get("intuition_engine", {})
            if "trust" in ig:
                intuition_engine._trust = float(ig["trust"])
            if "suggestion_count" in ig:
                intuition_engine._suggestion_count = int(ig["suggestion_count"])
            logger.info(
                "[NSWorker] IntuitionEngine restored: trust=%.3f",
                getattr(intuition_engine, "_trust", 0.5))
        except Exception as e:
            logger.warning("[NSWorker] IntuitionEngine restore failed: %s", e)


def _save_ns_state(path: str, impulse_engine, intuition_engine) -> None:
    """Snapshot adaptive state to JSON. critical-data."""
    state: dict[str, Any] = {"ts": time.time()}
    if impulse_engine is not None:
        try:
            state["impulse_engine"] = {
                "threshold": float(getattr(impulse_engine, "_threshold", 0.3)),
                "outcome_history": list(
                    getattr(impulse_engine, "_outcome_history", []))[-100:],
            }
        except Exception:
            pass
    if intuition_engine is not None:
        try:
            state["intuition_engine"] = {
                "trust": float(getattr(intuition_engine, "_trust", 0.5)),
                "suggestion_count": int(
                    getattr(intuition_engine, "_suggestion_count", 0)),
            }
        except Exception:
            pass
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Atomic write — temp + rename per critical-data discipline.
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, path)
    except Exception as e:
        logger.warning("[NSWorker] state save failed (%s): %s", path, e)


# ── IMPULSE tick pipeline ─────────────────────────

def _run_impulse_tick(
    send_queue,
    name: str,
    impulse_engine,
    intuition_engine,
    shm_bank,
) -> None:
    """Run one IMPULSE NS program tick."""
    if not impulse_engine or shm_bank is None:
        return

    # SHM reads for Inner Trinity tensors.
    body_snap = None
    mind_snap = None
    spirit_snap = None
    try:
        body_snap = shm_bank.read_inner_body_5d()
        mind_snap = shm_bank.read_inner_mind_15d()
        spirit_snap = shm_bank.read_inner_spirit_45d()
    except Exception as e:
        swallow_warn('[NSWorker] inner trinity SHM read failed', e,
                     key="modules.ns_worker.inner_trinity_shm_read_failed", throttle=100)
        return

    body_values = body_snap["values"] if body_snap else [0.5] * 5
    mind_values = mind_snap["values"] if mind_snap else [0.5] * 15
    # spirit_tensor: ImpulseEngine.observe() accepts the unified spirit
    # tensor (45D). Reconstruct from SAT/CHIT/ANANDA groups.
    spirit_tensor: list = []
    if spirit_snap:
        spirit_tensor = (
            list(spirit_snap.get("SAT") or [])
            + list(spirit_snap.get("CHIT") or [])
            + list(spirit_snap.get("ANANDA") or [])
        )
    if not spirit_tensor:
        spirit_tensor = [0.5] * 45

    # IntuitionEngine.suggest() runs first so its _last_suggestion is fresh
    # for ImpulseEngine.observe() to read.
    intuition_suggestion = None
    if intuition_engine is not None:
        try:
            intuition_engine.suggest(
                body_values, mind_values, spirit_tensor, filter_down=None)
            intuition_suggestion = getattr(
                intuition_engine, "_last_suggestion", None)
        except Exception as e:
            logger.debug("[NSWorker] IntuitionEngine.suggest failed: %s", e)

    # ImpulseEngine.observe() — emit bus.IMPULSE on positive return.
    try:
        impulse = impulse_engine.observe(
            body_values, mind_values, spirit_tensor, intuition_suggestion)
        if impulse:
            now = time.time()
            try:
                send_queue.put({
                    "type": bus.IMPULSE,
                    "src": name,
                    "dst": "all",
                    "payload": impulse,
                    "ts": now,
                })
            except Exception:
                pass
    except Exception as e:
        logger.warning("[NSWorker] ImpulseEngine.observe failed: %s", e)

    # HORMONE_STIMULUS bridge — Trinity deficit → IMPULSE hormone via
    # hormonal_worker. Replaces in-process spirit_worker.py:2692-2703 call.
    try:
        deficits = [abs(v - 0.5) for v in body_values + mind_values]
        max_deficit = max(deficits) if deficits else 0.0
        if max_deficit > HORMONE_STIMULUS_DEFICIT_THRESHOLD:
            now = time.time()
            send_queue.put({
                "type": bus.HORMONE_STIMULUS,
                "src": name,
                "dst": "hormonal_module",
                "payload": {
                    "hormone_name": "IMPULSE",
                    "stimulus": max_deficit * HORMONE_STIMULUS_SCALE,
                    "dt": HORMONE_STIMULUS_DT,
                    "src": f"{name}._run_impulse",
                    "ts": now,
                },
                "ts": now,
            })
    except Exception as e:
        logger.debug("[NSWorker] HORMONE_STIMULUS publish failed: %s", e)


def _handle_action_result(
    msg: dict,
    impulse_engine,
    intuition_engine,
    nervous_system,
) -> None:
    """Consume bus.ACTION_RESULT for IMPULSE outcome learning."""
    if not impulse_engine:
        return
    try:
        payload = msg.get("payload", {}) or {}
        impulse_id = payload.get("impulse_id")
        trinity_before = payload.get("trinity_before")
        trinity_after = payload.get("trinity_after")
        if not (impulse_id and trinity_before and trinity_after):
            return
        impulse_engine.record_outcome(
            impulse_id, trinity_before, trinity_after)

        # Discrete reward to IMPULSE NeuralReflexNet (in-process —
        # NeuralReflexNets live in ns_worker per master plan).
        if nervous_system is not None:
            try:
                delta = (
                    (float(trinity_after.get("body", 0.5))
                     - float(trinity_before.get("body", 0.5))) * 0.4
                    + (float(trinity_after.get("mind", 0.5))
                       - float(trinity_before.get("mind", 0.5))) * 0.3
                    + (float(trinity_after.get("spirit", 0.5))
                       - float(trinity_before.get("spirit", 0.5))) * 0.3
                )
                if abs(delta) > NS_REWARD_THRESHOLD:
                    try:
                        nervous_system.record_outcome(
                            reward=delta,
                            program="IMPULSE",
                            source="ns_worker.action_result")
                    except TypeError:
                        # Backward-compat: older signature without kwargs.
                        nervous_system.record_outcome(delta)
            except Exception as e:
                logger.debug("[NSWorker] NS record_outcome failed: %s", e)
    except Exception as e:
        logger.warning("[NSWorker] ACTION_RESULT handling failed: %s", e)


from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)
from titan_hcl.params import get_params

_WORKER_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace


@with_error_envelope(module_name="ns_module", subsystem="entry", severity=_phase11_sev.FATAL)
def ns_worker_main(
    recv_queue,
    send_queue,
    name: str,
    config: dict,
) -> None:
    """Main loop for the NS worker subprocess."""
    # readiness flag reset per entry.
    global _WORKER_READY, _BOOT_DEADLINE
    _WORKER_READY = False
    _BOOT_DEADLINE = boot_deadline_from_now()

    project_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    _state_writer = None
    try:
        from titan_hcl.core.module_state import (
            BootPriority,
            ModuleStateWriter,
        )
        _state_writer = ModuleStateWriter(
            module_name="ns_module",
            layer="L2",
            boot_priority=BootPriority.OPTIONAL_POST_BOOT,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[NSWorker] Phase 11 ModuleStateWriter init failed "
            "(continuing on legacy path): %s", _sw_err)

    full_config = config or {}
    from titan_hcl.core.state_registry import resolve_titan_id
    titan_id = (
        (get_params("info_banner") or {}).get("titan_id")
        or resolve_titan_id()
    )

    logger.info("[NSWorker] Booting — titan_id=%s, name=%s", titan_id, name)

    try:
        nervous_system = _build_neural_nervous_system(full_config)
    except Exception as e:
        logger.error("[NSWorker] NeuralNervousSystem init failed: %s — exiting", e)
        return

    flag_on = bool(
        (get_params("microkernel") or {}).get("shm_ns_enabled", False))
    writer = None
    if flag_on:
        spec = _maybe_get_titanvm_spec()
        writer = _maybe_get_writer(spec, titan_id)

    # IMPULSE + INTUITION NS programs.
    # Both engines instantiated under flag-on; spirit_worker's legacy paths
    # gated off in parallel
    impulse_engine = None
    intuition_engine = None
    shm_bank = None
    impulse_state_writer = None
    ns_state_path = _ns_state_path(full_config)
    if flag_on:
        impulse_engine = _init_impulse_engine(get_params("impulse"))
        intuition_engine = _init_intuition_engine(full_config)
        shm_bank = _build_shm_reader_bank(titan_id)
        impulse_state_writer = _build_impulse_state_writer(titan_id)
        # critical-data: restore adaptive state on boot.
        _load_ns_state(ns_state_path, impulse_engine, intuition_engine)
        logger.info(
            "[NSWorker] IMPULSE pipeline armed — engine=%s intuition=%s "
            "shm_bank=%s state_writer=%s",
            "yes" if impulse_engine else "no",
            "yes" if intuition_engine else "no",
            "yes" if shm_bank else "no",
            "yes" if impulse_state_writer else "no")

    last_urgencies: dict[str, float] = {n: 0.0 for n in NS_PROGRAM_NAMES}

    boot_ts = time.time()
    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
            logger.info(
                "[NSWorker] SHM slot state=booted (awaiting MODULE_PROBE_REQUEST from titan_hcl)")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[NSWorker] Phase 11 write_state(booted) failed: %s", _swb_err)
    if hasattr(bus, "NS_READY"):
        try:
            send_queue.put({
                "type": bus.NS_READY, "src": name, "dst": "all",
                "payload": {
                    "titan_id": titan_id, "ts": boot_ts,
                    "program_count": NS_PROGRAM_COUNT,
                    "slot_writer_active": writer is not None,
                },
                "ts": boot_ts,
            })
        except Exception:
            pass

    last_heartbeat_ts = 0.0
    last_slot_write_ts = 0.0
    last_impulse_tick_ts = 0.0
    last_impulse_state_publish_ts = 0.0
    last_state_persist_tick = 0
    epoch_count = 0
    error_count = 0
    slot_write_count = 0
    impulse_tick_count = 0
    impulse_publish_count = 0
    urg_input_read_err_count = 0  # first-fail + every-100th log

    # Whatever ends this process, the common wrapper runs this (core/worker_shutdown.py); the shutdown message only leaves.
    from titan_hcl.core.worker_shutdown import register_shutdown_save
    # Either engine alone is worth saving: `_save_ns_state` writes each one by itself.
    if flag_on and (impulse_engine is not None or intuition_engine is not None):
        register_shutdown_save(name, lambda: _save_ns_state(
            ns_state_path, impulse_engine, intuition_engine))

    while True:
        now = time.time()

        # IMPULSE tick — spirit-clock 60s cadence preserved verbatim from
        # spirit_worker. Independent of NS epoch cadence; runs even when no
        # message is on the recv_queue.
        if (flag_on and impulse_engine is not None
                and (now - last_impulse_tick_ts) >= IMPULSE_TICK_INTERVAL_S):
            _run_impulse_tick(
                send_queue, name, impulse_engine, intuition_engine, shm_bank)
            last_impulse_tick_ts = now
            impulse_tick_count += 1
            if (impulse_tick_count - last_state_persist_tick
                    >= STATE_PERSIST_EVERY_N_TICKS):
                _save_ns_state(ns_state_path, impulse_engine, intuition_engine)
                last_state_persist_tick = impulse_tick_count

        # impulse_engine_state.bin publish — 1 Hz per line 711.
        # single-writer: spirit_worker's _publish_impulse_engine_state
        # gated off under flag-on.
        if (flag_on and impulse_state_writer is not None
                and impulse_engine is not None
                and (now - last_impulse_state_publish_ts)
                >= IMPULSE_STATE_PUBLISH_INTERVAL_S):
            _publish_impulse_engine_state(
                impulse_state_writer, impulse_engine, shm_bank)
            last_impulse_state_publish_ts = now
            impulse_publish_count += 1

        if now - last_heartbeat_ts >= HEARTBEAT_INTERVAL_S:
            try:
                send_queue.put({
                    "type": bus.MODULE_HEARTBEAT, "src": name, "dst": "guardian",
                    "payload": {
                        "alive": True, "ts": now,
                        "epoch_count": epoch_count,
                        "slot_write_count": slot_write_count,
                        "error_count": error_count,
                        "slot_writer_active": writer is not None,
                        "impulse_tick_count": impulse_tick_count,
                        "impulse_publish_count": impulse_publish_count,
                        "impulse_pipeline_active": (
                            impulse_engine is not None
                            and shm_bank is not None),
                    },
                    "ts": now,
                })
            except Exception:
                pass
            # SHM-slot heartbeat sidecar.
            if _state_writer is not None and shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE):
                try:
                    _state_writer.heartbeat()
                except Exception:  # noqa: BLE001
                    pass
            last_heartbeat_ts = now

        try:
            msg = recv_queue.get(timeout=POLL_INTERVAL_S)
        except Empty:
            continue
        except Exception:
            continue

        msg_type = msg.get("type")

        # ── — MODULE_PROBE_REQUEST handler ─────────────
        if msg_type == bus.MODULE_PROBE_REQUEST and _state_writer is not None:
            try:
                from titan_hcl.core.probe_dispatcher import (
                    handle_module_probe_request,
                )
                handle_module_probe_request(
                    msg,
                    probe_fn=None,
                    send_queue=send_queue,
                    module_name=name,
                    state_writer=_state_writer,
                )
            except Exception as _probe_err:  # noqa: BLE001
                logger.warning(
                    "[NSWorker] MODULE_PROBE_REQUEST handler failed: %s",
                    _probe_err)
            continue

        try:
            from titan_hcl.core import worker_swap_handler as _swap
            if _swap.maybe_dispatch_swap_msg(msg):
                continue
        except Exception:
            pass

        if msg_type == bus.MODULE_SHUTDOWN:
            logger.info("[NSWorker] Shutdown received — exiting")
            return

        is_epoch_tick = msg_type == getattr(bus, "KERNEL_EPOCH_TICK", "KERNEL_EPOCH_TICK") \
            or msg_type == getattr(bus, "EPOCH_TICK", "EPOCH_TICK")
        if is_epoch_tick:
            epoch_count += 1
            if shm_bank is not None:
                try:
                    _urg_snap = shm_bank.read_ns_program_urgencies_input()
                    if _urg_snap and isinstance(_urg_snap, dict):
                        _urg_per = _urg_snap.get("urgencies_by_program") or {}
                        for _name in NS_PROGRAM_NAMES:
                            if _name in _urg_per:
                                try:
                                    _curr = float(_urg_per[_name])
                                except (TypeError, ValueError):
                                    continue
                                _prev = last_urgencies.get(_name, 0.0)
                                # Peak-hold-with-decay: snap to current
                                # value on any peak, decay otherwise.
                                last_urgencies[_name] = max(
                                    _curr, _prev * URGENCY_PEAK_HOLD_DECAY)
                except Exception as _u_err:
                    if urg_input_read_err_count == 0 or \
                            urg_input_read_err_count % 100 == 0:
                        logger.warning(
                            "[NSWorker] ns_program_urgencies_input read "
                            "error (count=%d): %s",
                            urg_input_read_err_count + 1, _u_err)
                    urg_input_read_err_count += 1

            if writer is not None and (now - last_slot_write_ts) >= SLOT_WRITE_MIN_INTERVAL_S:
                try:
                    arr = encode_ns_state(
                        getattr(nervous_system, "programs", None),
                        urgencies=last_urgencies,
                    )
                    writer.write(arr)
                    slot_write_count += 1
                    last_slot_write_ts = now
                except Exception as e:
                    error_count += 1
                    logger.warning(
                        "[NSWorker] slot write failed (epoch=%d): %s",
                        epoch_count, e)
                try:
                    send_queue.put_nowait({
                        "type": bus.NS_URGENCIES_UPDATE,
                        "src": name,
                        "dst": "emot_cgn",
                        "payload": {
                            "urgencies_by_program": dict(last_urgencies),
                            "ts": now,
                        },
                    })
                except Exception as _emit_err:
                    logger.debug(
                        "[NSWorker] NS_URGENCIES_UPDATE emit failed: %s",
                        _emit_err)
            continue

        # ACTION_RESULT — IMPULSE outcome learning.
        # Adaptive threshold EMA + IMPULSE NeuralReflexNet discrete reward.
        if flag_on and msg_type == bus.ACTION_RESULT:
            _handle_action_result(
                msg, impulse_engine, intuition_engine, nervous_system)
            continue
