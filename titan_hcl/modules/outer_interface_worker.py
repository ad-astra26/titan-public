"""outer_interface_worker — L2 Subprocess."""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from queue import Empty
from typing import Any, Optional

from titan_hcl import bus
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev
from titan_hcl.logic import what_a_picture_says
from titan_hcl.logic.what_came import HIMSELF, observe

logger = logging.getLogger("outer_interface_worker")

# Module name (matches Guardian registry per outer_interface_worker row).
MODULE_NAME = "outer_interface_worker"

# module-level readiness sentinel
# mirrored to per-process SHM slot via ModuleStateWriter. Set False at
# import; flipped True after OuterInterface init + publisher start.
from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)
from titan_hcl.params import get_params

_WORKER_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace

# Cadence + lifecycle constants (defaults — per-titan overridable via [outer_interface]).
HEARTBEAT_INTERVAL_S = 10.0           # MODULE_HEARTBEAT_INTERVAL_S
POLL_INTERVAL_S = 0.2
SAVE_RECIPES_DEFAULT_S = 300.0        # narrator.save_dynamic_recipes cadence
SELF_EXPLORATION_DEFAULT_S = 30.0     # tick_self_exploration cadence
PUBLISHER_DEFAULT_S = 2.5             # OUTER_INTERFACE_STATS_UPDATED cadence

_OUTER_INTERFACE_WORKER_SUBSCRIBE_TOPICS: list[str] = [
    # Composition + advisor feeds
    bus.REASONING_STATS_UPDATED,   # cognitive_worker → composition word-boost feed
    bus.NEUROMOD_STATS_UPDATED,    # cognitive_worker (2.5s) → GABA bus-layer fallback
    bus.CHI_UPDATED,               # cognitive_worker (per epoch) → chi for tick_self_exploration
    bus.KERNEL_EPOCH_TICK,         # 1 Hz tick — gates tick_self_exploration()
    bus.EXPRESSION_FIRED,          # cognitive_worker (composite ∈ SPEAK/SOCIAL/ART/MUSIC/KIN)
    bus.ACTION_RESULT,             # an act of his ended: the work it made is seen or heard
    bus.WORLD_ANSWERED,            # API → somebody brought him a work
    bus.DREAM_STATE_CHANGED,       # he falls asleep: he learns what his own pictures say of him
    bus.CONVERSATION_STIMULUS,     # chat / outer dispatch → narrator perturbation pre-compute
    bus.SPEAK_REQUEST_PENDING,     # cognitive_worker → compute WORD_PERTURBATION_HINT
    # Kin resonance signal — substantive kin-related bus event today
    bus.GREAT_KIN_PULSE,           # cross-titan kin resonance (post-maturity gate)
    # Lifecycle
    bus.MODULE_SHUTDOWN,
    bus.SAVE_NOW,                  # shadow_swap orchestrator (when re-enabled)
]


def _send_msg(send_queue, msg_type: str, src: str, dst: str, payload: dict,
              rid=None) -> None:
    """Best-effort enqueue helper — never raises (heartbeat path)."""
    try:
        msg = {"type": msg_type, "src": src, "dst": dst, "payload": payload,
               "ts": time.time()}
        if rid is not None:
            msg["rid"] = rid
        send_queue.put(msg)
    except Exception:
        pass


def _send_heartbeat(send_queue, name: str, extra: Optional[dict] = None,
                    state_writer: Optional[Any] = None) -> None:
    """Emit MODULE_HEARTBEAT to guardian_HCL with current RSS."""
    try:
        import resource
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        rss_mb = 0.0
    payload = {"alive": True, "ts": time.time(), "rss_mb": round(rss_mb, 1),
               "chunk": "A4"}
    if extra:
        payload.update(extra)
    _send_msg(send_queue, bus.MODULE_HEARTBEAT, name, "guardian", payload)
    if state_writer is not None and shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE):
        try:
            state_writer.heartbeat()
        except Exception:  # noqa: BLE001 — never crash heartbeat
            pass


def _heartbeat_loop(recv_queue, send_queue, name: str, *, flag_off: bool,
                    state_writer: Optional[Any] = None) -> None:
    """Heartbeat-only loop for flag-off / defensive-noop branches."""
    last_heartbeat_ts = 0.0
    while True:
        now = time.time()
        if now - last_heartbeat_ts >= HEARTBEAT_INTERVAL_S:
            _send_heartbeat(send_queue, name, extra={"flag_off_noop": flag_off},
                            state_writer=state_writer)
            last_heartbeat_ts = now
        try:
            msg = recv_queue.get(timeout=POLL_INTERVAL_S)
        except Empty:
            continue
        except Exception:
            continue
        mtype = msg.get("type") if isinstance(msg, dict) else None
        if mtype == bus.MODULE_PROBE_REQUEST and state_writer is not None:
            try:
                from titan_hcl.core.probe_dispatcher import (
                    handle_module_probe_request,
                )
                handle_module_probe_request(
                    msg, probe_fn=None, send_queue=send_queue,
                    module_name=name, state_writer=state_writer,
                )
            except Exception as _probe_err:  # noqa: BLE001
                logger.warning(
                    "[OuterInterfaceWorker] MODULE_PROBE_REQUEST handler "
                    "failed (flag_off branch): %s", _probe_err)
            continue
        if mtype == bus.MODULE_SHUTDOWN:
            logger.info(
                "[OuterInterfaceWorker] Shutdown received (flag_off branch)")
            return


def _init_outer_interface(config: dict, titan_id: str):
    """Construct an OuterInterface with the canonical 3-engine cluster (decoder + narrator + advisor +
    composition_engine via narrator).
    """
    try:
        from titan_hcl.logic.outer_interface import OuterInterface
    except Exception as e:
        logger.error(
            "[OuterInterfaceWorker] OuterInterface import failed: %s", e,
            exc_info=True)
        return None

    oi_cfg = (get_params("outer_interface") or {})
    word_recipe_dir = oi_cfg.get("word_recipe_dir", "data")

    # Resolve absolute path against project root so the worker subprocess
    # writes to the canonical data/ subtree (not subprocess cwd).
    project_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    if not os.path.isabs(word_recipe_dir):
        word_recipe_dir = os.path.join(project_root, word_recipe_dir)

    # kin.dna params (neurochemical reward params for kin resonance — fed
    # through advisor's GABA-governed cooldown surface).
    dna_params = (get_params("kin") or {}).get("dna", {}) or None

    try:
        outer_interface = OuterInterface(
            word_recipe_dir=word_recipe_dir,
            inner_memory=None,           # worker uses bus events for memory, not direct attr access
            dna_params=dna_params,
            params_config=config,
        )
    except Exception as e:
        logger.error(
            "[OuterInterfaceWorker] OuterInterface init failed: %s — "
            "entering defensive heartbeat loop", e, exc_info=True)
        return None

    logger.info(
        "[OuterInterfaceWorker] OuterInterface booted — word_recipe_dir=%s "
        "narrator=%s advisor=%s (self-exploration enabled)",
        word_recipe_dir,
        outer_interface.narrator is not None,
        outer_interface.advisor is not None,
    )
    return outer_interface


# ARG ORDER (template-canonical — see cognitive_worker.py:135-137): every
# Guardian-spawned L2 worker entry follows (recv_queue, send_queue, name, config).
@with_error_envelope(module_name="outer_interface_worker", subsystem="entry", severity=_phase11_sev.FATAL)
def outer_interface_worker_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """Main loop for the outer_interface_worker subprocess."""
    # === BOILERPLATE: spawn-mode sys.path bootstrap ===
    project_root = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from titan_hcl.core.worker_bus_bootstrap import setup_worker_bus
    try:
        recv_queue, send_queue, _bus_client = setup_worker_bus(
            name, recv_queue, send_queue,
            topics=_OUTER_INTERFACE_WORKER_SUBSCRIBE_TOPICS,
        )
    except Exception as _err:
        logger.error(
            "[OuterInterfaceWorker] setup_worker_bus failed: %s — exiting",
            _err, exc_info=True)
        return

    # === BOILERPLATE: pdeathsig installation ===
    try:
        from titan_hcl.core.worker_lifecycle import install_parent_death_signal
        install_parent_death_signal()
    except Exception as _err:
        logger.debug("[OuterInterfaceWorker] pdeathsig install skipped: %s", _err)

    # reset module-level readiness sentinel.
    global _WORKER_READY, _BOOT_DEADLINE
    _WORKER_READY = False
    _BOOT_DEADLINE = boot_deadline_from_now()

    from titan_hcl.core.state_registry import resolve_titan_id
    titan_id = (
        (get_params("info_banner") or {}).get("titan_id")
        or resolve_titan_id()
        or "T1"
    )
    boot_ts = time.time()

    _state_writer = None
    try:
        from titan_hcl.core.module_state import (
            BootPriority,
            ModuleStateWriter,
        )
        _state_writer = ModuleStateWriter(
            module_name=name,
            layer="L2",
            boot_priority=BootPriority.OPTIONAL_POST_BOOT,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[OuterInterfaceWorker] Phase 11 ModuleStateWriter init failed "
            "(continuing — SHM slot disabled): %s", _sw_err)

    microkernel_cfg = get_params("microkernel") or {}
    worker_enabled = bool(microkernel_cfg.get("outer_interface_worker_enabled", True))
    oi_section_enabled = bool(
        (get_params("outer_interface") or {}).get("enabled", True))

    if not (worker_enabled and oi_section_enabled):
        logger.info(
            "[OuterInterfaceWorker] worker_enabled=%s outer_interface.enabled=%s "
            "— entering heartbeat-only no-op loop.",
            worker_enabled, oi_section_enabled)
        _WORKER_READY = True
        if _state_writer is not None:
            try:
                _state_writer.write_state("booted")
            except Exception as _swb_err:  # noqa: BLE001
                logger.warning(
                    "[OuterInterfaceWorker] Phase 11 write_state(booted) "
                    "(flag_off worker_disabled) failed: %s", _swb_err)
        _heartbeat_loop(recv_queue, send_queue, name, flag_off=True,
                        state_writer=_state_writer)
        return

    logger.info(
        "[OuterInterfaceWorker] Booting (titan_id=%s, l0_rust=true) — chunk A4 "
        "skeleton. Bus dispatcher / publishers / SPEAK consumer updates land "
        "in chunks A6–A8.", titan_id)

    # === MODULE-IFIC: OuterInterface init ===
    outer_interface = _init_outer_interface(config, titan_id)
    if outer_interface is not None:
        try:
            outer_interface.load_state()
        except Exception as _ld_err:  # noqa: BLE001
            logger.warning(
                "[OuterInterfaceWorker] outer_interface.load_state() failed: %s",
                _ld_err)
    if outer_interface is None:
        # Defensive — _init_outer_interface logs the failure. Fall into
        # heartbeat-only loop so guardian doesn't restart-loop us.
        logger.warning(
            "[OuterInterfaceWorker] OuterInterface init returned None — "
            "entering defensive heartbeat loop.")
        # init-failure branch transitions slot to
        # `unhealthy` so titan_hcl + observatory surface the degraded
        # state rather than treating it as a healthy boot.
        if _state_writer is not None:
            try:
                _state_writer.write_state("unhealthy")
            except Exception as _swb_err:  # noqa: BLE001
                logger.warning(
                    "[OuterInterfaceWorker] Phase 11 write_state(unhealthy) "
                    "(init_failed) failed: %s", _swb_err)
        _heartbeat_loop(recv_queue, send_queue, name, flag_off=True,
                        state_writer=_state_writer)
        return

    # state_refs dict for snapshot publishers (A7) — populated here so the
    # template-canonical shape consumed by future snapshot builder threads
    # is established at boot.
    state_refs: dict = {
        "outer_interface": outer_interface,
        "_last_neuromod_gaba": 0.5,    # NEUROMOD_STATE handler updates this (A6)
        "_lang_boosts": {},            # REASONING_STATS_UPDATED handler populates (A6)
        "_lang_bias": {},              # REASONING_STATS_UPDATED handler populates (A6)
        "_advisor_state_cache": None,  # outbound ADVISOR_REFRACTORY_STATE prev value
        "_save_recipes_ts": time.time(),
        "_publisher_ts": time.time(),
        "_self_exploration_ts": time.time(),
    }

    # Cadences (from [outer_interface] params with defaults).
    oi_cfg = (get_params("outer_interface") or {})
    save_recipes_every_s = float(oi_cfg.get(
        "save_recipes_every_s", SAVE_RECIPES_DEFAULT_S))
    self_exploration_cadence_s = float(oi_cfg.get(
        "self_exploration_cadence_s", SELF_EXPLORATION_DEFAULT_S))
    publisher_cadence_s = float(oi_cfg.get(
        "publisher_cadence_s", PUBLISHER_DEFAULT_S))

    _publisher_stop_event = threading.Event()
    state_refs["_publisher_stop_event"] = _publisher_stop_event
    kin_signature_cadence_s = float((get_params("outer_interface") or {}).get(
        "kin_signature_cadence_s", PUBLISHER_DEFAULT_S))
    kin_society_cadence_s = float((get_params("outer_interface") or {}).get(
        "kin_society_cadence_s", 10.0))
    _publisher_thread = threading.Thread(
        target=_publisher_loop,
        args=(state_refs, send_queue, name, titan_id, _publisher_stop_event,
              publisher_cadence_s, kin_signature_cadence_s,
              kin_society_cadence_s, self_exploration_cadence_s,
              save_recipes_every_s),
        name=f"outer_interface_publisher_{titan_id}",
        daemon=True,
    )
    _publisher_thread.start()

    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
            logger.info(
                "[OuterInterfaceWorker] SHM slot state=booted (awaiting MODULE_PROBE_REQUEST from titan_hcl)")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[OuterInterfaceWorker] Phase 11 write_state(booted) "
                "failed: %s", _swb_err)
    logger.info(
        "[OuterInterfaceWorker] online — publisher cadences: "
        "stats=%.2fs kin_sig=%.2fs kin_soc=%.2fs self_explore=%.2fs save_recipes=%.0fs",
        publisher_cadence_s, kin_signature_cadence_s, kin_society_cadence_s,
        self_exploration_cadence_s, save_recipes_every_s)

    from titan_hcl.core.worker_shutdown import register_shutdown_save
    register_shutdown_save(name, lambda: _save_state_on_shutdown(state_refs))
    last_heartbeat_ts = 0.0
    while True:
        now = time.time()

        # Periodic heartbeat.
        if now - last_heartbeat_ts >= HEARTBEAT_INTERVAL_S:
            _send_heartbeat(send_queue, name, state_writer=_state_writer)
            last_heartbeat_ts = now

        # Pull next message (poll-timeout for heartbeat tick).
        try:
            msg = recv_queue.get(timeout=POLL_INTERVAL_S)
        except Empty:
            continue
        except Exception:
            continue

        msg_type = msg.get("type")

        # ── — MODULE_PROBE_REQUEST handler ────────
        if msg_type == bus.MODULE_PROBE_REQUEST:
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
                    "[OuterInterfaceWorker] MODULE_PROBE_REQUEST handler "
                    "failed: %s", _probe_err)
            continue

        # supervision-transfer dispatch (matches hormonal_worker:302-307).
        try:
            from titan_hcl.core import worker_swap_handler as _swap
            if _swap.maybe_dispatch_swap_msg(msg):
                continue
        except Exception:
            pass

        if msg_type == bus.MODULE_SHUTDOWN:
            logger.info(
                "[OuterInterfaceWorker] Shutdown received — stopping publisher "
                "daemon + exiting")
            stop_evt = state_refs.get("_publisher_stop_event")
            if stop_evt is not None:
                stop_evt.set()
            return

        try:
            _dispatch_msg(msg, msg_type, state_refs, send_queue, name)
        except Exception as e:
            logger.warning(
                "[OuterInterfaceWorker] dispatch failed for %s: %s",
                msg_type, e, exc_info=False)


def _save_state_on_shutdown(state_refs: dict) -> None:
    """Persist OuterInterface state on shutdown — narrator dynamic recipes + advisor refractory + composition state."""
    outer_interface = state_refs.get("outer_interface")
    if outer_interface is None:
        return

    # Narrator dynamic recipes (data/word_recipes.json).
    try:
        narrator = getattr(outer_interface, "narrator", None)
        if narrator is not None and hasattr(narrator, "save_dynamic_recipes"):
            narrator.save_dynamic_recipes()
            logger.info(
                "[OuterInterfaceWorker] narrator.save_dynamic_recipes() ok")
    except Exception as e:
        logger.warning(
            "[OuterInterfaceWorker] narrator.save_dynamic_recipes() failed: %s",
            e)

    try:
        if hasattr(outer_interface, "save_state"):
            outer_interface.save_state()
            logger.info("[OuterInterfaceWorker] outer_interface.save_state() ok")
    except Exception as e:
        logger.warning(
            "[OuterInterfaceWorker] outer_interface.save_state() failed: %s",
            e)


# ── Bus dispatcher (chunk A6) ───────────────────────────────────────────────


def _dispatch_msg(msg: dict, msg_type: str, state_refs: dict,
                  send_queue, name: str) -> None:
    """Route an inbound bus message to its handler."""
    outer_interface = state_refs.get("outer_interface")
    if outer_interface is None:
        return  # defensive — should not happen post-boot

    payload = msg.get("payload") or {}

    if msg_type == bus.REASONING_STATS_UPDATED:
        _handle_reasoning_stats(payload, state_refs, outer_interface)
        return

    if msg_type == bus.NEUROMOD_STATS_UPDATED:
        _handle_neuromod_stats(payload, state_refs, outer_interface)
        return

    if msg_type == bus.CHI_UPDATED:
        _handle_chi_updated(payload, state_refs)
        return

    if msg_type == bus.KERNEL_EPOCH_TICK:
        _handle_epoch_tick(payload, state_refs, outer_interface)
        return

    if msg_type == bus.EXPRESSION_FIRED:
        _handle_expression_fired(payload, state_refs, outer_interface, send_queue, name)
        return

    if msg_type in (bus.ACTION_RESULT, bus.WORLD_ANSWERED):
        _handle_what_came(msg, outer_interface, send_queue, name)
        return

    if msg_type == bus.DREAM_STATE_CHANGED:
        if payload.get("is_dreaming"):
            _learn_in_his_sleep(state_refs)
        return

    if msg_type == bus.CONVERSATION_STIMULUS:
        _handle_conversation_stimulus(payload, state_refs, outer_interface)
        return

    if msg_type == bus.SPEAK_REQUEST_PENDING:
        _handle_speak_request_pending(payload, state_refs, outer_interface,
                                       send_queue, name)
        return

    if msg_type == bus.GREAT_KIN_PULSE:
        _handle_great_kin_pulse(payload, state_refs, outer_interface)
        return

    if msg_type == bus.SAVE_NOW:
        _save_state_on_shutdown(state_refs)
        return

    # Unhandled types (subscribed but no logic yet): silently no-op.
    # Future revisions or new subscribe topics land their handlers
    # here.


def _handle_reasoning_stats(payload: dict, state_refs: dict,
                             outer_interface) -> None:
    """Cache `_lang_boosts` + `_lang_bias` from cognitive_worker for the next SPEAK_REQUEST_PENDING-triggered
    WORD_PERTURBATION_HINT computation.
    """
    interpreted = (payload.get("interpreted") or {})
    if "word_boost" in interpreted:
        lang_boosts = interpreted.get("word_boost") or []
    else:
        lang_boosts = payload.get("word_boost", []) or []
    if "template_bias" in interpreted:
        lang_bias = interpreted.get("template_bias") or "default"
    else:
        lang_bias = payload.get("template_bias", "default")
    state_refs["_lang_boosts"] = lang_boosts
    state_refs["_lang_bias"] = lang_bias

    # Legacy parity: patch the composition_engine attribute if it exists.
    composition_engine = getattr(outer_interface, "_composition_engine", None)
    if composition_engine is not None and lang_boosts:
        try:
            composition_engine._reasoning_word_boosts = lang_boosts
            composition_engine._reasoning_template_bias = lang_bias
        except Exception as e:
            logger.debug(
                "[OuterInterfaceWorker] composition_engine patch skipped: %s", e)


def _handle_chi_updated(payload: dict, state_refs: dict) -> None:
    """Cache chi state from cognitive_worker's per-epoch CHI_UPDATED publish."""
    if not isinstance(payload, dict):
        return
    state_refs["_chi_state"] = {
        "circulation": float(payload.get("circulation", 0.5) or 0.5),
        "total": float(payload.get("total", 0.5) or 0.5),
    }


def _handle_neuromod_stats(payload: dict, state_refs: dict,
                            outer_interface) -> None:
    """Extract GABA level → cache for next tick's advisor.check_resume() + self_exploration tick. The payload is
    cognitive_worker's 2.5s coalesced neuromod state snapshot — looks like `{neuromods: {GABA: {level: 0.x}}}` or
    flatter `{GABA: 0.x, DA: 0.x, ...}` depending on producer.
    """
    gaba = None
    neuromods = payload.get("neuromods") or payload
    if isinstance(neuromods, dict):
        gaba_entry = neuromods.get("GABA")
        if isinstance(gaba_entry, dict):
            gaba = gaba_entry.get("level")
        elif isinstance(gaba_entry, (int, float)):
            gaba = float(gaba_entry)
    if gaba is not None:
        state_refs["_last_neuromod_gaba"] = float(gaba)

    # Resume-check is cheap — call inline whenever we get fresh GABA so the
    # advisor can flip out of EXTERNAL_PASSTHROUGH as soon as the cooldown
    # window expires (rather than waiting for the next epoch tick).
    try:
        outer_interface.check_resume(state_refs["_last_neuromod_gaba"])
    except Exception as e:
        logger.debug("[OuterInterfaceWorker] check_resume failed: %s", e)


def _handle_epoch_tick(payload: dict, state_refs: dict,
                        outer_interface) -> None:
    """1 Hz tick. Two responsibilities: 1. Track tick count for self-exploration cadence (default 30s). 2. Cache
    circadian_phase if payload carries it (some upstream emitters attach phase float; safe to skip if absent).
    """
    state_refs["_last_epoch_tick_ts"] = time.time()
    phase = payload.get("circadian_phase")
    if isinstance(phase, (int, float)):
        state_refs["_circadian_phase"] = float(phase)


# The drives whose act is asked for here. SPEAK has its own way (SPEAK_REQUEST), SOCIAL acts through the social worker, and KIN_SENSE waits until
# there are kin to sense.
_ACTS_BY_DRIVE = frozenset({"ART", "MUSIC"})


def _handle_expression_fired(payload: dict, state_refs: dict,
                              outer_interface, send_queue, name: str) -> None:
    """One of his drives fired (expression_worker): let the advisor decide whether he acts on it now, and ask for the
    act.
    """
    composite = payload.get("composite") or payload.get("type") or ""
    if composite not in {"SPEAK", "SOCIAL", "ART", "MUSIC", "KIN"}:
        return  # silently skip non-matching composites

    if composite in _ACTS_BY_DRIVE:
        for act in _tick_self_exploration(outer_interface, state_refs, [{
                "composite": composite, "urge": payload.get("urge", 0.5), "action_helper": payload.get("helper", "")}]):
            # "all": the main process opted in to this type; "agency" is a name only inside it, and the broker drops what it does not know
            _send_msg(send_queue, bus.OUTER_DISPATCH, name, "all", {
                "signals": [{"system": act["composite"], "urgency": float(act["urge"]), "helpers": [act["action_helper"]],
                             "wish": payload.get("ts")}],
                "ts": time.time(),
                "source": "self_exploration",
            })
            logger.info("[OuterInterfaceWorker] his drive %s asks for %s (urge %.3f)", composite, act["action_helper"], float(act["urge"]))


def _handle_what_came(msg: dict, outer_interface, send_queue, name: str) -> None:
    """An act of his ended, or somebody brought him something: his eye or ear looks at it, and the record keeps what
    it saw.
    """
    seen = observe(msg)
    if seen is None:
        return
    outer_interface.count_what_came()
    if seen["who"] != HIMSELF and seen["kind"] == "picture":
        _let_it_move_him(seen, send_queue, name)
    _send_msg(send_queue, bus.ANSWER_OBSERVED, name, "emot_cgn", seen)
    logger.info("[OuterInterfaceWorker] a %s by %s, %s", seen["kind"], seen["who"], "measured" if seen["measured"] else "could not be read")


def _let_it_move_him(seen: dict, send_queue, name: str) -> None:
    """The picture of somebody else says how he himself stood when he painted pictures like it; so far it moves his
    body and mind (`what_a_picture_says.py`). What it said and what was pushed is written down with it.
    """
    try:
        moved = what_a_picture_says.moves_him(seen["measured"], seen["at"])
    except Exception as e:  # noqa: BLE001 — a picture that cannot be read must still be kept
        logger.warning("[OuterInterfaceWorker] what the picture of %s says could not be read: %s", seen["who"], e, exc_info=True)
        return
    if moved is None:
        return
    seen["said"] = moved["said"].tolist()
    if moved["push"] is None or not (get_params("outer_interface") or {}).get("moved_by_pictures", True):
        return
    seen["push"] = moved["push"].tolist()
    for part, values in what_a_picture_says.by_part(moved["push"]).items():
        # "all": the four programs listen for this type; each takes what is for its part
        _send_msg(send_queue, bus.FELT_PUSH, name, "all", {"part": part, "values": values, "half_s": moved["half_s"]})
    logger.info("[OuterInterfaceWorker] the picture of %s moves him, at most %.3f in one value", seen["who"], max(map(abs, seen["push"])))


def _learn_in_his_sleep(state_refs: dict) -> None:
    """Some seconds of reckoning, beside the work of this process and never twice at once."""
    lesson = state_refs.get("lesson")
    if lesson is None or not lesson.is_alive():
        state_refs["lesson"] = threading.Thread(target=what_a_picture_says.lesson, daemon=True, name="reads-his-pictures")
        state_refs["lesson"].start()


def _handle_conversation_stimulus(payload: dict, state_refs: dict,
                                    outer_interface) -> None:
    """Chat / outer dispatch arriving — pause self-exploration + give narrator a chance to pre-compute word
    perturbations from message text.
    """
    try:
        outer_interface.on_external_interaction()
    except Exception as e:
        logger.debug(
            "[OuterInterfaceWorker] on_external_interaction (chat) failed: %s",
            e)

    # Optional: pre-warm narrator perturbation cache from incoming text.
    text = payload.get("text") or payload.get("message") or ""
    if text and outer_interface.narrator is not None:
        try:
            # Tokenize naively — narrator.get_word_perturbation expects bare
            # words. The narrator's internal logic handles unknowns gracefully.
            for word in str(text).split()[:32]:  # cap to avoid pathological inputs
                outer_interface.narrator.get_word_perturbation(word)
        except Exception as e:
            logger.debug("[OuterInterfaceWorker] narrator pre-warm failed: %s", e)


def _handle_speak_request_pending(payload: dict, state_refs: dict,
                                    outer_interface, send_queue,
                                    name: str) -> None:
    """cognitive_worker SPEAK_REQUEST_PENDING precursor → compute narrator.get_word_perturbation per candidate word →
    emit WORD_PERTURBATION_HINT (P2, TTL≤200ms consumer-side).
    """
    request_id = payload.get("request_id")
    candidate_words = payload.get("candidate_words") or []
    if not request_id or not candidate_words:
        return

    narrator = getattr(outer_interface, "narrator", None)
    if narrator is None:
        return

    perturbations: dict[str, float] = {}
    for word in candidate_words[:64]:  # cap to avoid pathological inputs
        try:
            p = narrator.get_word_perturbation(word)
        except Exception:
            p = None
        if isinstance(p, dict):
            # narrator returns a dict — extract a scalar perturbation
            # weight per word for the language_worker's downstream use.
            val = p.get("perturbation") or p.get("weight") or p.get("delta")
            if isinstance(val, (int, float)):
                perturbations[word] = float(val)
        elif isinstance(p, (int, float)):
            perturbations[word] = float(p)
        # Words not in narrator's vocabulary → skipped (consumer falls back
        # to un-perturbed for those words).

    _send_msg(send_queue, bus.WORD_PERTURBATION_HINT, name, "all", {
        "request_id": request_id,
        "words": list(perturbations.keys()),
        "perturbations": perturbations,
        "ts": time.time(),
    })


def _handle_great_kin_pulse(payload: dict, state_refs: dict,
                              outer_interface) -> None:
    """Cross-titan kin resonance signal (post-maturity-gate). Feeds the kin signature/society broadcast logic in A7 —
    for A6 we just cache the most-recent pulse so the next periodic KIN_SIGNATURE_UPDATED publisher has fresh
    state to surface.
    """
    state_refs["_last_kin_pulse"] = {
        "resonance_score": payload.get("resonance_score"),
        "peer": payload.get("peer") or payload.get("src"),
        "ts": payload.get("ts", time.time()),
    }


# ── Cadence-driven publishers (chunk A7) ────────────────────────────────────


def _publisher_loop(state_refs: dict, send_queue, name: str, titan_id: str,
                    stop_event: threading.Event,
                    publisher_cadence_s: float,
                    kin_signature_cadence_s: float,
                    kin_society_cadence_s: float,
                    self_exploration_cadence_s: float,
                    save_recipes_every_s: float) -> None:
    """Background daemon — fires every publisher_cadence_s (default 2.5s) and dispatches the four cadence-driven
    outputs per + outer_interface_worker Bus publications
    """
    last_stats_publish = 0.0
    last_kin_sig_publish = 0.0
    last_kin_soc_publish = 0.0
    last_self_explore = 0.0
    last_save_recipes = time.time()
    last_advisor_state_hash: Optional[tuple] = None
    sleep_interval = min(publisher_cadence_s, kin_signature_cadence_s) / 2.0
    sleep_interval = max(0.5, sleep_interval)  # don't busy-loop

    logger.debug(
        "[OuterInterfaceWorker] publisher_loop online — sleep_interval=%.2fs",
        sleep_interval)

    while not stop_event.is_set():
        now = time.time()
        outer_interface = state_refs.get("outer_interface")
        if outer_interface is None:
            # Worker init failed or shutdown in flight — back off.
            stop_event.wait(sleep_interval)
            continue

        # ── OUTER_INTERFACE_STATS_UPDATED (publisher_cadence_s, 2.5s) ────
        if now - last_stats_publish >= publisher_cadence_s:
            _publish_outer_interface_stats(
                outer_interface, state_refs, send_queue, name, titan_id)
            last_stats_publish = now

        # ── KIN_SIGNATURE_UPDATED (kin_signature_cadence_s, 2.5s) ────────
        if now - last_kin_sig_publish >= kin_signature_cadence_s:
            _publish_kin_signature(state_refs, send_queue, name, titan_id)
            last_kin_sig_publish = now

        # ── KIN_SOCIETY_UPDATED (kin_society_cadence_s, 10s) ─────────────
        if now - last_kin_soc_publish >= kin_society_cadence_s:
            _publish_kin_society(state_refs, send_queue, name, titan_id)
            last_kin_soc_publish = now

        # ── ADVISOR_REFRACTORY_STATE (on change) ──────────────────────────
        new_hash = _advisor_state_hash(outer_interface)
        if new_hash is not None and new_hash != last_advisor_state_hash:
            _publish_advisor_refractory_state(
                outer_interface, send_queue, name, titan_id)
            last_advisor_state_hash = new_hash

        # ── tick_self_exploration cadence (default 30s) ──────────────────
        if now - last_self_explore >= self_exploration_cadence_s:
            _tick_self_exploration(outer_interface, state_refs)
            last_self_explore = now

        # ── narrator.save_dynamic_recipes (default 300s) ─────────────────
        if now - last_save_recipes >= save_recipes_every_s:
            _save_dynamic_recipes_safely(outer_interface)
            last_save_recipes = now

        # Sleep until the next earliest deadline (or stop_event fires).
        stop_event.wait(sleep_interval)

    logger.debug("[OuterInterfaceWorker] publisher_loop exiting (stop_event set)")


def _publish_outer_interface_stats(outer_interface, state_refs: dict,
                                     send_queue, name: str,
                                     titan_id: str) -> None:
    """Emit OUTER_INTERFACE_STATS_UPDATED with outer_interface.get_stats()."""
    try:
        stats = outer_interface.get_stats()
    except Exception as e:
        logger.debug("[OuterInterfaceWorker] get_stats failed: %s", e)
        return
    _send_msg(send_queue, bus.OUTER_INTERFACE_STATS_UPDATED, name, "all", {
        "titan_id": titan_id,
        "stats": stats,
        "ts": time.time(),
    })


def _publish_kin_signature(state_refs: dict, send_queue, name: str,
                             titan_id: str) -> None:
    """Emit KIN_SIGNATURE_UPDATED with the most-recent kin pulse snapshot (cached by _handle_great_kin_pulse on
    inbound GREAT_KIN_PULSE).
    """
    last_pulse = state_refs.get("_last_kin_pulse") or {}
    _send_msg(send_queue, bus.KIN_SIGNATURE_UPDATED, name, "all", {
        "titan_id": titan_id,
        "peer": last_pulse.get("peer"),
        "resonance_score": last_pulse.get("resonance_score"),
        "last_pulse_ts": last_pulse.get("ts"),
        "ts": time.time(),
    })


def _publish_kin_society(state_refs: dict, send_queue, name: str,
                           titan_id: str) -> None:
    """Emit KIN_SOCIETY_UPDATED — coarse-grained 10s view of all known peers (from [kin.peers] config) and their
    last-observed pulse state. For now publishes the config'd peer list; richer social-graph state can come in a
    follow-up without re-touching the contract.
    """
    last_pulse = state_refs.get("_last_kin_pulse") or {}
    _send_msg(send_queue, bus.KIN_SOCIETY_UPDATED, name, "all", {
        "titan_id": titan_id,
        # Surface the most-recent pulse here too so consumers don't need to
        # cross-reference KIN_SIGNATURE_UPDATED.
        "most_recent_pulse": last_pulse,
        "ts": time.time(),
    })


def _advisor_state_hash(outer_interface) -> Optional[tuple]:
    """Compute a stable hash of the advisor's refractory-relevant state so we only publish ADVISOR_REFRACTORY_STATE
    when it actually changes.
    """
    advisor = getattr(outer_interface, "advisor", None)
    if advisor is None:
        return None
    try:
        base = tuple(sorted((advisor._base_refractory or {}).items()))
        last_actions = tuple(
            sorted((k, round(v, 1)) for k, v in (
                advisor._last_action_time or {}).items()))
        return (base, last_actions)
    except Exception:
        return None


def _publish_advisor_refractory_state(outer_interface, send_queue, name: str,
                                        titan_id: str) -> None:
    """Emit ADVISOR_REFRACTORY_STATE — consumed by cognitive_worker's SPEAK gate (A8): if
    `advisor_state[action_type].next_allowed_ts > now()`, cognitive_worker skips emitting SPEAK_REQUEST.
    """
    advisor = getattr(outer_interface, "advisor", None)
    if advisor is None:
        return
    try:
        base_refractory = advisor._base_refractory or {}
        last_action_time = advisor._last_action_time or {}
        cooldown_multiplier = float(getattr(outer_interface,
                                              "_cooldown_multiplier", 9.0))
    except Exception as e:
        logger.debug("[OuterInterfaceWorker] advisor introspection failed: %s", e)
        return

    now = time.time()
    action_refractory: dict[str, dict] = {}
    for action_type, base in base_refractory.items():
        last_ts = float(last_action_time.get(action_type, 0.0))
        # Use a simple GABA-naive refractory window estimate here — the
        # actual gate cognitive_worker applies just checks
        # `next_allowed_ts > now`. A precise model lives inside advisor.
        next_allowed = last_ts + float(base) * cooldown_multiplier if last_ts > 0 else 0.0
        action_refractory[action_type] = {
            "next_allowed_ts": next_allowed,
            "base_refractory_s": float(base),
        }

    _send_msg(send_queue, bus.ADVISOR_REFRACTORY_STATE, name, "all", {
        "titan_id": titan_id,
        "action_refractory": action_refractory,
        "cooldown_multiplier": cooldown_multiplier,
        "ts": now,
    })


def _curiosity(state_refs: dict) -> Optional[dict]:
    """His CURIOSITY as it is now, from shared memory; None when it cannot be read (the advisor then takes its middle
    value).
    """
    try:
        if state_refs.get("_hormones") is None:
            from titan_hcl.logic.hormonal_shm_reader import HormonalShmReader
            state_refs["_hormones"] = HormonalShmReader()          # the levels his drives are weighed with
        level = state_refs["_hormones"].get_hormone_levels().get("CURIOSITY")
        return None if level is None else {"CURIOSITY": {"level": float(level)}}
    except Exception as e:
        logger.warning("[OuterInterfaceWorker] his curiosity could not be read: %s", e)
        return None


def _tick_self_exploration(outer_interface, state_refs: dict, fires: Optional[list] = None) -> list:
    """Ask the advisor which of his fired drives he acts on now, with his GABA, CURIOSITY and chi of this moment. ->
    the acts to ask for. Without fires it is the periodic poll that keeps the statistics alive.
    """
    try:
        gaba = float(state_refs.get("_last_neuromod_gaba", 0.5))
        neuromods = {"GABA": {"level": gaba}}
        chi_state = state_refs.get("_chi_state") or {"circulation": 0.5, "total": 0.5}
        return outer_interface.tick_self_exploration(
            expression_fires=fires or [],
            neuromodulators=neuromods,
            chi=chi_state,
            hormonal_system=_curiosity(state_refs) if fires else None,
        )
    except Exception as e:
        logger.warning("[OuterInterfaceWorker] tick_self_exploration failed: %s", e)
        return []


def _save_dynamic_recipes_safely(outer_interface) -> None:
    """Periodic narrator.save_dynamic_recipes() (5 min default; data/word_recipes.json). Best-effort; failures log at
    WARNING (not debug — losing recipe persistence is a real availability concern over a long uptime).
    """
    narrator = getattr(outer_interface, "narrator", None)
    if narrator is None or not hasattr(narrator, "save_dynamic_recipes"):
        return
    try:
        narrator.save_dynamic_recipes()
        logger.debug(
            "[OuterInterfaceWorker] periodic save_dynamic_recipes() ok")
    except Exception as e:
        logger.warning(
            "[OuterInterfaceWorker] periodic save_dynamic_recipes() failed: %s",
            e)
