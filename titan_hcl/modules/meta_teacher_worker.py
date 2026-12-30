"""Meta-Teacher Worker — Guardian-managed module for philosophical critique of meta-reasoning chains."""
import asyncio
import json
import logging
import os
import sys
import threading
import time
from collections import deque
from queue import Empty
from typing import Optional
from titan_hcl.utils.silent_swallow import swallow_warn
from titan_hcl import bus
from titan_hcl.core.module_error_handler import with_error_envelope
from titan_hcl.errors import Severity as _phase11_sev

logger = logging.getLogger(__name__)

CRITIQUES_JSONL_FILENAME = "critiques.jsonl"
ADOPTION_JSON_FILENAME = "adoption_metrics.json"

# Maker INFO channel.
# Non-actionable notifications surface here; ProposalStore reserved for
# action-required items (contract bundles, config changes, etc).
MAKER_INFO_FILENAME = "maker_info_log.jsonl"
MAKER_INFO_RETENTION_DAYS = 30
DEFAULT_STILL_NEEDS_PUSH_INFO_CADENCE_S = 24 * 3600.0
# Archival run cadence — once daily at most.
ARCHIVAL_CHECK_CADENCE_S = 24 * 3600.0
# voice self-assessment LLM call timeout.
DEFAULT_VOICE_SELF_ASSESS_TIMEOUT_S = 30.0


def _send_msg(send_queue, msg_type, src, dst, payload, rid=None):
    """Thin wrapper matching other workers' _send_msg pattern."""
    try:
        send_queue.put_nowait({
            "type": msg_type, "src": src, "dst": dst,
            "ts": time.time(), "rid": rid, "payload": payload,
        })
    except Exception:
        from titan_hcl.bus import record_send_drop
        record_send_drop(src, dst, msg_type)


_last_hb_ts: float = 0.0


from titan_hcl.modules._heartbeat_grace import (
    boot_deadline_from_now, shm_heartbeat_allowed,
)
from titan_hcl.params import get_params

_WORKER_READY: bool = False
_BOOT_DEADLINE = None  # boot-grace deadline (monotonic); None=no grace


def _send_heartbeat(send_queue, name: str,
                    state_writer: Optional[object] = None) -> None:
    """Send MODULE_HEARTBEAT to Guardian (throttled to ≤1 per 3s)."""
    global _last_hb_ts
    now = time.time()
    if now - _last_hb_ts < 3.0:
        return
    _last_hb_ts = now
    try:
        import psutil
        rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        rss_mb = 0
    try:
        send_queue.put_nowait({
            "type": "MODULE_HEARTBEAT", "src": name, "dst": "guardian",
            "ts": now, "rid": None,
            "payload": {"rss_mb": round(rss_mb, 1)},
        })
    except Exception:
        pass
    if state_writer is not None and shm_heartbeat_allowed(_WORKER_READY, _BOOT_DEADLINE):
        try:
            state_writer.heartbeat()
        except Exception:  # noqa: BLE001 — never crash the heartbeat
            pass


def _load_adoption_state(data_dir: str, current_version: int) -> dict:
    """Restore adoption_metrics from disk. Returns {} if absent/invalid."""
    path = os.path.join(data_dir, "meta_teacher", ADOPTION_JSON_FILENAME)
    try:
        with open(path, "r") as f:
            d = json.load(f)
        if not isinstance(d, dict):
            return {}
        # Versioned format
        if "_prompt_version" in d:
            if int(d.get("_prompt_version", 0)) == current_version:
                raw = d.get("by_domain", {})
                if isinstance(raw, dict):
                    return {str(k): float(v) for k, v in raw.items()}
            else:
                logger.info(
                    "[MetaTeacher] adoption_metrics version mismatch "
                    "(saved=%s, current=%s) — resetting EMAs to empty",
                    d.get("_prompt_version"), current_version)
                return {}
        # Legacy flat format — only keep if current_version is 1
        if current_version == 1:
            return {str(k): float(v) for k, v in d.items()
                    if isinstance(v, (int, float))}
        logger.info(
            "[MetaTeacher] adoption_metrics legacy format found but "
            "current_version=%s — resetting EMAs to empty (v2 semantics "
            "are incomparable with v1 data)", current_version)
        return {}
    except Exception:
        return {}


def _save_adoption_state(
    data_dir: str, state: dict, current_version: int,
) -> None:
    """Persist adoption_metrics to disk (best-effort)."""
    dir_path = os.path.join(data_dir, "meta_teacher")
    try:
        os.makedirs(dir_path, exist_ok=True)
        payload = {
            "_prompt_version": int(current_version),
            "by_domain": {str(k): float(v) for k, v in state.items()},
        }
        with open(os.path.join(dir_path, ADOPTION_JSON_FILENAME), "w") as f:
            json.dump(payload, f)
    except Exception as e:
        swallow_warn('[MetaTeacher] adoption save failed', e,
                     key="modules.meta_teacher_worker.adoption_save_failed", throttle=100)


COUNTERS_JSON_FILENAME = "teacher_counters.json"


def _load_teacher_counters(data_dir: str) -> dict:
    """Restore cumulative MetaTeacher counters (total_critiques/total_observed)."""
    path = os.path.join(data_dir, "meta_teacher", COUNTERS_JSON_FILENAME)
    try:
        with open(path, "r") as f:
            d = json.load(f)
        if isinstance(d, dict):
            return {
                "total_critiques": int(d.get("total_critiques", 0)),
                "total_observed": int(d.get("total_observed", 0)),
            }
    except Exception:
        pass
    return {"total_critiques": 0, "total_observed": 0}


def _save_teacher_counters(data_dir: str, total_critiques: int,
                           total_observed: int) -> None:
    """Persist cumulative MetaTeacher counters (best-effort, atomic)."""
    dir_path = os.path.join(data_dir, "meta_teacher")
    try:
        os.makedirs(dir_path, exist_ok=True)
        tmp = os.path.join(dir_path, COUNTERS_JSON_FILENAME + ".tmp")
        with open(tmp, "w") as f:
            json.dump({"total_critiques": int(total_critiques),
                       "total_observed": int(total_observed)}, f)
        os.replace(tmp, os.path.join(dir_path, COUNTERS_JSON_FILENAME))
    except Exception as e:
        swallow_warn('[MetaTeacher] counters save failed', e,
                     key="modules.meta_teacher_worker.counters_save_failed", throttle=100)


def _append_maker_info_jsonl(data_dir: str, entry: dict) -> None:
    """Append one INFO row to data/meta_teacher/maker_info_log.jsonl."""
    dir_path = os.path.join(data_dir, "meta_teacher")
    try:
        os.makedirs(dir_path, exist_ok=True)
        date_tag = time.strftime("%Y%m%d", time.gmtime())
        path = os.path.join(
            dir_path, f"{MAKER_INFO_FILENAME.split('.')[0]}.{date_tag}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        cutoff_ts = time.time() - (MAKER_INFO_RETENTION_DAYS * 86400)
        for fname in os.listdir(dir_path):
            prefix = MAKER_INFO_FILENAME.split(".")[0] + "."
            if not fname.startswith(prefix) or not fname.endswith(".jsonl"):
                continue
            fpath = os.path.join(dir_path, fname)
            try:
                if os.path.getmtime(fpath) < cutoff_ts:
                    os.remove(fpath)
            except Exception:
                pass
    except Exception as e:
        logger.debug("[MetaTeacher] maker info jsonl append failed: %s", e)


def _append_critique_jsonl(data_dir: str, entry: dict, retention_days: int) -> None:
    """Append one critique entry. Rotation handled via daily files."""
    dir_path = os.path.join(data_dir, "meta_teacher")
    try:
        os.makedirs(dir_path, exist_ok=True)
        date_tag = time.strftime("%Y%m%d", time.gmtime())
        path = os.path.join(dir_path, f"critiques.{date_tag}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        # Prune old files
        cutoff_ts = time.time() - (retention_days * 86400)
        for fname in os.listdir(dir_path):
            if not fname.startswith("critiques.") or not fname.endswith(".jsonl"):
                continue
            fpath = os.path.join(dir_path, fname)
            try:
                if os.path.getmtime(fpath) < cutoff_ts:
                    os.remove(fpath)
            except Exception:
                pass
    except Exception as e:
        logger.debug("[MetaTeacher] critique jsonl append failed: %s", e)


def _load_meta_teacher_llm_ctx(full_config: dict):
    """Returns (api_base, internal_key, model) — model via `get_model_for_task("meta_teacher")` retained for parity
    with the old _load_ollama_client return shape. (None, None, None) when no internal_key configured.
    """
    try:
        from titan_hcl.inference import get_model_for_task
        api_cfg = get_params("api") or {}
        internal_key = api_cfg.get("internal_key", "") or ""
        if not internal_key:
            try:
                _canon_api = get_params("api") or {}
                internal_key = _canon_api.get("internal_key", "") or ""
                if internal_key:
                    api_cfg = _canon_api
            except Exception as _ck_err:
                logger.warning(
                    "[MetaTeacher] canonical config load failed: %s", _ck_err)
        if not internal_key:
            logger.warning(
                "[MetaTeacher] No api.internal_key — LLM calls will noop")
            return None, None, None
        api_port = int(api_cfg.get("port", 7777))
        api_base = f"http://127.0.0.1:{api_port}"
        model = get_model_for_task("meta_teacher")
        return api_base, internal_key, model
    except Exception as e:
        logger.error("[MetaTeacher] LLM context init failed: %s", e)
        return None, None, None


async def _call_llm(api_base, internal_key, model, system_prompt, user_prompt, timeout_s):
    """Invoke /v4/llm-distill. Returns text response or empty string on failure."""
    if not internal_key:
        return ""
    try:
        from titan_hcl.logic.llm_distill_client import distill_via_http_async
        return await distill_via_http_async(
            text=user_prompt,
            instruction=system_prompt,
            api_base=api_base,
            internal_key=internal_key,
            model=model,
            max_tokens=300,
            temperature=0.3,
            consumer="meta_teacher",
            timeout_s=timeout_s,
        )
    except Exception as e:
        logger.debug("[MetaTeacher] LLM call failed: %s", e)
        return ""


@with_error_envelope(module_name="meta_teacher", subsystem="entry", severity=_phase11_sev.FATAL)
def meta_teacher_worker_main(recv_queue, send_queue, name: str, config: dict) -> None:
    """Main loop for the Meta-Teacher module process."""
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
            module_name=name,
            layer="L2",
            boot_priority=BootPriority.OPTIONAL_POST_BOOT,
        )
        _state_writer.write_state("starting")
    except Exception as _sw_err:  # noqa: BLE001
        logger.warning(
            "[MetaTeacher] Phase 11 ModuleStateWriter init failed: %s",
            _sw_err)

    from titan_hcl.logic.meta_teacher import MetaTeacher, build_system_prompt
    from titan_hcl.logic.meta_teacher_prompts import (
        build_user_prompt, SYSTEM_PROMPT_VERSION,
    )
    # two-tier memory (hot deque + cold per-topic_key journal).
    from titan_hcl.logic.meta_teacher_memory import (
        TeacherMemory, canonical_topic_key,
    )
    # autonomous voice-tuning state.
    from titan_hcl.logic.meta_teacher_voice import TeacherVoice
    # cross-Titan peer exchange client.
    from titan_hcl.logic.meta_teacher_peer import PeerExchangeClient

    data_dir = config.get("data_dir", "./data")
    logger.info(
        "[MetaTeacher] Initializing (data_dir=%s, enabled=%s, sample=%s, "
        "prompt_version=%s, memory=%s)",
        data_dir, config.get("enabled"), config.get("sample_mode"),
        SYSTEM_PROMPT_VERSION,
        bool(config.get("teaching_memory_enabled", False)))

    teacher = MetaTeacher(config)
    # Restore adoption EMAs from disk — version-aware: v1→v2→v3 bump resets.
    teacher.adoption_ema_by_domain.update(
        _load_adoption_state(data_dir, SYSTEM_PROMPT_VERSION))
    # AUDIT fix: restore cumulative counters so the IQL ramp
    # curriculum + voice self-assess gate resume where they left off rather than
    # restarting at phase 0 on every respawn.
    _tc = _load_teacher_counters(data_dir)
    teacher.total_critiques = _tc["total_critiques"]
    teacher.total_observed = _tc["total_observed"]
    try:
        _bootstrap_n = teacher.bootstrap_24h_window(data_dir)
        if _bootstrap_n > 0:
            logger.info(
                "[MetaTeacher] 24h window bootstrapped: %d critiques loaded from disk", _bootstrap_n)
    except Exception as _bs_err:
        logger.warning(
            "[MetaTeacher] bootstrap_24h_window failed (continuing with "
            "empty window): %s", _bs_err)

    # TeacherMemory — hot/cold tiers. load() lazily reads journal.
    teacher_memory = TeacherMemory(config, data_dir=data_dir)
    if teacher_memory.enabled:
        try:
            teacher_memory.load()
        except Exception as _tm_err:
            logger.warning(
                "[MetaTeacher] TeacherMemory load failed (continuing disabled): %s",
                _tm_err)

    # TeacherVoice — voice_state.json + signed journal. Always
    # constructed (snapshot endpoint reads even when disabled), but the
    # self-assess loop only runs when voice_tuning_enabled.
    teacher_voice = TeacherVoice(config, data_dir=data_dir)
    try:
        teacher_voice.load()
    except Exception as _tv_err:
        logger.warning(
            "[MetaTeacher] TeacherVoice load failed (continuing default): %s",
            _tv_err)

    # PeerExchangeClient — cross-Titan teaching exchange. HTTP
    # transport (DivineBus is in-process only). Always constructed; outbound
    # queries gated behind peer_exchange_enabled.
    titan_id = str(config.get("titan_id") or os.environ.get(
        "TITAN_ID") or "t1").lower()
    peer_endpoints_cfg = config.get("peers", {}) or {}
    peer_client = PeerExchangeClient(
        config, data_dir=data_dir,
        my_titan_id=titan_id, peer_endpoints=peer_endpoints_cfg)
    try:
        peer_client.load()
    except Exception as _pe_err:
        logger.warning(
            "[MetaTeacher] PeerExchangeClient load failed (continuing default): %s",
            _pe_err)

    binding_store = None
    try:
        from titan_hcl.logic.reasoning_binding import ReasoningBindingStore
        binding_store = ReasoningBindingStore(
            db_path=os.path.join(data_dir, "meta_teacher", "reasoning_bindings.db"))
        logger.info(
            "[MetaTeacher] ReasoningBindingStore ready (Phase G — %d bindings)",
            binding_store.count())
    except Exception as _rb_err:
        logger.warning(
            "[MetaTeacher] ReasoningBindingStore init failed (Phase G disabled): %s",
            _rb_err)
        binding_store = None

    inference_cfg = get_params("inference") or {}
    llm_api_base, llm_internal_key, llm_model = _load_meta_teacher_llm_ctx(config)
    system_prompt = build_system_prompt()

    pending_suggestions: dict[str, deque] = {}
    retention_days = int(config.get("critique_log_retention_days", 7))
    _save_interval_s = 60.0
    _last_save_ts = time.time()

    # still_needs_push INFO cadence state.
    info_cadence_s = float(config.get(
        "still_needs_push_info_cadence_seconds",
        DEFAULT_STILL_NEEDS_PUSH_INFO_CADENCE_S))
    last_info_ts: float = 0.0
    last_info_hash: str = ""
    last_archival_ts: float = 0.0

    # ── — meta_teacher_state.bin publisher ──
    # single-writer; consumed by api_subprocess StateAccessor.meta_teacher
    # (replaces meta_teacher.stats bus-cache per Preamble).
    meta_teacher_state_publisher = None
    try:
        from titan_hcl.logic.meta_teacher_state_publisher import (
            MetaTeacherStatePublisher,
        )
        meta_teacher_state_publisher = MetaTeacherStatePublisher(
            titan_id=titan_id)
        meta_teacher_state_publisher.publish(teacher, memory=teacher_memory)
        logger.info(
            "[MetaTeacher] meta_teacher_state publisher attached")
    except Exception as _err:
        logger.warning(
            "[MetaTeacher] meta_teacher_state publisher init failed: %s — "
            "api_subprocess will read cold-boot stubs from meta_teacher_state",
            _err)

    # ── Background heartbeat thread ──────────────────────────────────
    _hb_stop = threading.Event()

    def _heartbeat_loop():
        while not _hb_stop.is_set():
            _send_heartbeat(send_queue, name, state_writer=_state_writer)
            if meta_teacher_state_publisher is not None:
                try:
                    meta_teacher_state_publisher.publish(
                        teacher, memory=teacher_memory)
                except Exception:
                    pass
            _hb_stop.wait(30.0)

    hb_thread = threading.Thread(
        target=_heartbeat_loop, daemon=True, name="meta-teacher-heartbeat")
    hb_thread.start()

    # Single-threaded asyncio runner for LLM calls
    async def _critique_chain(payload: dict) -> tuple:
        """Returns (critique_dict|None, raw_response)."""
        if not llm_internal_key or llm_model is None:
            return None, ""
        try:
            user_prompt = build_user_prompt(payload)
        except Exception as e:
            logger.warning("[MetaTeacher] build_user_prompt failed: %s", e)
            return None, ""
        raw = await _call_llm(
            llm_api_base, llm_internal_key, llm_model,
            system_prompt, user_prompt,
            float(config.get("llm_timeout_s", 30.0)))
        # v2: pass used_primitives so parse_critique can defensively strip
        # any LLM suggestion that violates the "NOT USED only" rule.
        return teacher.parse_critique(
            raw, used_primitives=payload.get("primitives_used", []),
        ), raw

    def _maybe_emit_info(now: float) -> None:
        """Emit still_needs_push INFO to Maker when: 1. teaching memory is enabled, AND 2. ≥ info_cadence_s since last
        emission, AND 3. still_needs_push list hash has changed since last emission.
        """
        nonlocal last_info_ts, last_info_hash
        if not teacher_memory.enabled:
            return
        if (now - last_info_ts) < info_cadence_s:
            return
        try:
            cur_hash = teacher_memory.still_needs_push_hash()
        except Exception as e:
            logger.debug("[MetaTeacher] still_needs_push_hash failed: %s", e)
            return
        if cur_hash == last_info_hash:
            # Cadence elapsed but list unchanged — bump timestamp to spread
            # next check without emitting noise.
            last_info_ts = now
            return
        try:
            topics = teacher_memory.still_needs_push_list(limit=10)
        except Exception as e:
            logger.debug("[MetaTeacher] still_needs_push_list failed: %s", e)
            return
        info_entry = {
            "ts": now,
            "kind": "still_needs_push",
            "hash": cur_hash,
            "topics": topics,
            "prompt_version": SYSTEM_PROMPT_VERSION,
        }
        _append_maker_info_jsonl(data_dir, info_entry)
        last_info_ts = now
        last_info_hash = cur_hash
        logger.info(
            "[MetaTeacher] Emitted still_needs_push INFO (%d stuck topics, "
            "hash=%s)", len(topics), cur_hash)

    def _maybe_archive(now: float) -> None:
        """Run cold-tier archive sweep at most once per day."""
        nonlocal last_archival_ts
        if not teacher_memory.enabled:
            return
        if (now - last_archival_ts) < ARCHIVAL_CHECK_CADENCE_S:
            return
        last_archival_ts = now
        try:
            archived = teacher_memory.archive_inactive(now=now)
            if archived:
                logger.info(
                    "[MetaTeacher] Archived %d inactive topics (daily sweep)",
                    archived)
        except Exception as e:
            logger.debug("[MetaTeacher] archive_inactive failed: %s", e)

    # ──: voice self-assess helpers ───────────────────────────
    def _gather_voice_stats() -> dict:
        """Assemble adoption / quality / suggestion-frequency stats for the voice self-assessment LLM call."""
        adop = dict(teacher.adoption_ema_by_domain)
        # Quality delta by domain — average of recent cold-tier rows' deltas
        qd_by_domain: dict[str, list[float]] = {}
        try:
            if teacher_memory.enabled:
                for tk, cold in teacher_memory._cold.items():   # noqa: SLF001
                    crits = cold.get("quality_trajectory") or []
                    if not crits:
                        continue
                    # Use last-row's domain hint if present (cold doesn't
                    # store domain directly; infer from latest hot entry).
                    dom = "general"
                    qd_by_domain.setdefault(dom, []).append(
                        float(cold.get("quality_delta", 0.0)))
        except Exception as _e:
            logger.debug("[MetaTeacher] voice stats cold scan failed: %s", _e)
        qd_avg = {
            k: round(sum(v) / max(1, len(v)), 4)
            for k, v in qd_by_domain.items()}
        snp_topics: list[dict] = []
        snp_count = 0
        try:
            if teacher_memory.enabled:
                snp_topics = teacher_memory.still_needs_push_list(limit=5)
                snp_count = teacher_memory.snapshot().get(
                    "still_needs_push_count", 0)
        except Exception as _e:
            logger.debug("[MetaTeacher] voice stats SNP fetch failed: %s", _e)
        # Primitive suggestion frequency over recent critiques
        sug_freq: dict[str, int] = {}
        try:
            for c in list(teacher.recent_critiques)[-200:]:
                for p in (c.get("suggested_primitives") or []):
                    sug_freq[str(p)] = sug_freq.get(str(p), 0) + 1
        except Exception as _e:
            logger.debug("[MetaTeacher] voice stats freq scan failed: %s", _e)
        return {
            "adoption_by_domain": {k: round(float(v), 3)
                                    for k, v in adop.items()},
            "quality_delta_by_domain": qd_avg,
            "still_needs_push_count": snp_count,
            "still_needs_push_topics": [
                {"topic_key": t.get("topic_key"),
                 "n": int(t.get("critique_count", 0))} for t in snp_topics],
            "primitive_suggestion_freq": sug_freq,
            "current_biases": dict(
                teacher_voice.snapshot().get("domain_biases", {})),
        }

    async def _self_assess_voice() -> tuple:
        """Async LLM call for voice self-assessment. Returns (update|None, raw)."""
        if not llm_internal_key or llm_model is None:
            return None, ""
        stats = _gather_voice_stats()
        try:
            user_prompt = teacher_voice.build_self_assess_prompt(stats)
        except Exception as e:
            logger.warning("[MetaTeacher] build_self_assess_prompt failed: %s", e)
            return None, ""
        raw = await _call_llm(
            llm_api_base, llm_internal_key, llm_model,
            system_prompt, user_prompt,
            float(config.get(
                "voice_self_assess_timeout_s",
                DEFAULT_VOICE_SELF_ASSESS_TIMEOUT_S)))
        return teacher_voice.parse_self_assess_response(raw), raw

    def _maybe_run_voice_self_assess() -> None:
        """Run voice self-assess + apply + Maker INFO if rate-limit elapsed."""
        if not teacher_voice.enabled:
            return
        if not teacher_voice.should_self_assess(teacher.total_observed):
            return
        try:
            update, raw = asyncio.run(_self_assess_voice())
        except Exception as e:
            logger.warning("[MetaTeacher] self_assess_voice failed: %s", e)
            return
        if update is None:
            logger.debug(
                "[MetaTeacher] voice self-assess returned no update (raw=%d chars)",
                len(raw or ""))
            return
        applied, reason = teacher_voice.apply_voice_update(update)
        if not applied:
            logger.info(
                "[MetaTeacher] voice update REJECTED: %s (reasoning=%r)",
                reason, str(update.get("reasoning") or "")[:80])
            return
        # Apply succeeded — emit Maker INFO + log.
        now = time.time()
        if teacher_voice.maker_info_due(now):
            info_entry = {
                "ts": now,
                "kind": "voice_change",
                "applied_count": teacher_voice.snapshot().get(
                    "applied_count", 0),
                "reasoning": str(update.get("reasoning") or "")[:200],
                "diff": {
                    "domain_bias": update.get("domain_bias"),
                    "style_hint": update.get("style_hint"),
                    "topic_suppression": update.get("topic_suppression"),
                },
                "after_hash": teacher_voice.snapshot().get(
                    "current_state_hash"),
                "prompt_version": SYSTEM_PROMPT_VERSION,
            }
            _append_maker_info_jsonl(data_dir, info_entry)
            teacher_voice.mark_maker_info_emitted(now)
        logger.info(
            "[MetaTeacher] voice update APPLIED (applied_count=%d, reasoning=%r)",
            teacher_voice.snapshot().get("applied_count", 0),
            str(update.get("reasoning") or "")[:80])

    # ── — slot transition: starting → booted ──
    # (legacy boot-signal bus emit deleted per / no-shim policy)
    _WORKER_READY = True
    if _state_writer is not None:
        try:
            _state_writer.write_state("booted")
        except Exception as _swb_err:  # noqa: BLE001
            logger.warning(
                "[MetaTeacher] Phase 11 write_state(booted) failed: %s",
                _swb_err)
    logger.info(
        "[MetaTeacher] Ready — subscribed on META_CHAIN_COMPLETE "
        "(Phase 11 SHM slot=booted; awaiting MODULE_PROBE_REQUEST)")

    # ── Main loop ────────────────────────────────────────────────────
    # ── Microkernel — readiness/hibernate reporter ──
    from titan_hcl.core.readiness_reporter import trivial_reporter
    def _b1_save_state():
        return []
    _b1_reporter = trivial_reporter(
        worker_name=name, layer="L2", send_queue=send_queue,
        save_state_cb=_b1_save_state,
    )

    # Whatever ends this process, the common wrapper runs this (core/worker_shutdown.py); the shutdown message only leaves.
    from titan_hcl.core.worker_shutdown import register_shutdown_save
    register_shutdown_save(name, lambda: (
        _save_adoption_state(data_dir, dict(teacher.adoption_ema_by_domain), SYSTEM_PROMPT_VERSION),
        _save_teacher_counters(data_dir, teacher.total_critiques, teacher.total_observed)))

    while True:
        _send_heartbeat(send_queue, name, state_writer=_state_writer)

        # Periodic persistence + /C/D housekeeping (info + archive
        # voice self-assess + peer query log rotation).
        now = time.time()
        if now - _last_save_ts >= _save_interval_s:
            _save_adoption_state(
                data_dir, dict(teacher.adoption_ema_by_domain),
                SYSTEM_PROMPT_VERSION)
            _save_teacher_counters(
                data_dir, teacher.total_critiques, teacher.total_observed)
            _maybe_emit_info(now)
            _maybe_archive(now)
            # run voice self-assessment if eval_interval elapsed
            # the rate-limit budget is full. Cheap when disabled (no-op).
            try:
                _maybe_run_voice_self_assess()
            except Exception as _ve:
                logger.debug(
                    "[MetaTeacher] voice self-assess tick failed: %s", _ve)
            # rotate peer_query_log retention.
            try:
                if peer_client.enabled:
                    peer_client.prune_old_logs(now=now)
            except Exception as _pe:
                logger.debug(
                    "[MetaTeacher] peer_client.prune_old_logs failed: %s", _pe)
            _last_save_ts = now

        try:
            msg = recv_queue.get(timeout=5.0)
        except Empty:
            continue

        msg_type = msg.get("type", "")
        payload = msg.get("payload", {}) or {}

        # ── — MODULE_PROBE_REQUEST handler ──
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
                    "[MetaTeacher] MODULE_PROBE_REQUEST handler failed: %s",
                    _probe_err)
            continue

        # ── Microkernel — shadow swap dispatch ────
        if _b1_reporter.handles(msg_type):
            _b1_reporter.handle(msg)
            if _b1_reporter.should_exit():
                break
            continue

        # ── Microkernel — supervision-transfer dispatch ──
        from titan_hcl.core import worker_swap_handler as _swap
        if _swap.maybe_dispatch_swap_msg(msg):
            continue

        if msg_type == bus.MODULE_SHUTDOWN:
            logger.info("[MetaTeacher] MODULE_SHUTDOWN — exiting")
            _hb_stop.set()
            return

        if msg_type == bus.QUERY:
            qtype = payload.get("query_type", "")
            rid = msg.get("rid")
            if qtype == "get_meta_teacher_status":
                _send_msg(
                    send_queue, bus.QUERY_RESPONSE, name,
                    msg.get("src", ""), teacher.telemetry(), rid=rid)
            elif qtype == "get_meta_teacher_critiques":
                limit = int(payload.get("limit", 50))
                _send_msg(
                    send_queue, bus.QUERY_RESPONSE, name,
                    msg.get("src", ""),
                    {"critiques": list(teacher.recent_critiques)[-limit:]},
                    rid=rid)
            continue

        if msg_type != bus.META_CHAIN_COMPLETE:
            continue

        teacher.total_observed += 1

        if binding_store is not None:
            _bo = payload.get("binding_outcome") or {}
            _bid = int(_bo.get("binding_id", -1))
            if _bid >= 0:
                try:
                    if _bo.get("produced"):
                        binding_store.record_produced(_bid)
                    elif _bo.get("recognized"):
                        binding_store.record_recognized(_bid)
                except Exception as _bo_err:
                    logger.debug(
                        "[MetaTeacher] binding outcome apply failed: %s", _bo_err)

        # outer_summary / step_arguments may ride in the payload.
        outer_summary = payload.get("outer_summary")

        try:
            domain = str(payload.get("domain", "general"))
            dq = pending_suggestions.get(domain)
            if dq:
                sug = dq.popleft()  # match oldest pending first
                suggested = set(sug.get("suggested_primitives") or [])
                actual = set(payload.get("primitives_used", []))
                if suggested:
                    adopted = bool(suggested & actual)
                    teacher.update_adoption(domain, adopted)
                    logger.info(
                        "[MetaTeacher] adoption: chain %s domain=%s applied=%s "
                        "(suggested=%d ∩ actual=%d) → adoption_ema=%.2f",
                        payload.get("chain_id", "?"), domain,
                        "YES" if adopted else "NO",
                        len(suggested), len(actual),
                        teacher.adoption_ema_by_domain.get(domain, 0.0))
                    # feed adoption back to memory cold tier.
                    prior_topic_key = sug.get("topic_key")
                    if teacher_memory.enabled and prior_topic_key:
                        try:
                            teacher_memory.record_adoption(
                                prior_topic_key, adopted,
                                suggested_primitives=list(
                                    sug.get("suggested_primitives") or []),
                            )
                        except Exception as _tm_err:
                            logger.debug(
                                "[MetaTeacher] memory.record_adoption failed: %s",
                                _tm_err)
                    try:
                        if sug.get("peer_query_used"):
                            quality_delta = 0.0 if adopted else -0.05
                            peer_client.record_outcome(
                                chain_id=int(sug.get("chain_id", -1)),
                                domain=domain,
                                adopted=adopted,
                                quality_delta=quality_delta,
                            )
                    except Exception as _pq_err:
                        logger.debug(
                            "[MetaTeacher] peer.record_outcome failed: %s",
                            _pq_err)
                # else: empty suggestion → skip EMA update entirely
        except Exception as _ad_err:
            logger.debug("[MetaTeacher] adoption update error: %s", _ad_err)

        # Sampling gate
        sample_ok, reason = teacher.should_sample(payload)
        logger.info(
            "[MetaTeacher] sample chain=%s domain=%s mode=%s reason=%s",
            payload.get("chain_id", "?"),
            payload.get("domain", "general"),
            "ACCEPT" if sample_ok else "SKIP", reason)
        if not sample_ok:
            continue

        # retrieve similar prior critiques BEFORE calling LLM so the
        # teacher can see patterns. topic_key derived once; reused when the
        # critique is absorbed post-LLM + when pending suggestion is recorded.
        topic_key: Optional[str] = None
        memory_hits: list = []
        retrieved_ids: list = []
        if teacher_memory.enabled:
            try:
                topic_key = canonical_topic_key(
                    outer_summary,
                    primitives_used=payload.get("primitives_used"),
                    domain=payload.get("domain", ""),
                )
                memory_hits = teacher_memory.retrieve_similar(
                    topic_key, outer_summary)
                retrieved_ids = [h["topic_key"] for h in memory_hits]
                if memory_hits:
                    # prompt-builder reads from payload["_memory_hits"]
                    payload = dict(payload)
                    payload["_memory_hits"] = memory_hits
            except Exception as _rt_err:
                logger.debug(
                    "[MetaTeacher] memory.retrieve_similar failed: %s",
                    _rt_err)
        # Even when teaching memory is disabled, derive topic_key for Phase
        # C voice composition + peer trigger gating below.
        if topic_key is None:
            try:
                topic_key = canonical_topic_key(
                    outer_summary,
                    primitives_used=payload.get("primitives_used"),
                    domain=payload.get("domain", ""),
                )
            except Exception:
                topic_key = None

        # compose voice section for the LLM prompt (per-domain
        # biases + style hints + topic suppressions). Empty string when
        # voice is disabled or no relevant entries exist.
        try:
            voice_section = teacher_voice.compose_user_prompt_section(
                str(payload.get("domain", "general")), topic_key=topic_key)
            if voice_section:
                payload = dict(payload)
                payload["_voice_section"] = voice_section
        except Exception as _vs_err:
            logger.debug(
                "[MetaTeacher] voice.compose_user_prompt_section failed: %s",
                _vs_err)

        try:
            if peer_client.enabled and topic_key:
                peer_obs = peer_client.format_recent_observation_for_topic(
                    topic_key)
                if peer_obs:
                    payload = dict(payload)
                    payload["_peer_observation"] = peer_obs
        except Exception as _po_err:
            logger.debug(
                "[MetaTeacher] peer.format_recent_observation_for_topic failed: %s",
                _po_err)

        # LLM call (async)
        try:
            critique, raw = asyncio.run(_critique_chain(payload))
        except Exception as e:
            logger.warning("[MetaTeacher] async critique failed: %s", e)
            critique, raw = None, ""

        teacher._record_sample(payload)

        fb_payload = teacher.build_feedback_payload(
            payload, critique, retrieved_context_ids=retrieved_ids or None)
        gr_payloads = teacher.build_grounding_payloads(payload, critique)

        _sug_count = len(fb_payload.get("suggested_primitives") or [])
        logger.info(
            "[MetaTeacher] critique chain=%s domain=%s score=%.2f reward_w=%.2f "
            "primitives_suggested=%d llm_ok=%s",
            payload.get("chain_id", "?"),
            payload.get("domain", "general"),
            float(fb_payload.get("quality_score", 0.0) or 0.0),
            float(fb_payload.get("reward_bonus", 0.0) or 0.0),
            _sug_count, bool(fb_payload.get("llm_ok", False)))

        if binding_store is not None:
            try:
                from titan_hcl.logic.reasoning_binding import BINDING_PRIMITIVES
                _ctx_sig = payload.get("context_signature")
                _suggested = fb_payload.get("suggested_primitives") or []
                if _ctx_sig and _suggested:
                    _rec_prim = str(_suggested[0]).split(".", 1)[0].upper()
                    if _rec_prim in BINDING_PRIMITIVES:
                        _principles = fb_payload.get("principles_invoked") or []
                        _cats = fb_payload.get("critique_categories") or []
                        _label = str(
                            (_principles[0] if _principles else
                             (_cats[0] if _cats else "teacher_recommendation")))[:64]
                        _sub = str(_suggested[0]).split(".", 1)[1] if "." in str(
                            _suggested[0]) else ""
                        _mid = binding_store.mint_or_refine(
                            _ctx_sig, _rec_prim, recommended_sub_action=_sub,
                            principle_label=_label)
                        logger.info(
                            "[MetaTeacher] binding mint/refine id=%s prim=%s "
                            "label=%s domain=%s (n_bindings=%d)",
                            _mid, _rec_prim, _label,
                            payload.get("domain", "general"), binding_store.count())
            except Exception as _mint_err:
                logger.debug(
                    "[MetaTeacher] binding mint failed: %s", _mint_err)

        entry = {
            "ts": time.time(),
            "chain_id": int(payload.get("chain_id", 0)),
            "domain": str(payload.get("domain", "general")),
            "quality_score": fb_payload["quality_score"],
            "critique_categories": fb_payload["critique_categories"],
            "critique_text": fb_payload["critique_text"],
            "suggested_primitives": fb_payload["suggested_primitives"] or [],
            "confidence": fb_payload["confidence"],
            "reward_bonus": fb_payload["reward_bonus"],
            "principles_invoked": fb_payload["principles_invoked"],
            "llm_ok": fb_payload["llm_ok"],
            "sample_reason": reason,
            "context_summary": payload.get("context_summary") or {},
            "prompt_version": SYSTEM_PROMPT_VERSION,
        }
        if retrieved_ids:
            entry["retrieved_context_ids"] = list(retrieved_ids)
        if topic_key:
            entry["topic_key"] = topic_key
        teacher.record_critique_entry(entry)
        _append_critique_jsonl(data_dir, entry, retention_days)

        # absorb the critique into teaching memory. Happens BEFORE
        # feedback emit so memory cold-tier update is on-disk before any
        # observer can read the critique entry.
        if teacher_memory.enabled and topic_key:
            try:
                teacher_memory.add_critique(entry, outer_summary)
            except Exception as _tm_err:
                logger.debug(
                    "[MetaTeacher] memory.add_critique failed: %s", _tm_err)

        try:
            teacher_voice.notify_critique()
        except Exception as _vc_err:
            logger.debug(
                "[MetaTeacher] voice.notify_critique failed: %s", _vc_err)

        if (peer_client.enabled and topic_key
                and teacher_memory.enabled):
            try:
                cold_entry = teacher_memory._cold.get(topic_key, {})  # noqa: SLF001
                if cold_entry.get("still_needs_push"):
                    asyncio.run(
                        peer_client.maybe_issue_query(
                            topic_key=topic_key,
                            domain=str(payload.get("domain", "general")),
                            cold_entry=cold_entry,
                            chain_id=int(payload.get("chain_id", 0)),
                        )
                    )
            except Exception as _peq_err:
                logger.debug(
                    "[MetaTeacher] peer.maybe_issue_query failed: %s", _peq_err)

        # Publish META_TEACHER_FEEDBACK (dst="spirit" — routed to chain_iql)
        _send_msg(
            send_queue, bus.META_TEACHER_FEEDBACK, name, "cognitive_worker", fb_payload)

        # Publish per-primitive META_TEACHER_GROUNDING (dst="spirit" —
        # spirit_worker routes to meta_cgn.handle_teacher_grounding)
        for gp in gr_payloads:
            _send_msg(
                send_queue, bus.META_TEACHER_GROUNDING, name, "cognitive_worker", gp)

        if fb_payload.get("suggested_primitives"):
            try:
                domain = str(payload.get("domain", "general"))
                peer_used = False
                try:
                    peer_used = bool(
                        peer_client.consume_peer_query_marker_for_chain(
                            int(payload.get("chain_id", 0))))
                except Exception:
                    peer_used = False
                pending_suggestions.setdefault(domain, deque(maxlen=20)).append({
                    "chain_id": int(payload.get("chain_id", 0)),
                    "topic_key": topic_key,
                    "suggested_primitives": list(fb_payload["suggested_primitives"]),
                    "peer_query_used": bool(peer_used),
                    "ts": time.time(),
                })
            except Exception:
                pass
