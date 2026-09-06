"""
meta_reasoning_state_publisher — MetaReasoningStatePublisher writes
meta_reasoning_state.bin SHM slot.

Producer for meta_reasoning_state slot per SPEC §7.1 (D-SPEC-71 v1.10.0).
G21 single-writer contract: only cognitive_worker publishes here.
"""
from __future__ import annotations

import time
from typing import Any

from titan_hcl.logic.base_state_publisher import BaseStatePublisher
from titan_hcl.logic.meta_reasoning_state_specs import (
    META_REASONING_STATE_SLOT,
    META_REASONING_STATE_SPEC,
)
from titan_hcl._phase_c_constants import META_REASONING_STATE_SCHEMA_VERSION


class MetaReasoningStatePublisher(BaseStatePublisher):
    slot_name = META_REASONING_STATE_SLOT
    slot_spec = META_REASONING_STATE_SPEC

    def _compute_payload(self, meta_engine: Any, nns: Any = None,
                         pi_monitor: Any = None,
                         neuromod_stats: Any = None) -> dict[str, Any]:
        if meta_engine is None:
            return self._stub()
        try:
            audit = meta_engine.get_audit_stats() if hasattr(
                meta_engine, "get_audit_stats") else {}
        except Exception:
            audit = {}
        # ── Additive: identity / lifetime telemetry the dashboard needs ──
        # `get_audit_stats()` doesn't carry the in-process accumulators
        # (`_total_eurekas`, `_total_meta_steps`, `_total_wisdom_saved`);
        # read them directly from the engine instance. The NS instance is
        # passed in by cognitive_worker so we can co-publish neural_maturity
        # (Hormonal._maturity) alongside meta_reasoning telemetry — both live
        # in cognitive_worker so this is the natural co-located surface for
        # the dashboard /status.lifetime composer + SovereigntyGauge bar.
        total_eurekas = int(getattr(meta_engine, "_total_eurekas", 0) or 0)
        total_meta_steps = int(getattr(meta_engine, "_total_meta_steps", 0) or 0)
        total_wisdom_saved = int(
            getattr(meta_engine, "_total_wisdom_saved", 0) or 0)
        neural_maturity = 0.0
        try:
            if nns is not None:
                horm = getattr(nns, "_hormonal", None)
                if horm is not None:
                    neural_maturity = float(getattr(horm, "maturity", 0.0) or 0.0)
        except Exception:
            pass
        # Rich π-heartbeat stats from the pi_monitor instance (PiHeartbeat
        # cluster detector — clusters/streaks/dev_age/heartbeat_ratio). Bounded
        # to scalar + small-list fields (recent_cluster_sizes ≤ 10 ints).
        _pi_stats: dict[str, Any] = {}
        try:
            if pi_monitor is not None and hasattr(pi_monitor, "get_stats"):
                _raw_pi = pi_monitor.get_stats() or {}
                if isinstance(_raw_pi, dict):
                    _pi_stats = {
                        k: v for k, v in _raw_pi.items()
                        if isinstance(v, (int, float, bool))
                        or (isinstance(v, list) and len(v) <= 12
                            and all(isinstance(x, (int, float)) for x in v))
                    }
        except Exception:
            pass
        monoc = audit.get("monoculture", {}) or {}
        if not isinstance(monoc, dict):
            monoc = {}
        prim_counts = monoc.get("primitive_counts_500", {}) or {}
        if not isinstance(prim_counts, dict):
            prim_counts = {}
        # Per-primitive distribution as shares (sum=1) over last 500 actions.
        total_a = sum(v for v in prim_counts.values()
                      if isinstance(v, (int, float))) or 1
        prim_dist = {
            str(k): round(float(v) / float(total_a), 4)
            for k, v in prim_counts.items()
            if isinstance(v, (int, float))
        }
        subsys = audit.get("subsystem_signals_status", {}) or {}
        if not isinstance(subsys, dict):
            subsys = {}
        introspect = audit.get("introspect_health", {}) or {}
        if not isinstance(introspect, dict):
            introspect = {}
        # D-SPEC-91 v1.30.0 schema v2 — slim meta_cgn + failsafe sub-blocks
        # so dashboard endpoints resolve against canonical SHM slot per G18.
        mcgn = audit.get("meta_cgn", {}) or {}
        if not isinstance(mcgn, dict):
            mcgn = {}
        mcgn_grad = mcgn.get("graduation", {}) or {}
        mcgn_haov = mcgn.get("haov", {}) or {}
        mcgn_haov_by_status = mcgn_haov.get("by_status", {}) or {}
        mcgn_pvs_full = mcgn.get("primitive_V_summary", {}) or {}
        # primitive_v_summary in SHM slot is the slim dict[str→float] (V only);
        # full per-primitive audit (α/β/ci/n) stays on disk in primitive_grounding.json
        mcgn_pvs_slim = {
            str(p_id): round(float(info.get("V", 0.0)), 4)
            for p_id, info in mcgn_pvs_full.items()
            if isinstance(info, dict) and isinstance(info.get("V"), (int, float))
        }
        failsafe = audit.get("failsafe", {}) or {}
        if not isinstance(failsafe, dict):
            failsafe = {}
        # 🚨 These key names must match what `MetaCGN.get_failsafe_status()` EMITS.
        # Until 2026-09-06 this read `last_check_ts` and `recent_failures`, neither of
        # which the producer has ever emitted — so both were structurally 0 on every
        # endpoint, and an operator checking a Maker-locked CRITICAL safety invariant
        # (SPEC §4.7) read a confident, permanent "all clear" from a watchdog that may
        # have tripped. The trip logic itself was never affected: it reads internal
        # state, so the invariant HELD — what was broken was the ability to see it.
        #
        # `recent_failures` is kept as the slot's schema name (readers depend on it) and
        # is now sourced from `window_size`, the producer's rolling failure window —
        # semantically exactly "failures recorded recently".
        #
        # `last_check_ts` is GONE rather than remapped: nothing computes it, because the
        # failsafe is evaluated per-failure, not on a periodic check. Publishing a real
        # `last_failure_ts` is honest; mapping a phantom key onto an adjacent number
        # would preserve the shape while keeping the lie.
        failsafe_payload = {
            "status": str(failsafe.get("status", "unknown") or "unknown"),
            "recent_failures": int(failsafe.get("window_size", 0) or 0),
            "total_failures": int(failsafe.get("total_failures", 0) or 0),
            "failsafe_trip_count": int(failsafe.get("failsafe_trip_count", 0) or 0),
            "cooldown_remaining": int(failsafe.get("cooldown_remaining", 0) or 0),
            "disabled_reason": str(failsafe.get("disabled_reason", "") or ""),
            "unique_signatures_in_window": int(
                failsafe.get("unique_signatures_in_window", 0) or 0),
            "severity_sum_in_window": int(failsafe.get("severity_sum_in_window", 0) or 0),
            "severity_trip_threshold": int(
                failsafe.get("severity_trip_threshold", 0) or 0),
            "last_failure_ts": float(failsafe.get("last_failure_ts", 0.0) or 0.0),
        }
        # Nested under meta_cgn to match MetaCGNConsumer.get_stats() native
        # shape + dashboard /v4/meta-cgn/failsafe-status drill path
        # (meta["meta_cgn"]["failsafe"]).
        meta_cgn_payload = {
            "status": str(mcgn.get("status", "unknown") or "unknown"),
            "graduation": {
                "progress": int(mcgn_grad.get("progress", 0) or 0),
                "rolled_back_count": int(
                    mcgn_grad.get("rolled_back_count", 0) or 0),
            },
            "primitives_well_sampled": int(
                mcgn.get("primitives_well_sampled", 0) or 0),
            # SPEC §23.9 — `verified_rules` (+ `_high_conf`) are the SPEC-NAMED
            # fields four outer-spirit dims weight: CHIT[5] situation_recognition
            # (0.2) · CHIT[13] causal_attribution (0.4) · ANANDA[5]
            # information_accuracy (0.3) · ANANDA[9] discovery_value. The producer
            # (`MetaCGNConsumer.get_haov_stats`) has computed them all along; this
            # block published ONLY `by_status.confirmed`, so every one of those
            # readers took its default 0 — the dims were structurally blind to
            # every hypothesis HAOV has ever confirmed.
            # `details` (one entry per hypothesis) is deliberately NOT forwarded:
            # the spirit sensor cache budget is 64 KiB (measured payload 10,952 B on 2026-09-06).
            "haov": {
                "by_status": {
                    "confirmed": int(
                        mcgn_haov_by_status.get("confirmed", 0) or 0),
                },
                "verified_rules": int(
                    mcgn_haov.get("verified_rules", 0) or 0),
                "verified_rules_high_conf": int(
                    mcgn_haov.get("verified_rules_high_conf", 0) or 0),
            },
            "updates_applied": int(mcgn.get("updates_applied", 0) or 0),
            "ready_to_graduate": bool(
                mcgn.get("ready_to_graduate", False)),
            "primitive_v_summary": mcgn_pvs_slim,
            "failsafe": failsafe_payload,
        }
        # Phase C dissolve (2026-05-22): the outer_mind/outer_spirit 130D dim
        # formulas read these RICH meta_cgn fields (knowledge_helpful_ratio,
        # knowledge_helpful_by_source, knowledge_responses_received, usage_gini,
        # eureka_accelerated_{updates,per_hour}, primitives_{total,grounded}).
        # They live in MetaCGNConsumer.get_stats() (the engine's rich block) —
        # NOT in get_audit_stats()["meta_cgn"] (the slim audit projection above).
        # Previously they reached the dim formulas ONLY via the
        # META_REASONING_STATS_UPDATED bus-cache (a G18 violation). Co-publish
        # the 8 bounded fields into the SHM meta_cgn block so the outer-source
        # sidecars read them SHM-direct (G18). Additive → no schema bump; the
        # outer-source helper projects to exactly these 8 to keep the
        # sensor_cache_outer_*.bin payload small (the full block is ~26 KB).
        try:
            _mcgn_engine = getattr(meta_engine, "_meta_cgn", None)
            if _mcgn_engine is not None and hasattr(_mcgn_engine, "get_stats"):
                _rich = _mcgn_engine.get_stats() or {}
                if isinstance(_rich, dict):
                    for _k in ("knowledge_helpful_ratio",
                               "knowledge_helpful_by_source",
                               "knowledge_responses_received", "usage_gini",
                               "eureka_accelerated_updates",
                               "eureka_accelerated_per_hour",
                               "primitives_total", "primitives_grounded",
                               # ── A3 knowledge-aggregator DIAGNOSTICS (2026-09-06) ──
                               # Not dim inputs — four small ints that answer, in ONE
                               # read, why `knowledge_responses_received` is 0 while
                               # CGN_KNOWLEDGE_RESP flows on the bus. meta_cgn already
                               # counted all three miss paths and documents the decision
                               # procedure in place (`resp_seen_by_handler >
                               # responses_received` ⇒ the aggregator is missing matches;
                               # `== 0` with requests > 0 ⇒ the break is UPSTREAM) — but
                               # this allowlist dropped them, so the counters existed,
                               # the interpretation existed, and the number still could
                               # not be seen. Negligible payload cost; keeps
                               # sensor_cache_outer_*.bin small as the comment intends.
                               "kr_resp_seen_by_handler",
                               "kr_aggregator_miss_no_rid",
                               "kr_aggregator_miss_rid_unknown",
                               "kr_aggregator_miss_finalized"):
                        if _k in _rich:
                            meta_cgn_payload[_k] = _rich[_k]
        except Exception:
            pass
        _div = audit.get("diversity", {}) or {}
        if not isinstance(_div, dict):
            _div = {}
        return {
            "total_meta_chains": int(audit.get("total_meta_chains", 0) or 0),
            "total_introspect_picks": int(
                introspect.get("picks_lifetime", 0) or 0),
            "total_introspect_executions": int(
                introspect.get("executions_lifetime", 0) or 0),
            "monoculture_score": float(
                monoc.get("dominant_share_500", 0.0) or 0.0),
            "primitive_distribution": prim_dist,
            # RFP_cgn_loop_closure (G6) — grounded-V Option-β selection + M3
            # matrix-seed live counters + chain diversity, surfaced SHM-direct
            # (G18) so the working /v6/cognition/meta-reasoning readout carries
            # them (schema v3). These already exist in get_audit_stats() but were
            # never copied into the slot, so _g_sel_fires was unobservable.
            "grounded_v_selection_enabled": bool(
                audit.get("grounded_v_selection_enabled", False)),
            "grounded_v_selection_fires": int(
                audit.get("grounded_v_selection_fires", 0) or 0),
            "matrix_seed_enabled": bool(audit.get("matrix_seed_enabled", False)),
            "matrix_seed_fires": int(audit.get("matrix_seed_fires", 0) or 0),
            "diversity": {
                "unique_prims_ema_50chains": round(float(
                    _div.get("unique_prims_ema_50chains", 0.0) or 0.0), 3),
                "current_epsilon": round(float(
                    _div.get("current_epsilon", 0.0) or 0.0), 3),
            },
            "last_chain_id": int(audit.get("last_chain_id", 0) or 0),
            "last_chain_reason": str(audit.get("last_chain_reason", "") or ""),
            "last_chain_succeeded": bool(audit.get("last_chain_succeeded", False)),
            "subsystem_signals_status": subsys,
            "meta_cgn": meta_cgn_payload,
            # Additive lifetime telemetry (D-SPEC-91 v1.30.0 schema v2
            # additive pattern; v1/v2 readers tolerate missing keys).
            "total_eurekas": total_eurekas,
            "total_meta_steps": total_meta_steps,
            "total_wisdom_saved": total_wisdom_saved,
            "neural_maturity": round(neural_maturity, 4),
            # Raw primitive counts (last 500 actions) for the ReasoningTab
            # PrimitiveBar table — the component reads meta.primitive_counts;
            # primitive_distribution above is the normalized share view.
            "primitive_counts": {str(k): int(v) for k, v in prim_counts.items()
                                 if isinstance(v, (int, float))},
            # Co-located rich π-heartbeat stats (PiHeartbeat.get_stats() from
            # the pi_monitor instance that lives in cognitive_worker). The
            # canonical pi_heartbeat.bin SHM slot is the lean Rust L0 oscillator
            # (phase + pulse_count only) and lacks the cluster/streak/dev_age/
            # heartbeat_ratio telemetry the Observatory PiHeartbeatStrip needs.
            # /v4/pi-heartbeat merges this rich block over the lean slot.
            "pi_heartbeat": _pi_stats,
            # Co-located neuromod emotion (NeuromodulatorSystem._current_emotion
            # via the cached NEUROMOD_STATS_UPDATED payload). The lean
            # neuromod_state.bin is a fixed (6,4) array (levels only) and can't
            # carry the emotion string; the classifier result rides here so
            # /status/mood + /status.lifetime.emotion can surface it instead of
            # the "unknown" default.
            "current_emotion": str(
                (neuromod_stats or {}).get("current_emotion", "neutral")
                if isinstance(neuromod_stats, dict) else "neutral"),
            "emotion_confidence": float(
                (neuromod_stats or {}).get("emotion_confidence", 0.0)
                if isinstance(neuromod_stats, dict) else 0.0),
            "schema_version": META_REASONING_STATE_SCHEMA_VERSION,
            "ts": time.time(),
        }

    def _stub(self) -> dict[str, Any]:
        return {
            "total_meta_chains": 0,
            "total_introspect_picks": 0,
            "total_introspect_executions": 0,
            "monoculture_score": 0.0,
            "primitive_distribution": {},
            "grounded_v_selection_enabled": False,
            "grounded_v_selection_fires": 0,
            "matrix_seed_enabled": False,
            "matrix_seed_fires": 0,
            "diversity": {"unique_prims_ema_50chains": 0.0,
                          "current_epsilon": 0.0},
            "last_chain_id": 0,
            "last_chain_reason": "",
            "last_chain_succeeded": False,
            "subsystem_signals_status": {},
            "meta_cgn": {},
            "total_eurekas": 0,
            "total_meta_steps": 0,
            "total_wisdom_saved": 0,
            "neural_maturity": 0.0,
            "primitive_counts": {},
            "pi_heartbeat": {},
            "current_emotion": "neutral",
            "emotion_confidence": 0.0,
            "schema_version": META_REASONING_STATE_SCHEMA_VERSION,
            "ts": time.time(),
        }
