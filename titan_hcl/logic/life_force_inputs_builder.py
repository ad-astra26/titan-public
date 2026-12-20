"""life_force_inputs_builder — pure helper aggregating 16 LifeForceEngine inputs."""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

from titan_hcl.logic.life_force import (
    compute_coherence_from_sv,
    compute_expression_fire_rate,
    compute_hormonal_vitality,
    compute_neuromodulator_homeostasis,
)

logger = logging.getLogger(__name__)


# ── Known-stub defaults (preserved from cognitive_worker.py pre) ─────
_STUB_SOL_BALANCE: float = 13.0
_STUB_ANCHOR_FRESHNESS: float = 0.5
_STUB_SOVEREIGNTY_INDEX: int = 0


_DISK_READER: Any = None
_DISK_READER_DEAD: bool = False
_DISK_UNAVAILABLE_LOGGED: bool = False


def _disk_headroom() -> Optional[float]:
    """Free space as a fraction of the WARNING boundary, or None if unknown."""
    global _DISK_READER, _DISK_READER_DEAD, _DISK_UNAVAILABLE_LOGGED
    if _DISK_READER_DEAD:
        return None
    try:
        from titan_hcl.core.disk_health import (
            DEFAULT_THRESHOLDS, STATE_STALE_AFTER_S)
        if _DISK_READER is None:
            from titan_hcl.core.disk_health_state import DiskHealthStateReader
            _DISK_READER = DiskHealthStateReader()
        entry = _DISK_READER.read()
        if entry is None:
            return None
        age = time.time() - float(getattr(entry, "written_at", 0.0) or 0.0)
        if age > STATE_STALE_AFTER_S:
            return None
        scale = float(DEFAULT_THRESHOLDS["warning_enter"])
        return max(0.0, min(1.0, float(entry.free_bytes) / scale))
    except Exception as e:  # noqa: BLE001
        _DISK_READER_DEAD = True
        if not _DISK_UNAVAILABLE_LOGGED:
            _DISK_UNAVAILABLE_LOGGED = True
            logger.warning(
                "[LifeForceInputs] disk state unreadable (%s) — "
                "infrastructure_health now reports CPU headroom ALONE and can "
                "no longer notice a filling disk", e)
        return None


def compute_infrastructure_health() -> float:
    """The 16th LifeForce input, in [0,1]. 1.0 = idle box with room to write."""
    from titan_hcl.utils import system_sensor

    terms = [1.0 - float(system_sensor.get_cpu_load())]
    disk = _disk_headroom()
    if disk is not None:
        terms.append(disk)
    return max(0.0, min(1.0, min(terms)))


def compute_life_force_inputs(
    *,
    coordinator: Any,
    pi_monitor: Any,
    neural_nervous_system: Any,
    latest_epoch: dict[str, Any],
    consciousness: Optional[dict[str, Any]] = None,
    topology_snap: Optional[dict[str, Any]] = None,
    expression_state_reader: Any = None,
    vocab_db_path: "str | None" = None,  # None → data/inner_memory.db through TITAN_DATA_DIR
    sol_balance: Optional[float] = None,
    anchor_freshness: Optional[float] = None,
    sovereignty_index: Optional[int] = None,
) -> dict[str, Any]:
    """Aggregate the 16 LifeForceEngine.evaluate inputs into a single dict."""
    # ── Spirit inputs (4) ──────────────────────────────────────────────
    _sv = latest_epoch.get("state_vector", [])
    if hasattr(_sv, "to_list"):
        _sv = _sv.to_list()
    _sv = list(_sv) if _sv else []

    pi_heartbeat_ratio = (
        float(pi_monitor.heartbeat_ratio) if pi_monitor is not None else 0.0
    )
    developmental_age = (
        int(pi_monitor.developmental_age) if pi_monitor is not None else 0
    )
    sovereignty_index = (
        int(sovereignty_index) if sovereignty_index is not None
        else _STUB_SOVEREIGNTY_INDEX)

    spirit_coherence = 0.5
    if len(_sv) >= 130:
        try:
            _is_coh = compute_coherence_from_sv(_sv, 20, 65)
            _os_coh = compute_coherence_from_sv(_sv, 85, 130)
            spirit_coherence = (_is_coh + _os_coh) / 2.0
        except Exception:
            spirit_coherence = 0.5

    # ── Mind inputs (6) ────────────────────────────────────────────────
    vocabulary_size = 0
    try:
        from titan_hcl.utils.db import safe_connect as _safe_connect
        if vocab_db_path is None:
            from titan_hcl.core.shadow_data_dir import resolve_data_path
            vocab_db_path = resolve_data_path("data/inner_memory.db")
        _vdb = _safe_connect(vocab_db_path)
        vocabulary_size = _vdb.execute(
            "SELECT COUNT(*) FROM vocabulary WHERE confidence > 0.3"
        ).fetchone()[0]
        _vdb.close()
    except Exception:
        vocabulary_size = 0

    _nm_sys = (
        getattr(coordinator, "neuromodulator_system", None)
        if coordinator is not None
        else None
    )

    learning_rate_gain = 1.0
    if _nm_sys is not None:
        try:
            learning_rate_gain = float(
                _nm_sys.get_modulation().get("learning_rate_gain", 1.0)
            )
        except Exception:
            learning_rate_gain = 1.0

    emotional_coherence = 0.5
    if _nm_sys is not None:
        try:
            emotional_coherence = float(
                getattr(_nm_sys, "_emotion_confidence", 0.5)
            )
        except Exception:
            emotional_coherence = 0.5

    neuromodulator_homeostasis = 0.5
    if _nm_sys is not None:
        try:
            neuromodulator_homeostasis = compute_neuromodulator_homeostasis(
                getattr(_nm_sys, "modulators", {})
            )
        except Exception:
            neuromodulator_homeostasis = 0.5

    mind_coherence = 0.5
    if len(_sv) >= 85:
        try:
            _im_coh = compute_coherence_from_sv(_sv, 5, 20)
            _om_coh = compute_coherence_from_sv(_sv, 70, 85)
            mind_coherence = (_im_coh + _om_coh) / 2.0
        except Exception:
            mind_coherence = 0.5

    # read composite stats from expression_state.bin SHM slot
    # (expression_worker is canonical writer under l0_rust=true).
    expression_fire_rate = 0.0
    _expr_stats: dict[str, Any] = {}
    if expression_state_reader is not None:
        try:
            _raw = expression_state_reader.read_variable()
            if _raw:
                import msgpack
                _expr_stats = msgpack.unpackb(_raw, raw=False) or {}
        except Exception:
            _expr_stats = {}
    try:
        expression_fire_rate = float(compute_expression_fire_rate(_expr_stats))
    except Exception:
        expression_fire_rate = 0.0

    sol_balance = (
        float(sol_balance) if sol_balance is not None else _STUB_SOL_BALANCE)
    anchor_freshness = (
        float(anchor_freshness) if anchor_freshness is not None
        else _STUB_ANCHOR_FRESHNESS)

    hormonal_vitality = 0.5
    if neural_nervous_system is not None:
        try:
            hormonal_vitality = float(
                compute_hormonal_vitality(
                    neural_nervous_system.get_stats().get("hormonal_system", {})
                )
            )
        except Exception:
            hormonal_vitality = 0.5

    body_coherence = 0.5
    if len(_sv) >= 70:
        try:
            _ib_coh = compute_coherence_from_sv(_sv, 0, 5)
            _ob_coh = compute_coherence_from_sv(_sv, 65, 70)
            body_coherence = (_ib_coh + _ob_coh) / 2.0
        except Exception:
            body_coherence = 0.5

    topology_grounding = 0.5
    try:
        _topo_values = (
            topology_snap.get("values") if isinstance(topology_snap, dict) else None
        )
        if _topo_values and len(_topo_values) >= 20:
            from titan_hcl.logic.lower_topology import _cosine_sim
            _inner_lower_10d = list(_topo_values[10:20])
            topology_grounding = float(_cosine_sim(_inner_lower_10d, [0.5] * 10))
    except Exception:
        topology_grounding = 0.5

    infrastructure_health = compute_infrastructure_health()

    return {
        # Spirit (4)
        "pi_heartbeat_ratio": pi_heartbeat_ratio,
        "developmental_age": developmental_age,
        "sovereignty_index": sovereignty_index,
        "spirit_coherence": spirit_coherence,
        # Mind (6)
        "vocabulary_size": vocabulary_size,
        "learning_rate_gain": learning_rate_gain,
        "emotional_coherence": emotional_coherence,
        "neuromodulator_homeostasis": neuromodulator_homeostasis,
        "mind_coherence": mind_coherence,
        "expression_fire_rate": expression_fire_rate,
        # Body (6)
        "sol_balance": sol_balance,
        "anchor_freshness": anchor_freshness,
        "hormonal_vitality": hormonal_vitality,
        "body_coherence": body_coherence,
        "topology_grounding": topology_grounding,
        "infrastructure_health": infrastructure_health,
    }
