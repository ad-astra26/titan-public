"""bus_specs — declarative priority + coalesce table for every bus message type."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BusMsgSpec:
    """Declarative spec for a bus message type."""

    name: str
    priority: int = 2  # P2 default (drop-oldest under pressure)
    coalesce: tuple[str, ...] | None = None


# Default spec for any message type not explicitly listed.
DEFAULT_SPEC = BusMsgSpec(name="<default>", priority=2, coalesce=None)



MSG_SPECS: dict[str, BusMsgSpec] = {
    # ── P0 — never drop (kernel-critical) ─────────────────────────────────
    # Lifecycle / clock / health.
    "EPOCH_TICK":         BusMsgSpec("EPOCH_TICK",         priority=0),
    "MODULE_HEARTBEAT":   BusMsgSpec("MODULE_HEARTBEAT",   priority=0),
    "MODULE_READY":       BusMsgSpec("MODULE_READY",       priority=0),
    "MODULE_SHUTDOWN":    BusMsgSpec("MODULE_SHUTDOWN",    priority=0),
    "MODULE_CRASHED":     BusMsgSpec("MODULE_CRASHED",     priority=0),
    # Bus protocol messages — broker ↔ worker control plane.
    "BUS_SUBSCRIBE":      BusMsgSpec("BUS_SUBSCRIBE",      priority=0),
    "BUS_UNSUBSCRIBE":    BusMsgSpec("BUS_UNSUBSCRIBE",    priority=0),
    "BUS_PING":           BusMsgSpec("BUS_PING",           priority=0),
    "BUS_PONG":           BusMsgSpec("BUS_PONG",           priority=0),
    "BUS_SLOW_CONSUMER":  BusMsgSpec("BUS_SLOW_CONSUMER",  priority=0),
    "BUS_HANDOFF":        BusMsgSpec("BUS_HANDOFF",        priority=0),
    # supervision-transfer protocol — kernel-critical, never-drop.
    "BUS_WORKER_ADOPT_REQUEST": BusMsgSpec("BUS_WORKER_ADOPT_REQUEST", priority=0),
    "BUS_WORKER_ADOPT_ACK":     BusMsgSpec("BUS_WORKER_ADOPT_ACK",     priority=0),
    "BUS_HANDOFF_CANCELED":     BusMsgSpec("BUS_HANDOFF_CANCELED",     priority=0),
    "BUS_PEER_DIED":            BusMsgSpec("BUS_PEER_DIED",            priority=0),

    "SUPERVISION_CHILD_DOWN":          BusMsgSpec("SUPERVISION_CHILD_DOWN",          priority=0),
    "SUPERVISION_CHILD_RESTARTED":     BusMsgSpec("SUPERVISION_CHILD_RESTARTED",     priority=0),
    "SUPERVISION_ESCALATION":          BusMsgSpec("SUPERVISION_ESCALATION",          priority=0),
    "SUPERVISION_ESCALATION_RESPONSE": BusMsgSpec("SUPERVISION_ESCALATION_RESPONSE", priority=0),
    "SUPERVISION_DEPENDENCY_BLOCKED":  BusMsgSpec("SUPERVISION_DEPENDENCY_BLOCKED",  priority=0),
    "SUPERVISION_DEPENDENCY_RECOVERED": BusMsgSpec("SUPERVISION_DEPENDENCY_RECOVERED", priority=0),
    "SUPERVISION_DEPENDENCY_DEGRADED": BusMsgSpec("SUPERVISION_DEPENDENCY_DEGRADED", priority=1),

    "BODY_STATE":         BusMsgSpec("BODY_STATE",        priority=1, coalesce=("src", "type")),
    "MIND_STATE":         BusMsgSpec("MIND_STATE",        priority=1, coalesce=("src", "type")),
    "SPIRIT_STATE":       BusMsgSpec("SPIRIT_STATE",      priority=1, coalesce=("src", "type")),

    # ── P1 — observation / outer dispatch ─────────────────────────────────
    "OUTER_OBSERVATION":  BusMsgSpec("OUTER_OBSERVATION", priority=1, coalesce=("src", "type")),
    "OUTER_DISPATCH":     BusMsgSpec("OUTER_DISPATCH",    priority=1),

    # ── P3 — high-volume / drop-newest under pressure ─────────────────────
    # OBSERVATORY_EVENT can burst (websocket fan-out); under pressure we
    # prefer to keep older queued events flowing rather than crowd them out.
    "OBSERVATORY_EVENT":  BusMsgSpec("OBSERVATORY_EVENT", priority=3),

    "ADVISOR_REFRACTORY_STATE": BusMsgSpec("ADVISOR_REFRACTORY_STATE", priority=1, coalesce=("titan_id",)),
    "SPEAK_REQUEST_PENDING":    BusMsgSpec("SPEAK_REQUEST_PENDING",    priority=2, coalesce=("request_id",)),
    "WORD_PERTURBATION_HINT":   BusMsgSpec("WORD_PERTURBATION_HINT",   priority=2),
    # a push that is lost in one part and arrives in another would be a feeling nobody had.
    "FELT_PUSH":                BusMsgSpec("FELT_PUSH",                priority=1),

    # outer_interface_worker periodic stats publishers.
    # Coalesce by titan_id so under backpressure the freshest snapshot wins
    # (drops nothing — old snapshot is overwritten in place by the new one).
    "OUTER_INTERFACE_STATS_UPDATED": BusMsgSpec("OUTER_INTERFACE_STATS_UPDATED", priority=2, coalesce=("titan_id",)),
    "KIN_SIGNATURE_UPDATED":         BusMsgSpec("KIN_SIGNATURE_UPDATED",         priority=2, coalesce=("titan_id",)),
    "KIN_SOCIETY_UPDATED":           BusMsgSpec("KIN_SOCIETY_UPDATED",           priority=2, coalesce=("titan_id",)),

    "SELF_REFLECTION_STATS_UPDATED": BusMsgSpec("SELF_REFLECTION_STATS_UPDATED", priority=2, coalesce=("titan_id",)),
    "SELF_REASONING_INSIGHT":        BusMsgSpec("SELF_REASONING_INSIGHT",        priority=2),
    "CODING_EXPLORER_STATS_UPDATED": BusMsgSpec("CODING_EXPLORER_STATS_UPDATED", priority=2, coalesce=("titan_id",)),
    "CODING_INSIGHT":                BusMsgSpec("CODING_INSIGHT",                priority=2),
    "PREDICTION_STATS_UPDATED":      BusMsgSpec("PREDICTION_STATS_UPDATED",      priority=2, coalesce=("titan_id",)),
    "PREDICTION_GENERATED":          BusMsgSpec("PREDICTION_GENERATED",          priority=2),

    # social_worker (PLAN). 12 new types — all
    # P3 (social tier), no coalesce (each is a distinct signal, not a
    # state update). See bus.py for direction comments per type.
    "KIN_SIGNAL":                       BusMsgSpec("KIN_SIGNAL",                       priority=3),
    "SOCIAL_RECEIVED":                  BusMsgSpec("SOCIAL_RECEIVED",                  priority=3),
    # ONE generic catalyst event (type in payload, see bus.py comment)
    "SOCIAL_CATALYST":                  BusMsgSpec("SOCIAL_CATALYST",                  priority=3),
    "X_POST_PUBLISHED":                 BusMsgSpec("X_POST_PUBLISHED",                 priority=3),
    "SOCIAL_GRAPH_UPDATE":              BusMsgSpec("SOCIAL_GRAPH_UPDATE",              priority=3),
    "MENTION_RECEIVED":                 BusMsgSpec("MENTION_RECEIVED",                 priority=3),
    "FELT_EXPERIENCE_CAPTURED":         BusMsgSpec("FELT_EXPERIENCE_CAPTURED",         priority=3),
    "ENGAGEMENT_SNAPSHOT_TAKEN":        BusMsgSpec("ENGAGEMENT_SNAPSHOT_TAKEN",        priority=3),
    "KNOWLEDGE_REUSE_HIT":              BusMsgSpec("KNOWLEDGE_REUSE_HIT",              priority=3),

    "SOCIAL_GRAPH_READY":               BusMsgSpec("SOCIAL_GRAPH_READY",               priority=1),
    "SOCIAL_GRAPH_STATS_UPDATED":       BusMsgSpec("SOCIAL_GRAPH_STATS_UPDATED",       priority=3, coalesce=("type",)),
    "SOCIAL_INTERACTION_RECORDED":      BusMsgSpec("SOCIAL_INTERACTION_RECORDED",      priority=3),
    "SOCIAL_DONATION_RECORDED":         BusMsgSpec("SOCIAL_DONATION_RECORDED",         priority=3),
    "SOCIAL_INSPIRATION_RECORDED":      BusMsgSpec("SOCIAL_INSPIRATION_RECORDED",      priority=3),

    "METABOLIC_TIER_CHANGED":           BusMsgSpec("METABOLIC_TIER_CHANGED",           priority=1),
    "GATE_DECISION_RECORDED":           BusMsgSpec("GATE_DECISION_RECORDED",           priority=3, coalesce=("feature",)),
    "METABOLIC_STATS_UPDATED":          BusMsgSpec("METABOLIC_STATS_UPDATED",          priority=3, coalesce=("type",)),

    "MEMORY_INGEST_REQUEST":   BusMsgSpec("MEMORY_INGEST_REQUEST",   priority=2),
    "MEMORY_INGEST_COMPLETED": BusMsgSpec("MEMORY_INGEST_COMPLETED", priority=2),

    "STUDIO_WORKER_READY":     BusMsgSpec("STUDIO_WORKER_READY",     priority=1),
    "STUDIO_RENDER_REQUEST":   BusMsgSpec("STUDIO_RENDER_REQUEST",   priority=3, coalesce=("request_id",)),
    "STUDIO_RENDER_COMPLETED": BusMsgSpec("STUDIO_RENDER_COMPLETED", priority=3, coalesce=("request_id",)),

    # All other types fall through to DEFAULT_SPEC (P2, no coalesce).
    # That is the safe default for events: drop-oldest under pressure,
    # preserve event ordering otherwise.
}


# ── Public API ─────────────────────────────────────────────────────────────


def get_spec(msg_type: str) -> BusMsgSpec:
    """Look up the spec for a message type. Returns DEFAULT_SPEC if unmapped."""
    return MSG_SPECS.get(msg_type, DEFAULT_SPEC)


def coalesce_key(spec: BusMsgSpec, msg: dict) -> tuple | None:
    """Compute the coalesce-key tuple for a message, given its spec."""
    if spec.coalesce is None:
        return None
    return tuple(msg.get(field) for field in spec.coalesce)


# ── Drift detection ────────────────────────────────────────────────────────


def audit_against_bus_constants() -> list[str]:
    """Verify every spec.name corresponds to a constant defined in bus.py."""
    from titan_hcl import bus  # lazy

    issues: list[str] = []
    for spec_name in MSG_SPECS:
        # The constant exists in bus.py iff hasattr(bus, spec_name) and the
        # constant's value is the spec_name string.
        const_value = getattr(bus, spec_name, None)
        if const_value is None:
            issues.append(
                f"bus_specs.MSG_SPECS has '{spec_name}' but bus.py has no constant of that name"
            )
        elif const_value != spec_name:
            issues.append(
                f"bus.{spec_name} = {const_value!r} but bus_specs key is '{spec_name}' — drift"
            )
    return issues


def all_priorities_in_range() -> list[str]:
    """Check every spec's priority is in [0, 3]."""
    issues: list[str] = []
    for name, spec in MSG_SPECS.items():
        if not (0 <= spec.priority <= 3):
            issues.append(
                f"bus_specs.{name}: priority={spec.priority} out of [0, 3]"
            )
    return issues
