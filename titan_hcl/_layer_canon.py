"""Canonical layer assignment for every Guardian-registered module."""
from typing import Final

VALID_LAYERS: Final[frozenset[str]] = frozenset({"L0", "L1", "L2", "L3"})

LAYER_CANON: Final[dict[str, str]] = {
    # L1 — Trinity daemons + L1 persistence service
    "body": "L1",
    "mind": "L1",
    # spirit RETIRED — no longer a supervised module; the
    # consciousness loop is hosted by cognitive_worker (L2) + Rust trinity daemons.
    "imw": "L1",
    "outer_body": "L1",
    "outer_mind": "L1",
    "outer_spirit": "L1",
    # L2 — Higher cognition + cognitive substrates + L2 state registry (cgn)
    "memory": "L2",
    "recorder": "L2",
    "cgn": "L2",
    "emot_cgn": "L2",
    "language": "L2",
    "meta_teacher": "L2",
    "timechain": "L2",
    "output_verifier": "L2",
    # L3 — Pluggable modules + L3 persistence service
    "llm": "L3",
    "media": "L3",
    "backup": "L3",
    "knowledge": "L3",
    "observatory_writer": "L3",
    "warning_monitor": "L3",  # observability service (silent-swallow runtime visibility)
    "reflex": "L3",           # reflex aggregation subprocess
    "agency_worker": "L3",
    "consciousness_writer": "L3",   # IMW writer (writer-side lives at L3 with sibling writers)
    "social_graph_writer": "L3",    # IMW writer for L3 social_graph.db
    "events_teacher_writer": "L3",  # IMW writer for L3 events_teacher.db
}


def validate_layer(layer: str) -> str:
    """Return layer if valid, else raise ValueError."""
    if layer not in VALID_LAYERS:
        raise ValueError(
            f"Invalid layer {layer!r}; must be one of {sorted(VALID_LAYERS)}")
    return layer


def expected_layer(module_name: str) -> str | None:
    """Return the canonical layer for a module name, or None if not in canon."""
    return LAYER_CANON.get(module_name)
