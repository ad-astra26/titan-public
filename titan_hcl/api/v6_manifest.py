"""api/v6 manifest — the route→accessor→SHM-slot→producer-worker source-of-truth."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

RouteKind = Literal["readout", "mutation", "admin"]


@dataclass(frozen=True)
class RouteSpec:
    """One v6 route's documented data lineage."""

    path: str
    method: str
    group: str
    kind: RouteKind
    summary: str
    accessor: str | None = None
    command: str | None = None
    shm_slots: tuple[str, ...] = ()
    producers: tuple[str, ...] = ()
    rpc: bool = False
    replaces: tuple[str, ...] = ()


# ── The manifest. One row per v6 route. Grouped by taxonomy ──────────────
# Populated group-by-group as v6.py gains each group's handlers. The
# /v6/manifest endpoint asserts this list and the live router agree.
REGISTRY: list[RouteSpec] = []


def register(*specs: RouteSpec) -> None:
    """Append rows to the manifest (called at import time by v6.py groups)."""
    REGISTRY.extend(specs)


def by_path(path: str, method: str = "GET") -> RouteSpec | None:
    for s in REGISTRY:
        if s.path == path and s.method.upper() == method.upper():
            return s
    return None


def deprecation_map() -> dict[str, str]:
    """legacy /v3,/v4 path → v6 path. Drives the 301 redirect layer."""
    out: dict[str, str] = {}
    for s in REGISTRY:
        for old in s.replaces:
            out[old] = s.path
    return out


def groups() -> list[str]:
    seen: list[str] = []
    for s in REGISTRY:
        if s.group not in seen:
            seen.append(s.group)
    return seen


def as_rows() -> list[dict]:
    """Plain-dict view for JSON serialization (/v6/manifest) + doc generation."""
    return [
        {
            "route": s.path,
            "method": s.method,
            "group": s.group,
            "kind": s.kind,
            "summary": s.summary,
            "accessor": s.accessor,
            "command": s.command,
            "shm_slots": list(s.shm_slots),
            "producers": list(s.producers),
            "rpc": s.rpc,
            "replaces": list(s.replaces),
        }
        for s in REGISTRY
    ]
