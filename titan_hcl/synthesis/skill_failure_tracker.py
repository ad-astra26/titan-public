"""SkillFailureTracker — repair-fork-on-failure orchestration (Synthesis Engine)."""

from __future__ import annotations

import logging
from typing import Callable, Optional

logger = logging.getLogger(__name__)

__all__ = ["SkillFailureTracker"]


class SkillFailureTracker:
    """Counts consecutive failures per skill_id; spawns a repair fork at threshold."""

    def __init__(
        self,
        *,
        fork_store,
        concept_resolver: Callable[[str], Optional[tuple]],
        bus_emit: Optional[Callable[[str, dict], None]] = None,
        failure_threshold: int = 3,
        clock: Callable[[], float] = None,
    ) -> None:
        self._fork_store = fork_store
        self._concept_resolver = concept_resolver
        self._bus_emit = bus_emit
        self._failure_threshold = max(1, int(failure_threshold))
        import time as _time
        self._clock = clock or _time.time
        # skill_id -> consecutive failure count.
        self._consecutive: dict[str, int] = {}
        # skill_id -> live repair fork_id (idempotency guard: no double-spawn
        # while a repair fork for this skill is still open).
        self._live_repair_fork: dict[str, str] = {}

    # ── public API ────────────────────────────────────────────────────

    def record_outcome(self, skill_id: str, *, success: bool) -> Optional[str]:
        """Record one delegated-skill invocation outcome."""
        if not skill_id:
            return None

        if success:
            self._consecutive.pop(skill_id, None)
            return None

        count = self._consecutive.get(skill_id, 0) + 1
        self._consecutive[skill_id] = count

        if count < self._failure_threshold:
            return None

        # Idempotency: a live repair fork for this skill is already exploring.
        if skill_id in self._live_repair_fork:
            logger.debug(
                "[SkillFailureTracker] skill=%s hit threshold but a repair "
                "fork (%s) is already live — not double-spawning",
                skill_id, self._live_repair_fork[skill_id],
            )
            return None

        fork_id = self._spawn_repair_fork(skill_id)
        # Reset the counter regardless of spawn outcome — a failed spawn
        # shouldn't wedge the counter at threshold forever.
        self._consecutive[skill_id] = 0
        return fork_id

    def resolve_repair_fork(self, skill_id: str) -> None:
        """Clear the live-repair-fork guard for a skill once its repair fork graduated or was abandoned (called by the
        fork lifecycle). Idempotent.
        """
        self._live_repair_fork.pop(skill_id, None)

    def consecutive_failures(self, skill_id: str) -> int:
        """Current consecutive-failure count for a skill (telemetry/tests)."""
        return self._consecutive.get(skill_id, 0)

    # ── internals ─────────────────────────────────────────────────────

    def _spawn_repair_fork(self, skill_id: str) -> Optional[str]:
        intent = f"repair_skill:{skill_id}"
        root_anchor: Optional[str] = None
        parent_concept_id: Optional[str] = None
        try:
            resolved = self._concept_resolver(skill_id)
            if resolved is not None:
                root_anchor, parent_concept_id = resolved
        except Exception as exc:
            logger.warning(
                "[SkillFailureTracker] concept_resolver(%s) raised: %s — "
                "spawning net-new exploration fork", skill_id, exc,
            )
            root_anchor, parent_concept_id = None, None

        # Both-or-neither contract of create_fork (repair vs net-new).
        if (root_anchor is None) != (parent_concept_id is None):
            logger.warning(
                "[SkillFailureTracker] resolver returned half a repair anchor "
                "for skill=%s (root=%r concept=%r) — falling back to net-new",
                skill_id, root_anchor, parent_concept_id,
            )
            root_anchor, parent_concept_id = None, None

        try:
            fork_id = self._fork_store.create_fork(
                intent=intent,
                root_anchor=root_anchor,
                parent_concept_id=parent_concept_id,
            )
        except Exception as exc:
            logger.error(
                "[SkillFailureTracker] create_fork failed for skill=%s: %s",
                skill_id, exc, exc_info=True,
            )
            return None

        is_repair = parent_concept_id is not None
        if is_repair:
            self._live_repair_fork[skill_id] = fork_id

        logger.info(
            "[SkillFailureTracker] skill=%s reached %d consecutive failures "
            "→ spawned %s fork %s (parent_concept=%s)",
            skill_id, self._failure_threshold,
            "repair" if is_repair else "net-new", fork_id, parent_concept_id,
        )

        if self._bus_emit is not None:
            try:
                self._bus_emit("SKILL_REPAIR_FORK_SPAWNED", {
                    "skill_id": skill_id,
                    "fork_id": fork_id,
                    "parent_concept_id": parent_concept_id,
                    "root_anchor": root_anchor,
                    "kind": "repair" if is_repair else "net_new",
                    "consecutive_failures": self._failure_threshold,
                    "ts": self._clock(),
                })
            except Exception as exc:
                logger.debug(
                    "[SkillFailureTracker] SKILL_REPAIR_FORK_SPAWNED emit "
                    "failed: %s", exc,
                )
        return fork_id
