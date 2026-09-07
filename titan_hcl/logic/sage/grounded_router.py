"""Grounded execution-mode router — EEL Pillar 0."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

MODE_SOVEREIGN = "Sovereign"               # answer from substrate; light LLM narration
MODE_COLLABORATIVE = "Collaborative"       # recall + LLM fills the gaps
MODE_RESEARCH = "STATE_NEED_RESEARCH"      # Pillar A — "I don't know, looking it up"
MODE_SHADOW = "Shadow"                     # honest "I don't know" (no affordable path)
MODE_SKILL_DELEGATE = "Skill-Delegate"     # delegate a verified skill; oracle-verify
MODE_TOOL_ORACLE = "Tool/Oracle"           # deterministic coding_sandbox / oracle

# Lanes (telemetry labels; the lane that produced the mode).
LANE_COMPUTATIONAL = "computational"
LANE_SKILL = "skill"
LANE_INFORMATIONAL = "informational"
LANE_CONVERSATIONAL = "conversational"


@dataclass(frozen=True)
class GroundedReadout:
    """Titan's cognitive state for one reasoning turn — assembled by the PreHook (0b) from reads that already exist
    on the spine. All cheap / O(1).
    """

    recall_score: float = 0.0
    engram_ground: float = 0.0
    skill_utility: Optional[float] = None
    skill_matched: bool = False
    requires_tool: bool = False
    is_informational: bool = False
    can_afford_research: bool = True


@dataclass(frozen=True)
class RouterThresholds:
    """Bootstrap thresholds (titan_params.toml [gatekeeper.grounded_router]). Conservative by design — IQL /
    `time_cost` supersede over time. Defaults mirror the toml so pure-logic tests need no file.
    """

    recall_known_floor: float = 0.65    # strong memory → Sovereign
    recall_present_floor: float = 0.30  # partial memory → Collaborative
    engram_ground_floor: float = 0.30   # grounded Engram counts as strong substrate
    skill_promote_floor: float = 0.70   # verified skill utility → Skill-Delegate (B1)
    iql_veto_margin: float = 0.25       # |advantage| beyond this may veto (0c only)


@dataclass(frozen=True)
class RouterDecision:
    """The routed execution mode + a telemetry trace."""

    mode: str
    lane: str
    reason: str
    iql_advantage: Optional[float] = None


def grounded_route(
    readout: GroundedReadout,
    thresholds: RouterThresholds,
    *,
    iql_advantage: Optional[float] = None,
) -> RouterDecision:
    """Decide the execution mode from the grounded cognitive readout."""
    r = readout
    t = thresholds

    def _decide(mode: str, lane: str, reason: str) -> RouterDecision:
        return RouterDecision(mode=mode, lane=lane, reason=reason, iql_advantage=iql_advantage)

    has_strong_substrate = (
        r.recall_score >= t.recall_known_floor
        or r.engram_ground >= t.engram_ground_floor
    )

    # Lane 1 — computational / verifiable: the deterministic oracle is the most
    # reliable path, so it wins even over a recall/skill match.
    if r.requires_tool:
        return _decide(MODE_TOOL_ORACLE, LANE_COMPUTATIONAL,
                       "requires_tool → deterministic oracle (coding_sandbox)")

    # Lane 2 — skill / procedural: a verified, delegatable skill exists. Dormant
    # until B1 populates skills (skill_utility stays None → falls through).
    if r.skill_utility is not None and r.skill_utility >= t.skill_promote_floor:
        return _decide(MODE_SKILL_DELEGATE, LANE_SKILL,
                       f"skill utility {r.skill_utility:.2f} ≥ promote_floor "
                       f"{t.skill_promote_floor:.2f} → delegate")

    # Lane 3 — informational / memory: recall (or grounded Engram) strength
    # decides; absence of substrate is what finally opens the research branch.
    if r.is_informational:
        if has_strong_substrate:
            return _decide(MODE_SOVEREIGN, LANE_INFORMATIONAL,
                           f"strong substrate (recall {r.recall_score:.2f} / "
                           f"engram {r.engram_ground:.2f}) → answer from memory")
        if r.recall_score >= t.recall_present_floor:
            return _decide(MODE_COLLABORATIVE, LANE_INFORMATIONAL,
                           f"partial recall {r.recall_score:.2f} ≥ "
                           f"{t.recall_present_floor:.2f} → collaborate")
        if r.can_afford_research:
            return _decide(MODE_RESEARCH, LANE_INFORMATIONAL,
                           "no memory + informational → research (Pillar A)")
        return _decide(MODE_SHADOW, LANE_INFORMATIONAL,
                       "no memory + research unaffordable (metabolic) → honest IDK")

    if has_strong_substrate:
        return _decide(MODE_SOVEREIGN, LANE_CONVERSATIONAL,
                       "conversational with strong substrate → sovereign narrate")
    return _decide(MODE_SOVEREIGN, LANE_CONVERSATIONAL,
                   "conversational / creative → direct narrate")


def load_router_thresholds() -> RouterThresholds:
    """Best-effort load of `[gatekeeper.grounded_router]` from titan_params.toml."""
    try:
        # C.3b: read [gatekeeper.grounded_router]
        # from the SHM slot (config-as-state); defaults on any error.
        from titan_hcl.params import get_params
        sub = get_params("gatekeeper").get("grounded_router", {})
        d = RouterThresholds()
        return RouterThresholds(
            recall_known_floor=float(sub.get("recall_known_floor", d.recall_known_floor)),
            recall_present_floor=float(sub.get("recall_present_floor", d.recall_present_floor)),
            engram_ground_floor=float(sub.get("engram_ground_floor", d.engram_ground_floor)),
            skill_promote_floor=float(sub.get("skill_promote_floor", d.skill_promote_floor)),
            iql_veto_margin=float(sub.get("iql_veto_margin", d.iql_veto_margin)),
        )
    except Exception:
        return RouterThresholds()


# ── Readout assembly helpers (torch-free; importable agno-side) ───────────────
# These let the agno PreHook (0b) build a GroundedReadout from signals already on
# the spine without importing the torch-bearing gatekeeper module.

_INFORMATIONAL_KEYWORDS = frozenset({
    # Time-sensitive data
    "latest", "current", "today", "right now", "recent", "news", "price",
    "predict", "forecast",
    # Market / financial signals
    "market", "sol price", "bitcoin price", "eth price", "token price",
    "trading", "apy", "yield", "tvl",
    # Social pulse
    "trending", "people saying", "sentiment", "what does", "what do people",
    "community",
    # Event-driven
    "just happened", "breaking", "announcement", "launch", "update", "release",
    "upgrade",
})


def is_informational_query(prompt: str) -> bool:
    """True when the prompt needs real-world / real-time data that static memory cannot answer reliably (→ the
    informational lane). Case-insensitive keyword match; the single source for both the grounded router (agno-
    side) and `gatekeeper._is_informational_query` (recorder-side q−v path).
    """
    if not prompt:
        return False
    lower = prompt.lower()
    return any(kw in lower for kw in _INFORMATIONAL_KEYWORDS)


def recall_score_from_memories(memories) -> float:
    """Recall strength for the readout = the top weight of the memories ALREADY recalled in the PreHook (reused, not
    re-computed). 0.0 when nothing was recalled, which is what opens the research branch. Covers both recall
    paths: VCB records expose `effective_weight` (= chain confidence); `memory.query` nodes expose
    `effective_weight` / `mempool_weight`.
    """
    top = 0.0
    for m in (memories or []):
        if isinstance(m, dict):
            w = m.get("effective_weight")
            if w is None:
                w = m.get("mempool_weight", m.get("weight"))
        else:
            w = getattr(m, "effective_weight", None)
        try:
            w = float(w) if w is not None else 0.0
        except (TypeError, ValueError):
            w = 0.0
        if w > top:
            top = w
    return max(0.0, min(1.0, top))
