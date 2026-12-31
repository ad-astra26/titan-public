"""titan_hcl/logic/outer_interface.py — Outer Interface: ACTION→REACTION→OBSERVATION."""
import logging
import time
from typing import Optional

from .action_narrator import ActionNarrator
from .self_exploration_advisor import SelfExplorationAdvisor, SCHUMANN_MIND

logger = logging.getLogger(__name__)

SCHUMANN_BODY = SCHUMANN_MIND * 3  # 3.45s
DEFAULT_COOLDOWN_MULTIPLIER = 9


class OuterInterface:
    """Bidirectional interface between Titan's outer Trinity and the world."""

    def __init__(self, word_recipe_dir: str = "data",
                 inner_memory=None, dna_params: dict = None,
                 params_config: dict = None):
        # Load params from [self_exploration], [action_narrator]
        se_cfg = params_config.get("self_exploration", {}) if params_config else {}
        an_cfg = params_config.get("action_narrator", {}) if params_config else {}

        self.narrator = ActionNarrator(word_recipe_dir=word_recipe_dir, config=params_config)
        self.advisor = SelfExplorationAdvisor(dna_params=dna_params, params_config=se_cfg)

        self._cooldown_multiplier = float(se_cfg.get(
            "external_cooldown_multiplier", DEFAULT_COOLDOWN_MULTIPLIER))
        self._word_perturbation_strength = float(an_cfg.get(
            "word_perturbation_strength", 0.3))

        self._inner_memory = inner_memory  # for vocabulary lookup
        self._mode = "SELF_EXPLORE"
        self._external_active = False
        self._last_external_time = 0.0

        self._stats = {
            "total_actions_processed": 0,
            "total_explore_ticks": 0,
            "total_actions_queued": 0,
            "mode_switches": 0,
        }

    # ── Mode Control ──────────────────────────────────────────────

    def on_external_interaction(self) -> None:
        """External interaction arriving — pause self-exploration."""
        if self._mode != "EXTERNAL_PASSTHROUGH":
            self._stats["mode_switches"] += 1
        self._external_active = True
        self._mode = "EXTERNAL_PASSTHROUGH"
        self._last_external_time = time.time()
        logger.debug("[OuterInterface] External interaction → PASSTHROUGH mode")

    def check_resume(self, gaba_level: float = 0.5) -> None:
        """Check if external cooldown has expired (GABA-governed, no human time)."""
        if not self._external_active:
            return
        if self._mode != "EXTERNAL_PASSTHROUGH":
            return

        cooldown = SCHUMANN_BODY * self._cooldown_multiplier * max(0.1, gaba_level)
        elapsed = time.time() - self._last_external_time

        if elapsed >= cooldown:
            self._external_active = False
            self._mode = "SELF_EXPLORE"
            self._stats["mode_switches"] += 1
            logger.info("[OuterInterface] Cooldown expired (%.1fs, GABA=%.2f) → SELF_EXPLORE",
                        elapsed, gaba_level)

    @property
    def mode(self) -> str:
        return self._mode

    def count_what_came(self) -> None:
        """A work was seen or heard: one he made, or one that somebody brought him."""
        self._stats["total_actions_processed"] += 1

    # ── Self-Exploration Tick ─────────────────────────────────────

    def tick_self_exploration(self, expression_fires: list,
                              neuromodulators: dict,
                              chi: dict,
                              hormonal_system: dict = None) -> list:
        """Called every Tier 2 tick (3.45s). Returns actions to execute."""
        self._stats["total_explore_ticks"] += 1

        # Check mode
        if self._mode == "EXTERNAL_PASSTHROUGH":
            return []

        # Extract control signals from Titan's state
        gaba = 0.5
        if isinstance(neuromodulators, dict):
            gaba_mod = neuromodulators.get("GABA")
            if isinstance(gaba_mod, dict):
                gaba = gaba_mod.get("level", 0.5)
            elif isinstance(gaba_mod, (int, float)):
                gaba = gaba_mod

        # CURIOSITY from hormonal system (NS program hormone level)
        curiosity = 0.5
        if hormonal_system:
            curiosity_h = hormonal_system.get("CURIOSITY")
            if isinstance(curiosity_h, dict):
                curiosity = curiosity_h.get("level", 0.5)
            elif isinstance(curiosity_h, (int, float)):
                curiosity = curiosity_h

        chi_circ = 0.01  # Default very low
        if isinstance(chi, dict):
            chi_circ = chi.get("circulation", 0.01)

        # Check each expression fire against advisor refractory
        actions_to_execute = []
        for fire in expression_fires:
            action_helper = fire.get("action_helper", "")
            if not action_helper:
                continue

            if self.advisor.should_explore(action_helper, gaba, curiosity, chi_circ):
                actions_to_execute.append(fire)
                self.advisor.record_action(action_helper)
                self._stats["total_actions_queued"] += 1

        return actions_to_execute

    # ── Stats & Observability ─────────────────────────────────────

    def get_stats(self) -> dict:
        return {
            "mode": self._mode,
            "external_active": self._external_active,
            **self._stats,
            "narrator": self.narrator.get_stats(),
            "advisor": self.advisor.get_stats(),
        }

    # ── Hot-Reload State ───────────────────────────────────────────

    def get_state(self) -> dict:
        """Return ALL mutable state for hot-reload persistence."""
        return {
            "_mode": self._mode,
            "_external_active": self._external_active,
            "_last_external_time": self._last_external_time,
            "_stats": dict(self._stats),
            # Sub-component state
            "advisor": {
                "_last_action_time": dict(self.advisor._last_action_time),
                "_action_outcomes": {k: list(v) for k, v in self.advisor._action_outcomes.items()},
                "_total_explorations": self.advisor._total_explorations,
                "_total_blocked": self.advisor._total_blocked,
            },
            "narrator": {
                "_stats": dict(self.narrator._stats),
            },
        }

    def restore_state(self, state: dict) -> None:
        """Restore mutable state from hot-reload snapshot."""
        self._mode = state.get("_mode", self._mode)
        self._external_active = state.get("_external_active", self._external_active)
        self._last_external_time = state.get("_last_external_time", self._last_external_time)
        self._stats = state.get("_stats", self._stats)

        # Sub-component: advisor
        adv = state.get("advisor", {})
        if adv:
            self.advisor._last_action_time = adv.get("_last_action_time", self.advisor._last_action_time)
            self.advisor._action_outcomes = adv.get("_action_outcomes", self.advisor._action_outcomes)
            self.advisor._total_explorations = adv.get("_total_explorations", self.advisor._total_explorations)
            self.advisor._total_blocked = adv.get("_total_blocked", self.advisor._total_blocked)

        # Sub-component: narrator
        nar = state.get("narrator", {})
        if nar:
            self.narrator._stats = nar.get("_stats", self.narrator._stats)

        logger.info("[OuterInterface] State restored: mode=%s, %d actions processed, "
                    "advisor=%d explorations",
                    self._mode, self._stats.get("total_actions_processed", 0),
                    self.advisor._total_explorations)

    # ── Durable persistence (data/outer_interface_state.json) ──
    _STATE_PATH = "data/outer_interface_state.json"

    def save_state(self, path: str | None = None) -> None:
        """Atomically persist get_state() to disk ( tmp+os.replace)."""
        import json
        import os as _os
        p = path or self._STATE_PATH
        try:
            _os.makedirs(_os.path.dirname(p) or ".", exist_ok=True)
            tmp = p + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.get_state(), f)
            _os.replace(tmp, p)
        except Exception as e:  # noqa: BLE001
            logger.warning("[OuterInterface] save_state failed: %s", e)

    def load_state(self, path: str | None = None) -> None:
        """Restore persisted state on boot (pairs with save_state). No-op if the file is absent (fresh install / first
        boot).
        """
        import json
        p = path or self._STATE_PATH
        try:
            with open(p) as f:
                self.restore_state(json.load(f))
        except FileNotFoundError:
            return
        except Exception as e:  # noqa: BLE001
            logger.warning("[OuterInterface] load_state failed: %s", e)
