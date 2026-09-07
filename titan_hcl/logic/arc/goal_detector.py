"""titan_hcl/logic/arc/goal_detector.py — ARC goal-signal inference."""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# PERSISTENCE_BY_DESIGN: GoalDetector._goals / _meta are per-session state
# rebuilt from ARC game replay on boot — detecting goals from scratch each
# run is safer than trusting stale goal inferences across sessions.
class GoalDetector:
    """Per-game goal-signal state + detection helpers."""

    def __init__(self, persist_dir: str = "data/arc_agi_3"):
        self._persist_dir = persist_dir
        self._path = os.path.join(persist_dir, "goal_grids.json")
        self._goals: dict[str, np.ndarray] = {}       # game_id → goal grid
        self._meta: dict[str, dict] = {}              # game_id → captured_at_utc, shape, etc
        self._load()

    # ── Persistence ───────────────────────────────────────────────────

    def _load(self) -> None:
        """Best-effort load; corrupt or missing file → empty state, no crash."""
        try:
            if os.path.exists(self._path):
                with open(self._path) as fh:
                    data = json.load(fh)
                for gid, entry in data.items():
                    try:
                        shape = tuple(entry["shape"])
                        flat = entry["grid"]
                        self._goals[gid] = np.array(flat, dtype=np.int8).reshape(shape)
                        self._meta[gid] = {
                            "captured_at_utc": entry.get("captured_at_utc"),
                            "shape": shape,
                        }
                    except Exception as e:
                        logger.warning(
                            "[GoalDetector] Could not restore goal for %s: %s", gid, e)
        except Exception as e:
            logger.warning("[GoalDetector] Corrupted persistence at %s: %s — starting fresh", self._path, e)

    def _save(self) -> None:
        try:
            os.makedirs(self._persist_dir, exist_ok=True)
            payload = {}
            for gid, grid in self._goals.items():
                payload[gid] = {
                    "grid": grid.astype(int).tolist(),
                    "shape": list(grid.shape),
                    "captured_at_utc": self._meta.get(gid, {}).get(
                        "captured_at_utc",
                        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    ),
                }
            tmp = self._path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp, self._path)
        except Exception as e:
            logger.warning("[GoalDetector] Save failed: %s", e)


    def get_goal(self, game_id: str) -> Optional[np.ndarray]:
        return self._goals.get(game_id)

    def has_goal(self, game_id: str) -> bool:
        return game_id in self._goals

    def on_episode_end(
        self, game_id: str, final_state: str, final_grid: np.ndarray,
        source_titan_id: Optional[str] = None,
    ) -> None:
        """Called by ArcSession at episode end. Captures goal on WIN only."""
        if final_state != "WIN":
            return
        if final_grid is None or final_grid.size == 0:
            return
        grid = np.asarray(final_grid, dtype=np.int8)
        captured_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        # Always update on new win — the latest win state is the "freshest" goal
        self._goals[game_id] = grid.copy()
        self._meta[game_id] = {
            "captured_at_utc": captured_at,
            "shape": tuple(grid.shape),
        }
        self._save()
        logger.info(
            "[GoalDetector] Captured goal for %s (shape=%s, %d non-zero cells)",
            game_id, grid.shape, int((grid != 0).sum()),
        )
        # Step C: broadcast to kin. Best-effort; failure never blocks local path.
        if source_titan_id:
            try:
                from titan_hcl.logic.arc.kin_broadcast import broadcast_goal
                broadcast_goal(
                    game_id=game_id, grid=grid,
                    source_titan_id=source_titan_id,
                    captured_at_utc=captured_at,
                )
            except Exception as e:
                logger.debug("[GoalDetector] Kin broadcast skipped: %s", e)

    def ingest_kin_goal(
        self, game_id: str, grid: np.ndarray, source_titan_id: str,
        captured_at_utc: Optional[str] = None,
    ) -> bool:
        """Receive goal broadcast from kin Titan. Writes locally without triggering another broadcast (ping-pong guard).
        Returns True if ingested, False if rejected (e.g. self-broadcast).
        """
        if grid is None or grid.size == 0:
            return False
        grid_arr = np.asarray(grid, dtype=np.int8)
        self._goals[game_id] = grid_arr.copy()
        self._meta[game_id] = {
            "captured_at_utc": captured_at_utc or time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "shape": tuple(grid_arr.shape),
            "source_titan": source_titan_id,
        }
        self._save()
        logger.info(
            "[GoalDetector] Kin-ingested goal for %s from %s "
            "(shape=%s, %d non-zero cells)",
            game_id, source_titan_id, grid_arr.shape,
            int((grid_arr != 0).sum()),
        )
        return True

    # ── Similarity + goal-distance reward ─────────────────────────────

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Fraction of cells matching between two grids of the same shape. Returns 0.0 on shape mismatch (defensive)."""
        a = np.asarray(a, dtype=np.int8)
        b = np.asarray(b, dtype=np.int8)
        if a.shape != b.shape or a.size == 0:
            return 0.0
        return float((a == b).sum()) / float(a.size)

    def goal_distance_delta(
        self, prev_grid: np.ndarray, new_grid: np.ndarray, goal_grid: np.ndarray,
    ) -> float:
        """Return similarity_new - similarity_prev. Positive = moved closer to goal; negative = moved away; 0 = no
        change.
        """
        sim_prev = self.similarity(prev_grid, goal_grid)
        sim_new = self.similarity(new_grid, goal_grid)
        return sim_new - sim_prev

    # ── ls20 character-target heuristics ──────────────────────────

    @staticmethod
    def detect_character(
        prev_grid: np.ndarray, curr_grid: np.ndarray,
    ) -> Optional[tuple[int, int]]:
        """Detect character position by finding cell that changed between frames."""
        prev = np.asarray(prev_grid, dtype=np.int8)
        curr = np.asarray(curr_grid, dtype=np.int8)
        if prev.shape != curr.shape:
            return None
        diff = (prev != curr)
        if not diff.any():
            return None
        # Prefer non-background cell on the NEW grid (character's new position)
        ys, xs = np.where(diff & (curr != 0))
        if len(ys) == 0:
            # Character might have moved OUT of a cell (curr now background)
            ys, xs = np.where(diff)
        return (int(ys[0]), int(xs[0]))

    @staticmethod
    def detect_target(
        grid: np.ndarray, background: int = 0,
    ) -> Optional[tuple[int, int]]:
        """Detect target as the rarest non-background cell."""
        grid = np.asarray(grid, dtype=np.int8)
        if grid.size == 0:
            return None
        # Count each non-background color
        non_bg_mask = (grid != background)
        if not non_bg_mask.any():
            return None
        non_bg_values = grid[non_bg_mask]
        values, counts = np.unique(non_bg_values, return_counts=True)
        # Pick color with minimum count (rarest)
        rarest_color = int(values[int(np.argmin(counts))])
        ys, xs = np.where(grid == rarest_color)
        if len(ys) == 0:
            return None
        # Return centroid of that color's cells
        cy = int(round(float(ys.mean())))
        cx = int(round(float(xs.mean())))
        return (cy, cx)

    @staticmethod
    def character_target_reward(
        prev_grid: np.ndarray, curr_grid: np.ndarray,
        character_color: int, target: tuple[int, int],
        normalize_by_grid: bool = False,
    ) -> float:
        """Manhattan-distance reward for ls20-style navigation."""
        prev = np.asarray(prev_grid, dtype=np.int8)
        curr = np.asarray(curr_grid, dtype=np.int8)
        if prev.shape != curr.shape:
            return 0.0

        def _centroid(g: np.ndarray, color: int) -> Optional[tuple[int, int]]:
            ys, xs = np.where(g == color)
            if len(ys) == 0:
                return None
            return (int(round(float(ys.mean()))), int(round(float(xs.mean()))))

        prev_pos = _centroid(prev, character_color)
        new_pos = _centroid(curr, character_color)
        if prev_pos is None or new_pos is None:
            return 0.0
        ty, tx = target
        prev_dist = abs(prev_pos[0] - ty) + abs(prev_pos[1] - tx)
        new_dist = abs(new_pos[0] - ty) + abs(new_pos[1] - tx)
        delta = float(prev_dist - new_dist)
        if normalize_by_grid:
            norm = float(prev.shape[0] + prev.shape[1])
            return delta / max(norm, 1.0)
        return delta
