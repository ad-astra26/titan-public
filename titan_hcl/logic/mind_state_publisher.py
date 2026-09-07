""""""
from __future__ import annotations

import time
from collections import deque
from typing import Any, Optional

from titan_hcl.logic.base_state_publisher import BaseStatePublisher
from titan_hcl.logic.session4_state_specs import (
    MIND_STATE_SLOT,
    MIND_STATE_SPEC,
)


_HISTORY_DIGEST_LEN = 10


class MindStatePublisher(BaseStatePublisher):
    slot_name = MIND_STATE_SLOT
    slot_spec = MIND_STATE_SPEC

    def __init__(self, titan_id: str):
        super().__init__(titan_id)
        self._label_history: deque = deque(maxlen=_HISTORY_DIGEST_LEN)
        self._last_label: Optional[str] = None

    def _compute_payload(self, mood_engine: Any) -> dict[str, Any]:
        if mood_engine is None:
            # Cold-boot stub: -stable defaults so consumers see a
            # well-formed slot before mood_engine init completes.
            return {
                "mood_label": "Unknown",
                "mood_valence": 0.5,
                "mood_intensity": 0.5,
                "previous_mood": 0.5,
                "prior_mood": 0.5,
                "mood_delta": 0.0,
                "current_reward": 0.0,
                "info_gain_ema": 0.0,
                "mood_history_digest": [],
                "ts": time.time(),
            }

        prev = float(getattr(mood_engine, "previous_mood", 0.5) or 0.5)
        prior = float(getattr(mood_engine, "_prior_mood", prev) or prev)
        delta = prev - prior
        # Base reward (info_gain=0) — same clamp as
        # MoodEngine.get_current_reward(0.0)
        base_reward = max(-1.0, min(2.0, delta))

        try:
            label = mood_engine.get_mood_label()
        except Exception:
            label = "Unknown"

        # Track label transitions for diagnostics
        if label != self._last_label:
            self._label_history.append(
                {"label": label, "valence": prev, "ts": time.time()})
            self._last_label = label

        info_gain_ema = float(
            getattr(mood_engine, "info_gain_ema", 0.0) or 0.0)

        return {
            "mood_label": label,
            "mood_valence": prev,
            "mood_intensity": prev,
            "previous_mood": prev,
            "prior_mood": prior,
            "mood_delta": delta,
            "current_reward": base_reward,
            "info_gain_ema": info_gain_ema,
            "mood_history_digest": list(self._label_history),
            "ts": time.time(),
        }
