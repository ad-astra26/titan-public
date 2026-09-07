"""Self-calibrating recall floors — gibberish-baseline ( P2)."""
from __future__ import annotations

__all__ = ["GibberishBaseline", "GIBBERISH_PROMPTS"]

# Fixed nonsense prompts — pronounceable non-words so the embedder produces a
# normal (not degenerate) vector, measuring the genuine "irrelevant query" noise
# floor against the spine. Averaged over a few to smooth single-prompt quirks.
GIBBERISH_PROMPTS = (
    "zorblax quenfium thractle wobbergquist",
    "flimmerdax plonquibble sernathy grumvox",
    "vextr- quommadge fnordleby skritchwane",
)


def _clamp01(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


class GibberishBaseline:
    """EMA of the gibberish noise-floor cosine → self-calibrating decision floors."""

    def __init__(
        self,
        *,
        initial_ceiling: float = 0.74,   # gibberish observation (cold-start seed)
        margin: float = 0.04,            # known-recall must clear the noise floor by this
        ema_alpha: float = 0.3,          # EMA weight on each new probe (0..1)
    ) -> None:
        self._ceiling = _clamp01(initial_ceiling)
        self._margin = max(0.0, float(margin))
        self._alpha = _clamp01(ema_alpha)
        self._samples = 0

    def update(self, gibberish_top_cosine: float) -> None:
        """Fold one gibberish-probe top cosine into the EMA ceiling. The first real sample REPLACES the cold-start seed
        (so we converge to the live embedder fast); subsequent samples EMA-smooth.
        """
        c = _clamp01(gibberish_top_cosine)
        if self._samples == 0:
            self._ceiling = c
        else:
            self._ceiling = (1.0 - self._alpha) * self._ceiling + self._alpha * c
        self._samples += 1

    def floors(self) -> tuple[float, float]:
        """Return `(known_floor, present_floor)` for the grounded router."""
        known = _clamp01(self._ceiling + self._margin)
        present = _clamp01(self._ceiling)
        return known, present

    @property
    def ceiling(self) -> float:
        return self._ceiling

    @property
    def samples(self) -> int:
        return self._samples

    def snapshot(self) -> dict:
        """Observable state (for the journal / telemetry)."""
        known, present = self.floors()
        return {
            "gibberish_ceiling": round(self._ceiling, 4),
            "known_floor": round(known, 4),
            "present_floor": round(present, 4),
            "margin": round(self._margin, 4),
            "samples": self._samples,
        }
