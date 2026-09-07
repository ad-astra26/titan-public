""""""
import math
from typing import Sequence

from titan_hcl.logic.middle_path import layer_coherence


# ── Math helpers ─────────────────────────────────────────────────────

def l2_norm(tensor: Sequence[float]) -> float:
    """L2 (Euclidean) norm of a vector."""
    return math.sqrt(sum(v * v for v in tensor))


def l2_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """L2 distance between two vectors of equal length."""
    return math.sqrt(sum((va - vb) ** 2 for va, vb in zip(a, b)))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two vectors. Returns [-1.0, 1.0]. Returns 1.0 if both are zero vectors (no change =
    same direction).
    """
    dot = sum(va * vb for va, vb in zip(a, b))
    norm_a = l2_norm(a)
    norm_b = l2_norm(b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 1.0  # no movement = same direction by convention
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def mean(tensor: Sequence[float]) -> float:
    """Arithmetic mean."""
    if not tensor:
        return 0.0
    return sum(tensor) / len(tensor)


# ── Observer per body part ───────────────────────────────────────────

class BodyPartObserver:
    """Computes 5 observables for one Trinity body part."""

    __slots__ = ("name", "_prev_tensor")

    def __init__(self, name: str, dim: int = 5):
        self.name = name
        self._prev_tensor: list[float] = [0.5] * dim

    def observe(self, tensor: Sequence[float]) -> dict:
        """Compute observables from current tensor."""
        t = list(tensor)
        dim = len(t) or 1

        coherence = layer_coherence(t)
        magnitude = l2_norm(t) / math.sqrt(dim)     # normalized to [0, 1]
        velocity = l2_distance(t, self._prev_tensor)
        direction = cosine_similarity(t, self._prev_tensor)
        polarity = mean(t) - 0.5                     # signed [-0.5, 0.5]

        self._prev_tensor = t

        return {
            "coherence": round(coherence, 6),
            "magnitude": round(magnitude, 6),
            "velocity": round(velocity, 6),
            "direction": round(direction, 6),
            "polarity": round(polarity, 6),
        }


# ── Engine for all 6 parts ──────────────────────────────────────────

# Canonical ordering matches sphere_clock.ALL_COMPONENTS
ALL_PARTS = (
    "inner_body", "inner_mind", "inner_spirit",
    "outer_body", "outer_mind", "outer_spirit",
)

# True Trinity dimensions: Body=5D, Mind=15D (Feeling+Thinking+Willing), Spirit=45D
PART_DIMS = {
    "inner_body": 5, "inner_mind": 15, "inner_spirit": 45,
    "outer_body": 5, "outer_mind": 15, "outer_spirit": 45,
}


class ObservableEngine:
    """Computes observables for all 6 Trinity body parts at true dimensions."""

    def __init__(self):
        self.observers: dict[str, BodyPartObserver] = {
            name: BodyPartObserver(name, dim=PART_DIMS[name])
            for name in ALL_PARTS
        }

    def observe_all(self, tensors: dict[str, Sequence[float]]) -> dict[str, dict]:
        """Compute observables for all 6 parts."""
        return {
            name: observer.observe(tensors.get(name, [0.5] * PART_DIMS[name]))
            for name, observer in self.observers.items()
        }

    def observe_inner(
        self,
        body: Sequence[float],
        mind: Sequence[float],
        spirit: Sequence[float],
    ) -> dict[str, dict]:
        """Convenience: observe just the 3 inner parts."""
        return {
            "inner_body": self.observers["inner_body"].observe(body),
            "inner_mind": self.observers["inner_mind"].observe(mind),
            "inner_spirit": self.observers["inner_spirit"].observe(spirit),
        }

    def observe_outer(
        self,
        body: Sequence[float],
        mind: Sequence[float],
        spirit: Sequence[float],
    ) -> dict[str, dict]:
        """Convenience: observe just the 3 outer parts."""
        return {
            "outer_body": self.observers["outer_body"].observe(body),
            "outer_mind": self.observers["outer_mind"].observe(mind),
            "outer_spirit": self.observers["outer_spirit"].observe(spirit),
        }

    def get_observations_30d(self, observables: dict) -> list[float]:
        """Flatten an observables dict into the canonical 30D vector."""
        OBS_KEYS = ("coherence", "magnitude", "velocity", "direction", "polarity")
        flat: list[float] = []
        for part in ALL_PARTS:
            part_obs = observables.get(part, {}) if isinstance(observables, dict) else {}
            for key in OBS_KEYS:
                flat.append(float(part_obs.get(key, 0.0)))
        return flat

    def get_coherences(self, observables: dict[str, dict] = None) -> dict[str, float]:
        """Extract just the coherence values from the last observation."""
        if observables:
            return {name: obs["coherence"] for name, obs in observables.items()}
        # Recompute from stored prev tensors
        return {
            name: round(layer_coherence(observer._prev_tensor), 6)
            for name, observer in self.observers.items()
        }
